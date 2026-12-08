"""The tape BEHIND the car, seen by the rear camera: where is the line the person should walk on?

Course methods: homography (bird's-eye view of the floor plane), white top-hat (morphology) to keep thin bright
stripes, then a robust (RANSAC) fit of a curve x(z) = a + b z + c z^2 on the stripe pixels.

The person stands ON the tape and hides it near his feet: the fit uses the visible part between the car and him
and is extrapolated a little. A temporal filter smooths it. If no tape is seen, the line is assumed to be the
car's own axis (x = 0): the car is on the line, and just behind it the line is the path it just drove.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RearLine:
    found: bool
    coef: tuple                 # x(z) = coef[0] + coef[1] z + coef[2] z^2  (REAR frame)
    z_seen: tuple = (0.0, 0.0)  # z range where the tape was actually seen
    inliers: int = 0
    source: str = "axis"        # "tape" | "memory" | "axis"

    def x_at(self, z):
        a, b, c = self.coef
        return a + b * z + c * z * z


class RearLineFinder:
    def __init__(self, cfg, cam, px_per_m=200.0):
        self.cfg = cfg
        self.cam = cam
        self.k = px_per_m
        self.xh = cfg.tape_search_x
        self.z0 = max(cfg.tape_search_z[0], cam.nearest_floor_z() + 0.02)
        self.z1 = cfg.tape_search_z[1]
        self.H, self.size = cam.birdseye(self.xh, self.z0, self.z1, px_per_m)
        tw = max(3, int(round(cfg.tape_width_m * px_per_m)))
        self.tophat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3 * tw + 1, 1))   # horizontal: tape runs along z
        self.tw = tw
        self.v_horizon = float(cam.project([[0.0, 0.0, 1000.0]])[0][0, 1])
        self.coef = None
        self.last_good_t = -1e9
        self.rng = np.random.default_rng(0)

    def birdseye(self, frame):
        return cv2.warpPerspective(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.H, self.size, flags=cv2.INTER_LINEAR)

    def find(self, frame, t, person_box=None):
        bev = self.birdseye(frame)
        th = cv2.morphologyEx(bev, cv2.MORPH_TOPHAT, self.tophat_k)
        thr = max(25.0, float(np.percentile(th, 99.0)) * 0.5)
        m = (th > thr).astype(np.uint8)
        if person_box is not None and person_box[3] > self.v_horizon + 2:                       # the person's body smeared on the floor plane: ignore it
            x0, y0, x1, y1 = person_box
            y0 = max(y0, self.v_horizon + 2)             # above the horizon the homography flips: not floor anyway
            poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32).reshape(-1, 1, 2)
            pb = cv2.perspectiveTransform(poly, self.H).reshape(-1, 2)
            pb = np.clip(pb, -1e4, 1e4)
            cv2.fillConvexPoly(m, pb.astype(np.int32), 0)
        rows, cols = np.nonzero(m)
        if len(rows) > 4000:
            sel = self.rng.choice(len(rows), 4000, replace=False)
            rows, cols = rows[sel], cols[sel]
        x = cols / self.k - self.xh
        z = self.z1 - rows / self.k
        res = self._ransac(x, z)
        if res is not None:
            coef, inl, zr = res
            if self.coef is not None and t - self.last_good_t < 1.0:
                coef = 0.6 * np.asarray(self.coef) + 0.4 * np.asarray(coef)
            self.coef = tuple(float(c) for c in coef)
            self.last_good_t = t
            return RearLine(True, self.coef, zr, inl, "tape")
        if self.coef is not None and t - self.last_good_t < 1.5:
            return RearLine(False, self.coef, (0.0, 0.0), 0, "memory")
        return RearLine(False, (0.0, 0.0, 0.0), (0.0, 0.0), 0, "axis")

    def _ransac(self, x, z, iters=60):
        n = len(x)
        if n < 25:
            return None
        tol = max(0.02, 1.5 / self.k + self.cfg.tape_width_m)
        best, best_in = None, None
        A = np.stack([np.ones(n), z, z * z], 1)
        for _ in range(iters):
            i = self.rng.choice(n, 3, replace=False)
            if np.ptp(z[i]) < 0.15:
                continue
            try:
                c = np.linalg.solve(A[i], x[i])
            except np.linalg.LinAlgError:
                continue
            if abs(c[2]) > 1.5 or abs(c[0]) > 0.5:       # implausible: the car is on the line, tape starts near x=0
                continue
            inl = np.abs(A @ c - x) < tol
            if best_in is None or inl.sum() > best_in.sum():
                best, best_in = c, inl
        if best is None or best_in.sum() < 25:
            return None
        zi = z[best_in]
        if np.ptp(zi) < 0.25:                              # a blob, not a stripe
            return None
        Ai = A[best_in]
        if np.ptp(zi) < 0.8:                                # short piece: a straight line is safer than a parabola
            c2, *_ = np.linalg.lstsq(Ai[:, :2], x[best_in], rcond=None)
            c = np.array([c2[0], c2[1], 0.0])
        else:
            c, *_ = np.linalg.lstsq(Ai, x[best_in], rcond=None)
        return c, int(best_in.sum()), (float(zi.min()), float(zi.max()))

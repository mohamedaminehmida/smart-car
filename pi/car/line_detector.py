"""
White line detection, robust to floor reflections, with measurements in real units.

Written by Aymen KHECHINE (group 7, pillar 1 "perception"), integrated into the console.
Changes made when integrating: relative import, `tophat` / `coef` / `z_span` are exposed on
the measurement (for the live views and the path follower), and a guard for a camera that
sees no floor at its bottom row. The detection itself is unchanged.

Pipeline
  1. Bird's-eye view: the floor in front of the car is warped into a metric top view
     (homography from the camera geometry). In this view the tape has the SAME width
     everywhere (near or far), so all filters can be set in centimetres.
  2. White top-hat on the brightness: keeps structures brighter than their surroundings
     and narrower than `tophat_width_m`. A reflection is wide -> removed; the line is
     thin -> kept, even where it crosses a reflection. Coloured pixels are rejected
     (white = low saturation).
  3. The top view is cut into bands from near to far. In each band the blob closest to
     the previous one is kept (the tracker does not jump to another white object), and
     blobs whose width does not match a tape are rejected.
  4. A curve X = a + b Z + c Z^2 is fitted to the points (metres) and gives:
       offset_cm   lateral distance from the car axis to the line at z_ref (+ = line on the right)
       angle_deg   angle between the car axis and the line at z_ref (+ = line heads right;
                   0 = car parallel to the line)
       curvature   1/m (+ = bends right), radius_m = 1/|curvature|
       visible_until_m  how far ahead the line is seen (short = line ends / sharp turn)
       confidence  0..1

Output = values only (LineMeasurement). Steering is computed elsewhere (decision.py).
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .geometry import CameraModel


@dataclass
class LineConfig:
    x_range: Tuple[float, float] = (-0.6, 0.6)   # top-view area, metres (left/right)
    z_range: Tuple[float, float] = (0.15, 1.2)   # metres ahead (near limit = first visible floor)
    px_per_m: int = 200                          # top-view resolution (5 mm per pixel)
    line_width_m: float = 0.03                   # width of your tape
    tophat_width_m: float = 0.10                 # > tape width, < reflections
    tophat_min: int = 25                         # brightness above surroundings (0-255)
    s_max: int = 70                              # max saturation (white is not coloured)
    n_bands: int = 10
    z_ref: float = 0.30                          # where offset/angle are reported (m ahead)
    max_jump_m: float = 0.12                     # max lateral jump between two bands


@dataclass
class LineMeasurement:
    found: bool
    offset_cm: float = 0.0
    angle_deg: float = 0.0
    curvature: float = 0.0
    radius_m: float = math.inf
    visible_until_m: float = 0.0
    confidence: float = 0.0
    points_m: List[Tuple[float, float]] = field(default_factory=list)   # (X, Z) on the floor
    points_px: List[Tuple[float, float]] = field(default_factory=list)  # same points in the image
    junction_m: Optional[float] = None   # distance of a crossing / branching line ahead
    junction_branches: Optional[dict] = None  # {"left": bool, "right": bool}
    mask: Optional[np.ndarray] = None    # top-view mask (for display)
    topview: Optional[np.ndarray] = None
    tophat: Optional[np.ndarray] = None  # top-view top-hat response (for display)
    coef: Optional[tuple] = None         # X(Z) = c2 Z^2 + c1 Z + c0 (np.polyfit order), metres
    z_span: Tuple[float, float] = (0.0, 0.0)   # nearest / farthest Z the curve is valid for

    def as_dict(self):
        return dict(found=self.found, offset_cm=round(self.offset_cm, 1),
                    junction_m=None if self.junction_m is None else round(self.junction_m, 2),
                    junction_branches=self.junction_branches,
                    angle_deg=round(self.angle_deg, 1), curvature=round(self.curvature, 3),
                    radius_m=None if math.isinf(self.radius_m) else round(self.radius_m, 2),
                    visible_until_m=round(self.visible_until_m, 2),
                    confidence=round(self.confidence, 2))


class LineDetector:
    def __init__(self, camera: CameraModel, cfg: Optional[LineConfig] = None):
        self.cfg = cfg or LineConfig()
        self.camera = camera
        self._size_cache = None
        self.last_x: Optional[float] = None

    def _prepare(self, w, h):
        if self._size_cache == (w, h):
            return
        c = self.cfg
        self.cam = self.camera.for_size(w, h)
        # do not ask for floor closer than what the camera actually sees (with the head panned, the nearest floor
        # in the bottom row is not at its centre: take the nearest of a few points)
        _, zb = self.cam.pixel_to_ground(np.array([0.0, w / 2, w - 1.0]), np.full(3, h - 1.0))
        zb = np.asarray(zb, float)
        zb = zb[np.isfinite(zb) & (zb > 0)]
        z_bottom = float(zb.min()) if zb.size else 0.0   # 0: bottom row does not see the floor (pitch far too small)
        self.z0 = max(c.z_range[0], z_bottom + 0.01)
        self.H, self.size = self.cam.birdseye_homography(c.x_range, (self.z0, c.z_range[1]), c.px_per_m)
        k = max(3, int(round(c.tophat_width_m * c.px_per_m)) | 1)
        self.k_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        # seen = inside the picture AND in front of the lens (geometry.birdseye_valid)
        valid = self.cam.birdseye_valid(c.x_range, (self.z0, c.z_range[1]), c.px_per_m).astype(np.uint8) * 255
        self.valid = cv2.erode(valid, np.ones((3, 3), np.uint8)) > 0
        self._size_cache = (w, h)

    def _to_m(self, col, row):
        c = self.cfg
        X = c.x_range[0] + col / c.px_per_m
        Z = c.z_range[1] - row / c.px_per_m
        return X, Z

    def detect(self, frame: np.ndarray) -> LineMeasurement:
        c = self.cfg
        h, w = frame.shape[:2]
        self._prepare(w, h)
        top = cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(cv2.GaussianBlur(top, (3, 3), 0), cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2].copy()
        # outside the camera view: fill with the typical floor value, otherwise the
        # border between "black" and floor would look like a bright structure
        if (~self.valid).any():
            v[~self.valid] = int(np.median(v[self.valid]))
        tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, self.k_tophat)
        mask = (tophat > c.tophat_min) & (hsv[:, :, 1] <= c.s_max) & self.valid
        mask = mask.astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        H_px, W_px = mask.shape
        tape_px = c.line_width_m * c.px_per_m
        meas = LineMeasurement(False, mask=mask, topview=top, tophat=tophat)

        # --- 1. choose THE line among all blobs: long, with a tape-like width -------------
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best, best_score = None, -math.inf
        for j in range(1, n):
            x, y, bw, bh, area = stats[j]
            if bh < 0.06 * c.px_per_m:
                continue                       # does not extend forward: spot or crossing line
            # count the rows where this blob looks like tape ALONE (one thin run); a
            # reflection touching the line spoils some rows but not the others
            sub = (labels[y:y + bh, x:x + bw] == j).astype(np.int8)
            runs = (np.diff(np.pad(sub, ((0, 0), (1, 1))), axis=1) == 1).sum(1)
            widths = sub.sum(1)
            good_rows = int(((runs == 1) & (widths >= 0.4 * tape_px) & (widths <= 3.5 * tape_px)).sum())
            if good_rows < 0.06 * c.px_per_m:
                continue                       # noise, or a wide patch with no tape-like part
            length_m = good_rows / c.px_per_m
            score = length_m
            if self.last_x is not None:        # prefer the line followed in the last frame
                cols = np.nonzero(labels[y + bh - 3:y + bh] == j)[1]   # near end of the blob
                near_x, _ = self._to_m(cols.mean() if cols.size else x, y + bh)
                score -= 2.0 * max(0.0, abs(near_x - self.last_x) - c.max_jump_m)
            if score > best_score:
                best, best_score = j, score
        if best is None:
            self.misses = getattr(self, "misses", 0) + 1
            if self.misses > 15:
                self.last_x = None             # line lost for a while: forget the old position
            return meas
        self.misses = 0

        # --- 2. sample it band by band (near -> far) ---------------------------------
        comp = labels == best
        band_h = H_px / c.n_bands
        pts: List[Tuple[float, float]] = []
        # junction / crossing line: rows of the line that are much wider than a tape
        row_w = comp.sum(1)
        wide_rows = row_w > max(5 * tape_px, 0.15 * c.px_per_m)
        # a crossing line is a THIN horizontal strip (about one tape wide) with normal line
        # below it; a reflection merged with the line is a thick blob -> not a junction
        wide = np.array([], int)
        on = np.r_[0, wide_rows.astype(np.int8), 0]
        starts, ends = np.nonzero(np.diff(on) == 1)[0], np.nonzero(np.diff(on) == -1)[0]
        for s0, e0 in sorted(zip(starts, ends), key=lambda r: -r[1]):     # nearest first
            below = row_w[e0:]
            if (e0 - s0) <= 3 * tape_px + 2 and (below > 0).sum() >= 0.05 * c.px_per_m:
                wide = np.arange(s0, e0)
                break
        if wide.size >= 2:
            # a junction offers at least TWO ways out (left / right / straight on);
            # a sharp bend also makes a wide strip but has only one way out
            s0, e0 = wide.min(), wide.max() + 1
            below = comp[e0:min(e0 + int(0.05 * c.px_per_m), H_px)]
            ys_b, xs_b = np.nonzero(below)
            in_col = float(np.median(xs_b)) if xs_b.size else W_px / 2
            # the branch must be a CONTINUOUS strip from the line outwards (>= 15 cm);
            # floor spots stuck to the line are fragmented
            occ = comp[s0:e0].any(0)
            ic = int(np.clip(round(in_col), 0, W_px - 1))
            lo = ic
            while lo > 0 and occ[lo - 1]:
                lo -= 1
            hi = ic
            while hi < W_px - 1 and occ[hi + 1]:
                hi += 1
            branch = 0.15 * c.px_per_m
            margin = 0.08 * c.px_per_m
            left = bool(occ[ic] and ic - lo > branch)
            right = bool(occ[ic] and hi - ic > branch)
            above = comp[max(0, s0 - int(0.08 * c.px_per_m)):s0]
            ya, xa = np.nonzero(above)
            straight = bool(xa.size > 0.3 * tape_px * above.shape[0]
                            and np.abs(xa - in_col).mean() < margin)
            if left + right + straight >= 2:
                meas.junction_m = float(self._to_m(0, wide.max())[1])
                meas.junction_branches = dict(left=left, right=right, straight=straight)
            else:
                wide = np.array([], int)    # just a bend: follow it normally
        # Keep only the rows where the line is ALONE: one single run of tape width.
        # Rows where a reflection or a crossing line touches it are skipped.
        row_limit = wide.max() + 1 if wide.size >= 2 else 0   # do not sample beyond a junction
        padded = np.pad(comp, ((0, 0), (1, 1))).astype(np.int8)
        runs = (np.diff(padded, axis=1) == 1).sum(1)
        widths = comp.sum(1)
        good = (runs == 1) & (widths > 0) & (widths <= 3.5 * tape_px)
        good[:row_limit] = False
        centers = np.where(widths > 0, (comp * np.arange(W_px)).sum(1) / np.maximum(widths, 1), 0)
        max_jump_px = c.max_jump_m * c.px_per_m
        prev_col = None
        for i in range(c.n_bands):                     # near -> far
            r1, r0 = int(H_px - i * band_h), int(H_px - (i + 1) * band_h)
            rows = np.arange(r0, r1)[good[r0:r1]]
            if rows.size < 0.3 * band_h:
                continue
            col = float(np.median(centers[rows]))
            if prev_col is not None and abs(col - prev_col) > max_jump_px:
                break                                  # discontinuity: stop here
            pts.append(self._to_m(col, float(rows.mean())))
            prev_col = col
        if len(pts) < 2:
            return meas

        P = np.array(pts)
        deg = 2 if len(pts) >= 5 else 1
        coef = np.polyfit(P[:, 1], P[:, 0], deg)                 # X(Z)
        if len(pts) >= 4:   # drop outliers (> 3 cm from the curve) and refit
            keep = np.abs(np.polyval(coef, P[:, 1]) - P[:, 0]) < 0.03
            if keep.sum() >= 3 and keep.sum() < len(P):
                P = P[keep]
                deg = 2 if len(P) >= 5 else 1
                coef = np.polyfit(P[:, 1], P[:, 0], deg)
        X, Z = P[:, 0], P[:, 1]
        poly = np.poly1d(coef)
        dpoly, ddpoly = poly.deriv(), poly.deriv(2)
        zr = c.z_ref
        slope = float(dpoly(zr))
        meas.found = True
        meas.offset_cm = float(poly(zr)) * 100
        meas.angle_deg = math.degrees(math.atan(slope))
        meas.curvature = float(ddpoly(zr)) / (1 + slope ** 2) ** 1.5 if deg == 2 else 0.0
        meas.radius_m = 1 / abs(meas.curvature) if abs(meas.curvature) > 1e-3 else math.inf
        meas.visible_until_m = float(Z.max())
        resid = float(np.sqrt(np.mean((poly(Z) - X) ** 2)))
        meas.confidence = float(np.clip(len(P) / 4, 0, 1) * np.exp(-resid / 0.02))
        if Z.min() > zr + 0.15:
            # line only seen far away: offset/angle at z_ref are extrapolated -> unreliable
            meas.confidence *= float(np.exp(-(Z.min() - zr - 0.15) / 0.15))
        meas.points_m = [tuple(p) for p in P]
        meas.coef = tuple(float(v) for v in coef)
        meas.z_span = (float(Z.min()), float(Z.max()))
        uv = self.cam.ground_to_pixel(X, Z)
        meas.points_px = [tuple(p) for p in uv]
        self.last_x = float(X[0])
        return meas


def draw_line(frame, m: LineMeasurement, origin=(10, 25)):
    if m.points_px:
        pts = np.array(m.points_px, np.int32)
        cv2.polylines(frame, [pts], False, (0, 255, 0), 2)
        for p in pts:
            cv2.circle(frame, tuple(int(a) for a in p), 4, (0, 0, 255), -1)
    txt = (f"LINE off {m.offset_cm:+.1f}cm ang {m.angle_deg:+.1f}deg conf {m.confidence:.2f}"
           if m.found else "LINE not found")
    put_text(frame, txt, origin, (0, 220, 0) if m.found else (0, 0, 255))
    return frame


def put_text(img, txt, org, color, scale=0.5):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

"""Does a bright band MOVE like something lying on the floor? ([P], round 4, November 2026)

A window or a ceiling light mirrored in the glossy floor looks like a pale band on the floor, but it is not ON the
floor: optically it is a picture of something far away and high up, hanging "under" the floor. When the car
drives forward by d, a mark on the floor at distance Z comes d closer. The mirror image of an object of height h,
seen from a camera at height H, only seems to come closer by d * H / (H + h): with the camera 9 cm above the floor
and a window 1 m up, that is 8 % of d. It practically stays where it is in the picture, while the tape slides by.

So, for each candidate of the tape detector:
  * take points on its outline, put them on the floor with this frame's camera model (head pose included);
  * for a range of travelled distances d (0 ... several times the expected one) and a few yaw angles, move them
    back to where they were a moment ago (a rigid motion of the floor under the car), project them with the camera
    model of THAT frame (its own head pose: a head move is not mistaken for a car move) and measure how far they
    fall from the outlines seen then (a distance transform of that frame's bright-blob outlines: chamfer matching);
  * the best d, divided by the distance the car is believed to have travelled (visual odometry when it has an
    answer, else wheel power x "car speed at 100 %"), is the candidate's `ground_motion` ratio:
        about 1 (or more)  it moved with the floor: tape, or anything else lying on the floor;
        about 0            it did not move although the car did: a reflection (or something far away).
    The score given to the pilot is clip(ratio / RATIO_FULL, 0, 1).
  * None when it cannot be told: the car hardly moved, the outline matches equally well for every d (a straight band
    along the direction of travel slides along itself: the aperture problem), or nothing matches (heavy blur).

Robust by construction to what went wrong on the first runs: outlines are compared, not fine texture (motion blur
smears texture, not the position of a 5 cm band); a wrong calibration distorts the distances, and the believed
speed is uncertain by a factor 2 - but "moved about as expected (0.5x .. 4x)" against "did not move" survives both.

Cost: one distance transform of a half-size mask (0.1 ms) + about 0.3 ms of numpy per candidate (the 3 best).
"""
import bisect
import math
import threading
from collections import deque

import cv2
import numpy as np

HIST_S = 0.5             # frames older than this are forgotten
MIN_TRAVEL_M = 0.02      # believed travel needed between the two frames compared
MAX_POINTS = 90
D_STEPS = 17             # travelled distances tried: 0 .. D_MAX_RATIO x believed travel
D_MAX_RATIO = 4.0
YAW_STEPS = 5
YAW_SPAN_DEG_PER_S = 40.0   # yaw searched around the predicted one (+-), per second between the frames
CAP_PX = 6.0             # half-size pixels: a point farther than this from any outline costs this much
GOOD_PX = 2.2            # mean distance (half-size px) of a believable match
STILL_PX = 1.2           # ... and of a believable "it did not move" (a veto must be surer than a confirmation)
STATIC_PX = 0.6          # all the outlines of the picture are where they were: the car did not move (or the same
                         # frame came twice), whatever the believed speed says: no verdict at all
MIN_GAIN_PX = 0.7        # the best d must beat the worst by this much, else every d fits (aperture problem)
RATIO_FULL = 0.6         # ratio at which the score is 1


class MotionHistory:
    """What the car did recently: (time, wheel power %, steering -1..1, measured speed m/s or None), written by the
    control loop, read by the vision thread (same idea as camera_pose.ServoHistory)."""

    def __init__(self, keep_s=3.0):
        self.keep_s = keep_s
        self._t, self._rows = deque(), deque()
        self._lock = threading.Lock()

    def record(self, t, power_pct, steer, speed_mps=None, speed_ts=None):
        """speed_mps: the measured speed (visual odometry) or None; speed_ts: when it was measured - a value older
        than 0.15 s is not used (the odometry holds its last answer for a while: stale, it would say "moving" for
        a car that has just stopped)."""
        if speed_ts is not None and t - speed_ts > 0.15:
            speed_mps = None
        with self._lock:
            if self._t and t <= self._t[-1]:
                return
            self._t.append(float(t))
            self._rows.append((float(power_pct), float(steer), None if speed_mps is None else float(speed_mps)))
            while self._t and t - self._t[0] > self.keep_s:
                self._t.popleft()
                self._rows.popleft()

    def between(self, t0, t1, cfg):
        """Believed motion of the car from t0 to t1: (forward metres, yaw radians (+ = turning right), trusted) or
        None when nothing is known. trusted = the speed came from the camera (visual odometry) most of the time;
        otherwise it is wheel power x `car_speed_mps`, good to a factor 2 at best."""
        with self._lock:
            ts, rows = list(self._t), list(self._rows)
        if not ts or t1 <= t0 or t1 < ts[0] - 0.2 or t0 > ts[-1] + 0.2:
            return None
        i0 = max(bisect.bisect_right(ts, t0) - 1, 0)
        i1 = min(max(bisect.bisect_left(ts, t1), i0 + 1), len(ts))
        v100 = float(cfg["car_speed_mps"])
        tan_max = math.tan(math.radians(float(cfg["steer_max_deg"])))
        wb = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
        d = yaw = 0.0
        seen = 0
        sel = rows[i0:i1]
        dt = (t1 - t0) / len(sel)
        for power, steer, v in sel:
            if v is not None:
                seen += 1
            else:
                v = power / 100.0 * v100
            d += v * dt
            yaw += v * steer * tan_max / wb * dt
        return d, yaw, seen >= 0.6 * len(sel)


class GroundMotion:
    def __init__(self):
        self._hist = deque()       # (ts, camera at half processing size, distance transform, (w, h))
        self.debug = {}

    def reset(self):
        self._hist.clear()

    def score(self, cands, mask, cam, ts, motion, top=0, n_best=3):
        """Sets feats['ground_motion'] (0..1 or None) and feats['gm_ratio'] on the best candidates.

        cands: the detector's candidates (best first; each with .contour at processing resolution), mask: the
        bright-blob mask they were cut from (uint8, processing resolution), cam: CameraModel at that resolution,
        motion(t0, t1) -> (forward m, yaw rad, trusted) or None, top: first floor row of the mask."""
        H, W = mask.shape[:2]
        hw, hh = W // 2, H // 2
        small = cv2.resize(mask, (hw, hh), interpolation=cv2.INTER_NEAREST)
        outline = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        outline[:int(top // 2) + 2] = 0                     # the cut at the floor limit is not an outline
        outline[-1:], outline[:, :1], outline[:, -1:] = 0, 0, 0
        dt_img = cv2.distanceTransform(np.where(outline > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
        np.minimum(dt_img, CAP_PX, out=dt_img)
        cam_h = cam.for_size(hw, hh)
        for c in cands[:n_best]:
            c.feats["ground_motion"], c.feats["gm_ratio"] = None, None
        while self._hist and (ts - self._hist[0][0] > HIST_S or ts <= self._hist[0][0]):
            self._hist.popleft()
        ref, move = None, None
        if motion is not None:
            for entry in reversed(self._hist):              # the newest frame from which the car moved enough
                m = motion(entry[0], ts)
                if m is not None and abs(m[0]) >= MIN_TRAVEL_M and entry[3] == (hw, hh):
                    ref, move = entry, m
                    break
        self._hist.append((ts, cam_h, dt_img, (hw, hh)))
        self.debug = {"ref_dt": None if ref is None else ts - ref[0], "move": move}
        if ref is None:
            return
        on = outline > 0
        n_on = int(np.count_nonzero(on))
        self.debug["static_px"] = static = float(ref[2][on].mean()) if n_on >= 20 else None
        if static is None or static < STATIC_PX:
            return                                          # nothing in the picture moved: no verdict
        d_exp, yaw_exp, trusted = move
        span = math.radians(YAW_SPAN_DEG_PER_S) * (ts - ref[0])
        yaws = yaw_exp + np.linspace(-span, span, YAW_STEPS)
        ds = np.linspace(0.0, D_MAX_RATIO * d_exp, D_STEPS)
        cos_y, sin_y = np.cos(yaws)[:, None, None], np.sin(yaws)[:, None, None]
        Hm = ref[1].ground_homography()                     # floor (X, Z, 1) -> old half-size pixel
        for c in cands[:n_best]:
            if c.contour is None or len(c.contour) < 12:
                continue
            P = c.contour.reshape(-1, 2).astype(np.float64)
            keep = (P[:, 0] > 3) & (P[:, 0] < W - 4) & (P[:, 1] > top + 3) & (P[:, 1] < H - 4)
            P = P[keep]
            if len(P) < 12:
                continue
            if len(P) > MAX_POINTS:
                P = P[np.linspace(0, len(P) - 1, MAX_POINTS).astype(int)]
            X, Z = cam.pixel_to_ground(P[:, 0], P[:, 1])
            ok = np.isfinite(X) & np.isfinite(Z) & (Z > 0) & (Z < 3.0)
            if ok.sum() < 12:
                continue
            X, Z = X[ok][None, None, :], Z[ok][None, None, :]
            # where each point was before the car moved: rotate by the yaw, then add the travel (along the old axis)
            X0 = X * cos_y + Z * sin_y + ds[None, :, None] * np.sin(yaws / 2)[:, None, None]
            Z0 = -X * sin_y + Z * cos_y + ds[None, :, None] * np.cos(yaws / 2)[:, None, None]
            wq = Hm[2, 0] * X0 + Hm[2, 1] * Z0 + Hm[2, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (Hm[0, 0] * X0 + Hm[0, 1] * Z0 + Hm[0, 2]) / wq
                v = (Hm[1, 0] * X0 + Hm[1, 1] * Z0 + Hm[1, 2]) / wq
            inside = (wq > 1e-6) & (u >= 1) & (u < hw - 1) & (v >= 1) & (v < hh - 1)
            ui = np.clip(np.nan_to_num(u), 0, hw - 1).astype(np.intp)
            vi = np.clip(np.nan_to_num(v), 0, hh - 1).astype(np.intp)
            cost = np.where(inside, ref[2][vi, ui], 0.0)      # ([P3] = nansum of the NaN-padded costs, cheaper)
            n_in = inside.sum(2)
            with np.errstate(invalid="ignore"):
                mean = np.where(n_in >= 0.6 * inside.shape[2], cost.sum(2) / np.maximum(n_in, 1), np.nan)
            if not np.isfinite(mean).any():
                continue
            per_d = np.nanmin(np.where(np.isfinite(mean), mean, np.inf), 0)       # best yaw for each distance
            fin = np.isfinite(per_d)
            if fin.sum() < D_STEPS // 2 or not fin[0]:
                continue
            k = int(np.argmin(np.where(fin, per_d, np.inf)))
            best, worst = float(per_d[k]), float(per_d[fin].max())
            c.feats["gm_cost"] = round(best, 2)
            if best > GOOD_PX or worst - best < MIN_GAIN_PX:
                continue                                    # nothing matches / everything matches: cannot tell
            # the matches nearly as good as the best one: is "did not move" among them?
            near = fin & (per_d <= best + 0.25 * (worst - best))
            ratios = ds / d_exp
            lo, hi = float(ratios[near].min()), float(ratios[near].max())
            ratio = float(ratios[k])
            c.feats["gm_ratio"] = round(ratio, 2)
            if lo <= 0.15 and hi >= 0.5:
                continue                                    # both "still" and "moving" fit: cannot tell
            if ratio < 0.3 and best > STILL_PX:
                continue                                    # "did not move", but not a clean match: no veto
            c.feats["ground_motion"] = round(float(np.clip(ratio / RATIO_FULL, 0.0, 1.0)), 2)
            c.feats["gm_trusted"] = bool(trusted)

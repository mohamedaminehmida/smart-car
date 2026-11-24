"""Visual odometry: how fast the car really moves over the floor, measured with the camera.

The car has no wheel encoders, so "40 % power" says nothing about the real speed: it depends on the battery, the
floor and the friction. But the camera sees the floor slide by under the car. Each frame, a small patch of the floor
near the car (the lower part of the image, where the resolution is best and reflections are rarest) is warped into a
METRIC top view with the calibrated camera model, so one patch pixel is a fixed number of millimetres on the floor.
Two patches differ by a shift: the distance the car travelled between the frames. Phase correlation
(cv2.phaseCorrelate, an FFT method) finds that shift with sub-pixel precision in well under a millisecond. A slow
car is compared with a frame up to 0.2 s older (a longer baseline is more precise).

What can go wrong, and what we do about it:
  * A glossy floor has little texture. The patch is high-passed (difference of Gaussians), which keeps the fine
    grain of the floor and of the rough tape and removes smooth gradients and soft reflections. When too little
    texture is left, the answer is "unknown" (None), never a made-up number.
  * The smooth edges of a tape running along the car show the sideways motion, not the forward one (the aperture
    problem: sliding along a line changes nothing). What is constant along the travel direction is removed, and a
    patch whose texture is one-dimensional in any direction (structure tensor) is rejected.
  * Burnt-out reflections (glare) do not move like the floor: patches with many saturated pixels are rejected.
  * When the head (pan / tilt) moves between the two frames, the floor seems to move although the car does not:
    the estimate is skipped while the camera pose differs by more than POSE_TOL_DEG.
  * "Standing still" makes the car kick its motors (drive.StartAssist), so it needs a clearly good match.
  * Single bad matches are removed by a median of the last 3 estimates and by plausibility limits.
  * Range: up to about 1 m/s at 15 fps (1.3 m/s at 20 fps); faster, the patches barely overlap and the answer is
    "unknown".

Threads: process() runs in the vision thread. The control thread reads speed_mps / moving / quality / ts, which
come from ONE tuple replaced atomically, so it never sees half an update.
"""
import math
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

PATCH_W, PATCH_H = 64, 96     # patch size in pixels (FFT-friendly); taller along the direction of travel
BAND_TOP = 0.5                # only the lower half of the image is used (fraction of the height)
BAND_TOP_FLOOR = 0.25         # [P3] Param vodo_floor_patch: the lower 3/4. With the 70 cm view the lower half gave a
                              # 6 x 9 cm patch; a 0.3 m/s car moves 3 cm between two frames at 10 fps: too little
                              # overlap, almost no answer (simulator, round 5b)
MARGIN = 0.03                 # keep this fraction of the image size away from the borders (car body, vignetting)
POSE_TOL_DEG = 0.5            # head moved more than this between two frames: skip (the floor seems to move)
MAX_GAP_S = 0.25              # frames further apart than this are not compared (dropped frames, pause)
MIN_TEXTURE = 0.6             # grey levels of high-passed texture needed (std); below = featureless floor
MIN_ISOTROPY = 0.02           # weakest / strongest gradient direction; below = 1-D texture (aperture problem)
MIN_RESPONSE = 0.3            # phase-correlation peak needed: pure noise reaches ~0.2, a good match 0.45-1.0
STILL_RESPONSE = 0.65         # ... and to say "standing still" (a still floor matches itself at ~0.9; [E] was 0.55:
                              # a MOVING floor under still reflections matches at zero shift with 0.45-0.6)
MAX_SHIFT = 0.35              # a shift above this fraction of the patch is unreliable (patches barely overlap)
KEY_SHIFT_PX = 8.0            # compare with an older frame until the floor has moved this far (patch pixels) ...
KEY_MAX_S = 0.2               # ... or for at most this long
MAX_SPEED_MPS = 2.5           # faster than this is a bad match, not the car
GLARE_LEVEL, GLARE_MAX = 245, 0.25   # more than 25 % of burnt-out pixels in the patch: reflections, give up
MOVING_ON, MOVING_OFF = 0.03, 0.015  # m/s, with hysteresis: above = moving, below = standing still
HOLD_S = 0.3                  # the last good estimate stays valid this long when frames are rejected
SMOOTH_N = 3                  # median of the last N good estimates
MASK_BRIGHT = True            # [P3] vodo_floor_patch: measure the floor only, fade out the tape and the reflections
BRIGHT_MIN = 15.0            # ... brighter than the patch's floor level by at least this (grey levels)
MIN_FLOOR_SHARE = 0.25       # ... and at least this share of the patch must be floor
# [E] a still overlay (floor reflections) on a moving floor: see _update. Zero-shift matches weaker than
# STILL_OVERLAY_MAX are checked for a second peak at least OVERLAY_PEAK high and OVERLAY_RATIO x the first.
STILL_OVERLAY_MAX, OVERLAY_PEAK, OVERLAY_RATIO = 0.9, 0.3, 0.5


def _second_peak(a, b, window, exclude_px=2):
    """(dx, dy, response) of the best phase-correlation peak AWAY from zero shift (sub-pixel: 3x3 centroid), with
    the same sign convention as cv2.phaseCorrelate(a, b), or None. response = sum of the 3x3 cells (~ the
    response cv2 gives for a clean match)."""
    A, B = np.fft.fft2(a * window), np.fft.fft2(b * window)
    R = np.conj(A) * B
    R /= np.maximum(np.abs(R), 1e-9)
    r = np.fft.fftshift(np.real(np.fft.ifft2(R)))
    h, w = r.shape
    cy, cx = h // 2, w // 2
    m = r.copy()
    m[cy - exclude_px:cy + exclude_px + 1, cx - exclude_px:cx + exclude_px + 1] = -1.0
    y, x = np.unravel_index(int(np.argmax(m)), m.shape)
    if not (1 <= y < h - 1 and 1 <= x < w - 1):
        return None
    cell = np.maximum(r[y - 1:y + 2, x - 1:x + 2], 0.0)
    s = float(cell.sum())
    if s <= 1e-9:
        return None
    oy = float((cell.sum(1) * np.arange(-1, 2)).sum()) / s
    ox = float((cell.sum(0) * np.arange(-1, 2)).sum()) / s
    return x - cx + ox, y - cy + oy, float(r[y - 1:y + 2, x - 1:x + 2].sum())


def frame_camera(perception, width, height, ts):
    """CameraModel for a frame of this size taken at time ts: the calibrated model, with the head's yaw / pitch at
    capture time when the pose history knows it (Perception.pose_at). Returns (model, (yaw, pitch) or None)."""
    cam = perception.camera_model(width, height)
    pose_at = getattr(perception, "pose_at", None)
    pose = None
    if callable(pose_at):
        try:
            pose = pose_at(ts)
        except Exception:          # no history yet, odd timestamps...: use the static model
            pose = None
    if pose is None:
        return cam, None
    cam = replace(cam, pitch_deg=float(pose.pitch_deg), yaw_deg=float(pose.yaw_deg))
    return cam, (float(pose.yaw_deg), float(pose.pitch_deg))


class _PatchGeometry:
    """Where the floor patch is, for one camera model: the metric rectangle, its homography and the image rows."""

    def __init__(self, cam, band_top=BAND_TOP):
        w, h = cam.width, cam.height
        mx, my = MARGIN * w, MARGIN * h
        u_mid = w / 2.0
        near_v, top_v = h - 1 - my, band_top * h
        Xn, Zn = (float(a) for a in cam.pixel_to_ground(u_mid, near_v))
        Xt, Zt = (float(a) for a in cam.pixel_to_ground(u_mid, (near_v + top_v) / 2.0))
        self.ok = all(math.isfinite(a) for a in (Xn, Zn, Xt, Zt)) and Zn > 0
        if not self.ok:
            return
        xc = Xt

        def corners(k):           # rectangle 2k wide (X) x 3k long (Z), its near edge at Zn
            X = np.array([xc - k, xc + k, xc + k, xc - k])
            Z = np.array([Zn + 3 * k, Zn + 3 * k, Zn, Zn])
            return X, Z

        def inside(k):
            X, Z = corners(k)
            uv = cam.ground_to_pixel(X, Z)
            return bool(np.all(np.isfinite(uv)) and np.all(uv[:, 0] >= mx) and np.all(uv[:, 0] <= w - 1 - mx)
                        and np.all(uv[:, 1] >= top_v) and np.all(uv[:, 1] <= h - 1))

        lo, hi = 0.0, 0.5
        for _ in range(24):       # largest rectangle that stays in the lower band of the image
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if inside(mid) else (lo, mid)
        if lo < 0.02:             # less than 4 x 6 cm of floor: the camera looks too far up or sideways
            self.ok = False
            return
        X, Z = corners(lo)
        uv = cam.ground_to_pixel(X, Z).astype(np.float64)
        self.px_per_m = PATCH_W / (2.0 * lo)
        self.size_m = (2.0 * lo, 3.0 * lo)
        self.r0 = max(0, int(math.floor(uv[:, 1].min())) - 2)
        self.r1 = min(h, int(math.ceil(uv[:, 1].max())) + 3)
        # Image pixels per patch pixel along the near edge: above ~2.5 the image is halved first, so the warp does
        # not alias the fine floor grain (aliased grain changes from frame to frame and ruins the match).
        near_len = float(np.hypot(*(uv[2] - uv[3])))
        self.down = 2 if near_len / PATCH_W > 2.5 else 1
        src = np.float32([[0, 0], [PATCH_W, 0], [PATCH_W, PATCH_H], [0, PATCH_H]])
        dst = np.float32([[u / self.down, (v - self.r0) / self.down] for u, v in uv])
        self.H = cv2.getPerspectiveTransform(src, dst)     # patch -> (reduced) band crop


class VisualOdometry:
    """Ground speed of the car from consecutive camera frames (see the module docstring)."""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.window = cv2.createHanningWindow((PATCH_W, PATCH_H), cv2.CV_32F)
        self._geom, self._geom_key = None, None
        self._prev = None          # (patch, ts, pose key, geometry key)
        self._recent = deque(maxlen=SMOOTH_N)    # (ts, forward m/s, sideways m/s) of the last good matches
        # (ts of the last good estimate, forward m/s, sideways m/s, moving, quality): replaced in one go
        self._out = (0.0, None, None, None, 0.0)
        self._moving = None
        self.reason = "no frames yet"
        self.cost_ms = 0.0
        self.frames, self.good = 0, 0

    # -- what the rest of the car reads (any thread) ------------------------------------------------------------
    @property
    def ts(self):
        return self._out[0]

    @property
    def speed_mps(self):
        """Forward speed in m/s (negative when reversing), None when unknown."""
        return self._fresh()[1]

    @property
    def lateral_mps(self):
        """Sideways speed of the floor patch in m/s (+ = car moving right), None when unknown."""
        return self._fresh()[2]

    @property
    def moving(self):
        """True / False, or None when unknown (no texture, head moving, glare, no recent frame)."""
        return self._fresh()[3]

    @property
    def quality(self):
        """0..1, the phase-correlation response of the last frame (0 = rejected)."""
        return self._out[4]

    def _fresh(self, now=None):
        out = self._out
        now = time.time() if now is None else now
        return out if out[1] is not None and now - out[0] <= HOLD_S else (out[0], None, None, None, out[4])

    def moving_at(self, now):
        """moving, judged at time `now` (None when the last good estimate is older than HOLD_S)."""
        return self._fresh(now)[3]

    def speed_at(self, now):
        return self._fresh(now)[1]

    def reset(self):
        self._prev = None
        self._recent.clear()
        self._moving = None
        self._out = (0.0, None, None, None, 0.0)

    # -- vision thread -----------------------------------------------------------------------------------------
    def process(self, frame, ts, perception):
        """Vision-thread entry: builds the frame's camera model (with the head pose at capture time) and updates."""
        if self.cfg is not None and not self.cfg["vodo_enabled"]:
            if self._prev is not None or self._out[1] is not None:
                self.reset()
            self.reason = "off"
            return None
        h, w = frame.shape[:2]
        cam, pose = frame_camera(perception, w, h, ts)
        return self.update(frame, ts, cam, pose)

    def update(self, frame, ts, cam, pose=None):
        """Add one frame (BGR or grey) taken at ts with camera model cam. Returns the new raw forward speed in m/s,
        or None when this frame gave no trustworthy estimate (self.reason says why)."""
        t0 = time.perf_counter()
        try:
            return self._update(frame, ts, cam, pose)
        finally:
            self.frames += 1
            self.cost_ms = 0.9 * self.cost_ms + 0.1 * (time.perf_counter() - t0) * 1000.0 if self.frames > 1 \
                else (time.perf_counter() - t0) * 1000.0

    def _reject(self, reason, quality=0.0):
        self.reason = reason
        o = self._out
        self._out = (o[0], o[1], o[2], o[3], quality)
        return None

    def _geometry(self, cam):
        floor = self._floor_patch()
        key = (floor, cam.width, cam.height, round(cam.hfov_deg, 2), round(cam.height_m, 4),
               round(cam.pitch_deg, 1), round(cam.yaw_deg, 1))
        if key != self._geom_key:
            self._geom, self._geom_key = _PatchGeometry(cam, BAND_TOP_FLOOR if floor else BAND_TOP), key
        return self._geom, key

    def _floor_patch(self):
        """[P3] Param vodo_floor_patch (off by default until the driving is re-tuned with a working speed)."""
        try:
            return bool(self.cfg is not None and self.cfg["vodo_floor_patch"])
        except KeyError:
            return False

    def _patch(self, frame, g):
        band = frame[g.r0:g.r1]
        if band.ndim == 3:
            band = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        if g.down == 2:
            band = cv2.pyrDown(band)
        p = cv2.warpPerspective(band, g.H, (PATCH_W, PATCH_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
        glare = float(np.count_nonzero(p >= GLARE_LEVEL)) / p.size
        p = p.astype(np.float32)
        # high-pass: fine grain and sharp edges stay, lighting gradients and soft reflections go
        hp = cv2.GaussianBlur(p, (0, 0), 0.8) - cv2.GaussianBlur(p, (0, 0), 4.0)
        if MASK_BRIGHT and self._floor_patch():
            # [P3] round 5b: the tape and the reflections are bright, smooth bands with strong edges; the floor grain
            # is weak. Their edges dominated the match: a curved tape slides along itself (it looks the same after
            # the car moved along it) and a reflection stays put, so the match said "standing still" at 0.3 m/s
            # (simulator: 2/3 of the answers ~0 m/s). Only the floor is measured: what is clearly brighter than the
            # patch's floor level (median + 3 robust deviations, at least BRIGHT_MIN grey levels), widened by a few
            # pixels, is faded out with a soft border (a hard one would itself be a pattern that does not move).
            med = float(np.median(p))
            mad = float(np.median(np.abs(p - med)))
            bright = (p > med + max(BRIGHT_MIN, 3.0 * 1.4826 * mad)).astype(np.uint8)
            if bright.any():
                bright = cv2.dilate(bright, np.ones((7, 7), np.uint8)).astype(np.float32)
                keep = 1.0 - cv2.GaussianBlur(bright, (0, 0), 2.0)
                if float(keep.mean()) < MIN_FLOOR_SHARE:
                    return hp * 0.0, 0.0, glare, 0.0       # (no floor left to measure: "too plain")
                hp *= keep
        # Remove what is constant along the direction of travel (each column's mean): the edges of a tape that runs
        # along the car say nothing about the forward motion, and once multiplied by the correlation window they
        # even look like a pattern that does not move, which pulls the match towards "standing still".
        hp -= hp.mean(axis=0, keepdims=True)
        texture = float(hp.std())
        # Is the texture two-dimensional? Structure tensor of the patch: the weakest / strongest gradient energy.
        # Smooth tape edges alone give ~0 (motion along the tape is invisible); floor grain or a rough tape surface
        # give 0.04 - 0.9.
        gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
        a, b, c = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
        half, disc = (a + b) / 2.0, math.sqrt(max(((a - b) / 2.0) ** 2 + c * c, 0.0))
        iso = (half - disc) / (half + disc) if half > 1e-9 else 0.0
        hp /= max(texture, 1e-3)
        return hp, texture, glare, iso

    def _update(self, frame, ts, cam, pose):
        g, gkey = self._geometry(cam)
        if not g.ok:
            self._prev = None
            return self._reject("camera does not see the floor near the car")
        patch, texture, glare, iso = self._patch(frame, g)
        pose_key = (0.0, 0.0) if pose is None else (float(pose[0]), float(pose[1]))
        cur = (patch, ts, pose_key, gkey)
        # The reference ("key") frame is kept while the floor has moved only a little, so a slow car is measured
        # over a longer baseline (a 0.1 m/s car moves only ~2 patch pixels between two frames; the match error is
        # a fixed ~0.1-0.2 px, so comparing with a frame 0.2 s older is ~4x more precise).
        key = self._prev
        if glare > GLARE_MAX:
            self._prev = None
            return self._reject(f"glare ({glare * 100:.0f} % burnt out)")
        if texture < MIN_TEXTURE:
            self._prev = None
            return self._reject("floor too plain to measure")
        if iso < MIN_ISOTROPY:
            self._prev = None
            return self._reject("only lines along the way (cannot see the motion along them)")
        if key is None:
            self._prev = cur
            return self._reject("first frame")
        dt = ts - key[1]
        if not (0.0 < dt <= MAX_GAP_S):
            self._prev = cur
            return self._reject("frames too far apart")
        if max(abs(pose_key[0] - key[2][0]), abs(pose_key[1] - key[2][1])) > POSE_TOL_DEG:
            self._prev = cur
            return self._reject("head moving")
        if gkey != key[3]:
            self._prev = cur
            return self._reject("camera geometry changed")
        # copies: OpenCV's phaseCorrelate applies the window to its inputs IN PLACE (seen with OpenCV 5)
        (dx, dy), response = cv2.phaseCorrelate(key[0].copy(), patch.copy(), self.window)
        if math.hypot(dx, dy) < 1.0 and response < STILL_OVERLAY_MAX:
            # [E] Reflections of windows and lamps on a glossy floor stay put in the picture while the floor moves:
            # their match is at zero shift and can win over the floor's own (simulator, round 5: the car rolling at
            # 0.175 m/s was "standing still", so the start assist kicked it again and again and finally raised "car
            # does not move"). A still floor matches itself at ~0.9-1.0 with no other peak (real recordings: second
            # peak < 0.3); a moving floor under a still overlay leaves a second clear peak at the real shift.
            moved = _second_peak(key[0], patch, self.window)
            if moved is not None and moved[2] >= OVERLAY_PEAK and moved[2] >= OVERLAY_RATIO * response:
                dx, dy, response = moved
        quality = float(min(max(response, 0.0), 1.0))
        if not (math.isfinite(dx) and math.isfinite(dy)) or response < MIN_RESPONSE:
            self._prev = cur
            return self._reject(f"no clear match ({response:.2f})", quality=quality)
        if abs(dx) > MAX_SHIFT * PATCH_W or abs(dy) > MAX_SHIFT * PATCH_H:
            self._prev = cur
            return self._reject("jump too big", quality=quality)
        if math.hypot(dx, dy) > KEY_SHIFT_PX or dt >= KEY_MAX_S - 1e-6:
            self._prev = cur
        # Patch rows grow towards the car: driving forward, the floor slides DOWN the patch (dy > 0).
        fwd = dy / g.px_per_m / dt
        side = -dx / g.px_per_m / dt          # the floor slides left when the car moves right
        if math.hypot(fwd, side) > MAX_SPEED_MPS:
            return self._reject("implausible speed", quality=quality)
        if math.hypot(fwd, side) < MOVING_ON and response < STILL_RESPONSE:
            # "standing still" triggers start kicks: it must come from a clear match (a still floor matches itself
            # almost perfectly, ~0.9), not from a weak peak that happened to fall near zero
            return self._reject(f"unsure whether moving ({response:.2f})", quality=quality)
        self._recent.append((ts, fwd, side))
        while self._recent and ts - self._recent[0][0] > HOLD_S:
            self._recent.popleft()
        f = float(np.median([r[1] for r in self._recent]))
        s = float(np.median([r[2] for r in self._recent]))
        v = math.hypot(f, s)
        if v >= MOVING_ON:
            self._moving = True
        elif v <= MOVING_OFF:
            self._moving = False
        elif self._moving is None:
            self._moving = v > (MOVING_ON + MOVING_OFF) / 2
        self.good += 1
        self.reason = "ok"
        self._out = (ts, f, s, self._moving, quality)
        return fwd

    def snapshot(self, now=None):
        ts, f, s, moving, q = self._fresh(now)
        return {"speed_mps": None if f is None else round(f, 3), "moving": moving, "quality": round(q, 2),
                "reason": self.reason, "cost_ms": round(self.cost_ms, 2)}


class DriveCalibrator:
    """Passive drive calibration: learns how fast the car goes for a given motor power, while it drives.

    Whenever the car drives fairly straight at a steady power (no kick, no nitro, no drift) and the visual
    odometry is sure of the speed, one sample (power %, speed m/s) is kept. From them:
      * suggest_car_speed_mps: the speed at 100 % that the pilot's linear model (speed = power / 100 x
        car_speed_mps) should use: least squares through the origin, so it is right where the car actually drives;
      * suggest_min_drive: where the straight line through the samples reaches zero speed, i.e. the real power
        below which the car stops rolling (only when the samples cover a spread of powers).
    """

    SAMPLE_EVERY_S = 0.1
    STEADY_S = 0.6           # the power must have been steady this long (the car has finished accelerating)
    STEADY_PCT = 3.0
    MAX_STEER = 0.15
    MIN_SAMPLES = 20
    KEEP = 400

    def __init__(self):
        self.samples = deque(maxlen=self.KEEP)
        self._steady_since, self._power, self._last = None, None, 0.0

    def reset(self):
        self.samples.clear()
        self._steady_since, self._power = None, None

    def observe(self, now, power_pct, steer, speed_mps, assisted=False):
        """power_pct: mean of the two wheel commands (signed, before the motor_reversed flag); assisted = a start
        kick, nitro or drift is acting (the power does not say what the car does)."""
        if assisted or abs(steer) > self.MAX_STEER or abs(power_pct) < 1.0:
            self._steady_since, self._power = None, None
            return
        if self._power is None or abs(power_pct - self._power) > self.STEADY_PCT:
            self._steady_since, self._power = now, power_pct
            return
        if now - self._steady_since < self.STEADY_S or speed_mps is None or now - self._last < self.SAMPLE_EVERY_S:
            return
        if speed_mps * power_pct < 0:          # the floor moving against the power: a bad match, not a sample
            return
        self._last = now
        self.samples.append((abs(power_pct), abs(speed_mps)))

    def suggestion(self):
        """(car_speed_mps or None, min_drive % or None, number of samples)."""
        samples = list(self.samples)        # one C-level copy: the control thread may append meanwhile
        n = len(samples)
        if n < self.MIN_SAMPLES:
            return None, None, n
        P = np.array([s[0] for s in samples])
        V = np.array([s[1] for s in samples])
        k = float((P * V).sum() / max((P * P).sum(), 1e-9))
        car_speed = round(100.0 * k, 3)
        min_drive = None
        if P.max() - P.min() >= 10.0:
            a, b = np.polyfit(P, V, 1)
            if a > 1e-4:
                p0 = -b / a
                if 0.0 <= p0 <= 60.0:
                    min_drive = round(p0, 1)
        return car_speed, min_drive, n

    def apply(self, cfg):
        """UI "apply_drive_cal": copy the suggested speed at 100 % into car_speed_mps.
        Returns (event kind, text, level) for the event the core raises."""
        speed, min_drive, n = self.suggestion()
        if speed is None:
            return ("blocked", f"Not enough speed measurements yet ({n} of {self.MIN_SAMPLES}): drive fairly straight "
                               f"at a steady power for a few seconds, with 'Measure the speed with the camera' on.", "warn")
        old = float(cfg["car_speed_mps"])
        cfg.set("car_speed_mps", speed)
        text = (f"Car speed at 100% set to {float(cfg['car_speed_mps']):.2f} m/s (was {old:.2f}), "
                f"from {n} camera measurements.")
        if min_drive is not None:
            text += f" The car seems to stop rolling below about {min_drive:.0f}% (Min. motor power: {cfg['min_drive']}%)."
        return "saved", text, "info"


def telemetry(vodo, cal, assist, now=None):
    """core.snapshot()["vodo"]: measured speed, drive-calibration suggestion and start-assist state for the UI."""
    d = vodo.snapshot(now)
    speed, min_drive, n = cal.suggestion()
    d.update(suggest_car_speed_mps=speed, suggest_min_drive=min_drive, samples=n,
             kicking=assist.kicking, kicks=assist.kicks, retries=assist.retries)
    return d

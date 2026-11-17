"""Guided camera calibration ([B], November 2026).

Why: the floor geometry (car/geometry.py) turns pixels into centimetres. It needs the lens height, the field of
view, and where the camera looks (yaw, pitch). The camera is on a pan-tilt head that moves (presets, the pad, the
gaze controller), so the geometry must know how the servo angles map to the camera's angles
(car/camera_pose.py: pitch = cam_pitch_deg + tilt_gain * (tilt - calib_tilt), yaw = pan_gain * (pan - calib_pan)).
Before, the camera was calibrated at ONE servo position and every metric value went wrong as soon as the head
moved. This module measures the whole mapping, step by step, each step skippable and redoable:

  a. height      lens height, typed by the user (stored for the reference pose)
  b. pitch_fov   two tape strips across the floor at known distances D1 < D2 -> pitch at the calibration tilt and
                 the field of view (found automatically, or by clicking the strips)
  c. straight    car on a straight tape: the pan angle at which the camera looks along the car (yaw 0)
  d. tilt_gain   strips still on the floor: the car tilts the head by +/-12 deg and re-measures the pitch
  e. pan_gain    straight tape: the car pans the head by +/-20 deg and measures how the tape's heading turns
  f. lag         the car steps the head and times when the picture moves (servo + camera delay)
  g. verify      straight tape: the car moves the head to five poses; the tape must stay at the same place

Automatic steps are small generator "scripts" advanced once per control tick (tick(): never blocks the 50 Hz loop).
The measurements are taken in the vision thread (probe(), called by Perception after each frame) only while a
step asks for them, so calibration costs nothing when it is not running. Nothing runs while the autopilot is on,
and the car never drives during an automatic step (drive commands are zeroed, the autopilot cannot start).
"""
import math
import threading
import time

import cv2
import numpy as np

from .camera_pose import CameraPose, camera_for_pose, lens_offset, servo_to_pose
from .geometry import calibrate_pitch
from .perception import solve_pitch_fov

STEPS = ("height", "pitch_fov", "straight", "tilt_gain", "pan_gain", "lag", "verify")
BIT = {s: 1 << i for i, s in enumerate(STEPS)}
AUTO_STEPS = ("pitch_fov", "straight", "tilt_gain", "pan_gain", "lag", "verify")
SETTLE_S = 0.45          # after the head stopped moving (plus the servo lag) before frames are measured
TILT_STEP_DEG = 12.0
PAN_STEP_DEG = 20.0
LAG_STEP_DEG = 12.0
STRIP_PROC_W = 320       # strip finder works on a small grey image (cheap on the Pi)


# ------------------------------------------------------------------------------------------------ image measurements
def find_strips(frame, min_contrast=10.0, slices=7, max_strips=4):
    """Tape strips lying ACROSS the floor: bright bands that run (nearly) horizontally through the picture.

    The central 70 % of the image is cut into vertical slices; in each slice the mean brightness of every row is
    taken, and a grey-level top-hat along the rows keeps what is brighter than its surroundings and thinner than
    the window (a strip; a tape running along the car is the same on every row and gives nothing). Peaks found at
    consistent rows in at least 4 slices form a strip, fitted by a straight line v = a + b u.
    Returns [{"u", "v" (row at the image centre column), "slope", "strength", "n"}] in full-frame pixels, nearest
    (lowest in the picture) first."""
    H0, W0 = frame.shape[:2]
    s = STRIP_PROC_W / float(W0)
    small = cv2.resize(frame, (STRIP_PROC_W, max(8, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) if small.ndim == 3 else small.astype(np.float32)
    H, W = g.shape
    x0, x1 = int(0.15 * W), int(0.85 * W)
    edges = np.linspace(x0, x1, slices + 1).astype(int)
    prof = np.stack([g[:, edges[i]:edges[i + 1]].mean(1) for i in range(slices)], 1)        # (H, slices)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(H * 0.17)) | 1))
    th = prof - cv2.morphologyEx(prof, cv2.MORPH_OPEN, k)
    ucent = (edges[:-1] + edges[1:]) / 2.0
    peaks = []                                     # per slice: [(v, strength)]
    for j in range(slices):
        col = th[:, j]
        on = np.r_[False, col > min_contrast, False]
        st, en = np.nonzero(on[1:] & ~on[:-1])[0], np.nonzero(~on[1:] & on[:-1])[0]
        pj = []
        for a, b in zip(st, en):
            if b - a < 2:
                continue
            w = col[a:b] - min_contrast * 0.5
            pj.append((float((np.arange(a, b) * w).sum() / w.sum()), float(col[a:b].max())))
        peaks.append(pj)
    lines, used = [], set()
    order = sorted(range(slices), key=lambda j: abs(j - slices // 2))
    for js in order:
        for (vs, ss) in peaks[js]:
            if (js, round(vs, 3)) in used:
                continue
            members = [(ucent[js], vs, ss, (js, round(vs, 3)))]
            for j in range(slices):
                if j == js or not peaks[j]:
                    continue
                du = ucent[j] - ucent[js]
                tol = 4.0 + 0.35 * abs(du)            # strips may be slanted (head panned, car not square)
                best = min(peaks[j], key=lambda p: abs(p[0] - vs))
                if abs(best[0] - vs) <= tol and (j, round(best[0], 3)) not in used:
                    members.append((ucent[j], best[0], best[1], (j, round(best[0], 3))))
            if len(members) < 4:
                continue
            us = np.array([m[0] for m in members])
            vv = np.array([m[1] for m in members])
            b, a = np.polyfit(us, vv, 1)
            keep = np.abs(a + b * us - vv) < 3.0
            if keep.sum() < 4:
                continue
            b, a = np.polyfit(us[keep], vv[keep], 1)
            for m, kk in zip(members, keep):
                if kk:
                    used.add(m[3])
            uc = W / 2.0
            lines.append({"u": (uc + 0.5) / s - 0.5, "v": (a + b * uc + 0.5) / s - 0.5, "slope": float(b),
                          "strength": float(np.mean([m[2] for m, kk in zip(members, keep) if kk])),
                          "n": int(keep.sum())})
    lines.sort(key=lambda d: -d["strength"])
    lines = lines[:max_strips]
    lines.sort(key=lambda d: -d["v"])
    return lines


def tape_line(points, z_min=0.05, z_max=1.0):
    """Straight-line fit (total least squares) of the detected tape in the car frame.
    Returns {"heading" (deg, + = heads right), "x0" (X under the lens, m), "x30" (X at 30 cm), "rms", "n"} or None."""
    P = np.asarray(points, float).reshape(-1, 2) if points is not None and len(points) else np.zeros((0, 2))
    P = P[(P[:, 1] >= z_min) & (P[:, 1] <= z_max)]
    if len(P) < 4 or np.ptp(P[:, 1]) < 0.08:
        return None
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    d = evec[:, 1]
    if d[1] < 0:
        d = -d
    if d[1] < 0.2:
        return None                                  # runs across the car, not along it
    n = np.array([d[1], -d[0]])
    rms = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    x_at = lambda z: float(c[0] + (z - c[1]) * d[0] / d[1])  # noqa: E731
    return {"heading": math.degrees(math.atan2(d[0], d[1])), "x0": x_at(0.0), "x30": x_at(0.30), "rms": rms,
            "n": int(len(P))}


def image_shift(ref, img):
    """Horizontal / vertical shift (pixels of the small image) between two small grey frames (phase correlation)."""
    (dx, dy), resp = cv2.phaseCorrelate(ref, img, cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F))
    return float(dx), float(dy), float(resp)


def _small_grey(frame, w=160):
    h = max(8, int(round(frame.shape[0] * w / frame.shape[1])))
    g = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return (cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g).astype(np.float32)


def pitch_from_strip(cfg, yaw_deg, u, v, dist_m, w, h, hfov_deg=None):
    """Camera pitch that puts image point (u, v) on the floor at car-frame distance dist_m, with the lever arm
    (the lens height and position change with the pitch: fixed-point iterations)."""
    c = cfg.as_dict() if hasattr(cfg, "as_dict") else dict(cfg)
    if hfov_deg is not None:
        c = dict(c, cam_hfov_deg=hfov_deg)
    p = float(c["cam_pitch_deg"])
    for _ in range(4):
        cam = camera_for_pose(c, CameraPose(yaw_deg, p), w, h)
        # calibrate_pitch keeps the lens where `cam` puts it and searches the pitch (bisection)
        p_new = calibrate_pitch(cam, v, dist_m, u)
        if abs(p_new - p) < 1e-3:
            return p_new
        p = p_new
    return p


def _median(xs):
    return float(np.median(np.asarray(xs, float))) if len(xs) else float("nan")


# ------------------------------------------------------------------------------------------------ the state machine
class CalibrationError(Exception):
    pass


class Calibration:
    def __init__(self, core):
        self.core = core
        self.cfg = core.cfg
        self.perc = core.vision.perception
        self.perc.probe = self.probe
        self.perc.calib_draw = self.draw
        self._lock = threading.Lock()
        self.open = False                # dialog open: live measurements and overlay
        self.step = None                 # automatic step running
        self.phase = ""                  # what it is doing (shown in the dialog)
        self.progress = 0.0
        self.error = ""
        self.results = {}                # step -> dict shown in the dialog (this session)
        self.live = {}                   # live measurements (vision thread)
        self.now = time.time()
        self._gen = None
        self._req = None                 # (kind, since_ts)
        self._samples = []
        self._shift_ref = None
        self._live_hist = []             # (t, offset_cm, heading) for the live spread
        self._frame_n = 0
        self._home = None                # head pose to return to after a cancelled step

    # ------------------------------------------------------------------ status
    def done(self):
        return int(self.cfg["cam_calib_done"])

    def _mark(self, step, ok=True):
        bits = self.done()
        bits = (bits | BIT[step]) if ok else (bits & ~BIT[step])
        self.cfg.set("cam_calib_done", bits)

    @property
    def running(self):
        return self._gen is not None

    def snapshot(self):
        live = self.live
        return {"open": self.open, "step": self.step, "phase": self.phase, "progress": round(self.progress, 2),
                "error": self.error, "done": self.done(), "results": dict(self.results),
                "live": live if self.open else {}}

    # ------------------------------------------------------------------ UI messages
    def handle(self, msg):
        """Calibration messages, and the guards that keep the car still while an automatic step runs.
        Returns True when the message was fully handled here."""
        t = msg.get("t")
        cfg, core = self.cfg, self.core
        if self.running:
            if t == "drive":                     # the car never drives during an automatic step
                msg["throttle"], msg["steer"], msg["nitro"], msg["diff"] = 0.0, 0.0, False, False
                return False
            if t == "autopilot" and msg.get("on"):
                core._event("blocked", "Calibration running: cancel it before starting the autopilot.", "warn")
                return True
            if t in ("cam", "cam_rate", "cam_preset", "cam_set_center", "cam_save_line"):
                return True                      # the calibration moves the head itself
        if t == "set" and msg.get("key") in ("cam_pan_reversed", "cam_tilt_reversed"):
            self.set_reversed(msg["key"], bool(msg.get("value")))
            return True
        if t == "cam_set_center":
            # The console's help says "move the camera until it looks straight ahead, press Set current as centre":
            # until the 'straight ahead' step has measured it, that is our best straight-ahead pan. The tilt
            # reference (cam_calib_tilt) is NOT touched: it belongs with cam_pitch_deg.
            if not self.done() & BIT["straight"]:
                cfg.set("cam_calib_pan", core.pan_t)
            return False
        if t == "calibrate_pitch":               # (one-strip calibration from the old dialog)
            d, v, u = _num(msg, "distance_cm"), _num(msg, "v", -1.0), _num(msg, "u", 0.5)
            self.solve_clicks([(u, v, d)])
            return True
        if t == "calibrate_geometry":            # (two-strip calibration from the old dialog)
            try:
                marks = [(float(m.get("u", 0.5)), float(m["v"]), float(m["d_cm"])) for m in msg.get("marks", [])]
            except (KeyError, TypeError, ValueError):
                marks = []
            self.solve_clicks(marks)
            return True
        if not (isinstance(t, str) and t.startswith("calib_")):
            return False
        if t == "calib_open":
            self.open = True
            self.error = ""
            self._live_hist = []
        elif t == "calib_close":
            self.cancel("dialog closed")
            self.open = False
            self.live = {}
        elif t == "calib_height":
            self.set_height(_num(msg, "cm"))
        elif t == "calib_click":
            try:
                marks = [(float(m["u"]), float(m["v"]), float(m["d_cm"])) for m in msg.get("marks", [])]
            except (KeyError, TypeError, ValueError):
                marks = []
            self.solve_clicks(marks)
        elif t == "calib_run":
            self.start(msg.get("step"), msg)
        elif t == "calib_cancel":
            self.cancel("cancelled")
        elif t == "calib_reset":
            self.reset_step(msg.get("step"))
        elif t == "calib_live_reset":
            self._live_hist = []
        return True

    # ------------------------------------------------------------------ direct steps
    def set_height(self, cm):
        """Lens height measured NOW (at the current head pose). Stored for the reference pose, so the model gives
        exactly this height at the current pose whatever the lever arm."""
        if not 3.0 <= cm <= 40.0:
            self.core._event("blocked", "Lens height: enter 3-40 cm (from the floor to the middle of the lens).", "warn")
            return
        pose = servo_to_pose(self.cfg, self.core.pan, self.core.tilt)
        dy = lens_offset(self.cfg, pose)[1]
        self.cfg.set("cam_height_cm", cm - dy * 100.0)
        self._mark("height")
        self.results["height"] = {"cm": round(cm, 1)}
        self.core._event("saved", f"Lens height {cm:.1f} cm saved.")

    def solve_clicks(self, marks):
        """Pitch (+ field of view with two marks) from strips clicked in the picture: marks = [(u, v, d_cm)] with
        u, v = fractions of the picture. A click is snapped to the strip found nearby (more precise than a click)."""
        core, perc = self.core, self.perc
        ok = [(u, v, d) for u, v, d in marks if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 and 5.0 <= d <= 150.0]
        if not ok or len(ok) > 2:
            core._event("blocked", "Enter the strip distance(s) (5-150 cm) and click on the strip(s).", "warn")
            return None
        w, h = perc.frame_size
        strips = (self.live.get("strips") or []) if self.open else []
        pts = []
        for u, v, d in ok:
            px, py = u * w - 0.5, v * h - 0.5
            near = [s for s in strips if abs(s["v"] + s["slope"] * (px - s["u"]) - py) < 0.05 * h]
            if near:
                s = min(near, key=lambda s: abs(s["v"] + s["slope"] * (px - s["u"]) - py))
                py = s["v"] + s["slope"] * (px - s["u"])
            pts.append((px, py, d / 100.0))
        return self._store_pitch_fov(pts, source="clicks")

    def _store_pitch_fov(self, pts, source):
        """pts: [(u_px, v_px, distance_m)] x 1 or 2 at the CURRENT head pose. Stores the result (step b)."""
        core, cfg, perc = self.core, self.cfg, self.perc
        w, h = perc.frame_size
        pose = servo_to_pose(cfg, core.pan, core.tilt)
        here = camera_for_pose(cfg, pose, w, h)       # where the lens is now, per the current model
        H = here.height_m
        if len(pts) == 2:
            solved = solve_pitch_fov(H, w, h, pts, pose.yaw_deg)
            if solved is None:
                core._event("blocked", "Could not solve the camera geometry: check the lens height and the two distances; "
                                       "the nearer strip must be lower in the picture.", "warn")
                return None
            pitch, fov = solved
        else:
            (u, v, d), = pts
            pitch, fov = calibrate_pitch(here, v, d, u), float(cfg["cam_hfov_deg"])
        # the current pose becomes the reference pose: the lens height there is H, the tilt is the calibration tilt
        # (cam_calib_tilt is a whole number of degrees: the pitch is moved to that tilt with the tilt gain)
        tilt_ref = round(core.tilt)
        pitch_ref = pitch + float(cfg["cam_tilt_gain"]) * (tilt_ref - core.tilt)
        cfg.set("cam_height_cm", H * 100.0)
        cfg.set("cam_pitch_deg", pitch_ref)
        cfg.set("cam_hfov_deg", fov)
        cfg.set("cam_calib_tilt", tilt_ref)
        if not self.done() & BIT["straight"]:
            cfg.set("cam_calib_pan", core.pan)        # best guess of "straight ahead" until step c measures it
        cfg.set("cam_calibrated", True)
        self._mark("pitch_fov")
        self.results["pitch_fov"] = {"pitch": round(pitch, 2), "fov": round(fov, 1), "tilt": round(core.tilt, 1),
                                     "pan": round(core.pan, 1), "source": source, "strips": len(pts)}
        core._event("saved", f"Camera calibrated: tilt {pitch:.1f} deg, field of view {fov:.0f} deg"
                             + ("" if len(pts) == 2 else " (one strip: field of view kept)") + ".")
        return pitch, fov

    def reset_step(self, step):
        """Forget a step's result: its values go back to the defaults (the step can then be redone)."""
        from .config import SPEC
        keys = {"height": (), "pitch_fov": (), "straight": ("cam_calib_pan",), "tilt_gain": ("cam_tilt_gain",),
                "pan_gain": ("cam_pan_gain",), "lag": ("cam_servo_lag_s",), "verify": ()}.get(step)
        if keys is None:
            return
        for k in keys:
            self.cfg.set(k, SPEC[k].default)
        self._mark(step, False)
        self.results.pop(step, None)

    def set_reversed(self, key, value):
        """Ticking "Reverse pan / tilt" flips the meaning of the logical servo angles (physical = 180 - logical).
        Convert everything that is stored as a logical angle so the head does not jump and the calibration stays
        valid: references (180 - x), gains (sign), presets, limits, and the current position."""
        cfg, core = self.cfg, self.core
        if bool(cfg[key]) == value:
            return
        axis = "pan" if key == "cam_pan_reversed" else "tilt"
        ref = "cam_calib_pan" if axis == "pan" else "cam_calib_tilt"
        gain = "cam_pan_gain" if axis == "pan" else "cam_tilt_gain"
        cfg.set(ref, 180.0 - float(cfg[ref]))
        cfg.set(gain, -float(cfg[gain]))
        for k in (f"cam_center_{axis}", f"line_{axis}"):
            cfg.set(k, 180.0 - float(cfg[k]))
        lo, hi = float(cfg[f"cam_{axis}_min"]), float(cfg[f"cam_{axis}_max"])
        cfg.set(f"cam_{axis}_min", 180.0 - hi)
        cfg.set(f"cam_{axis}_max", 180.0 - lo)
        if axis == "pan":
            core.pan, core.pan_t = 180.0 - core.pan, 180.0 - core.pan_t
        else:
            core.tilt, core.tilt_t = 180.0 - core.tilt, 180.0 - core.tilt_t
        cfg.set(key, value)
        core._event("saved", f"{'Pan' if axis == 'pan' else 'Tilt'} direction reversed: the camera calibration and "
                             f"presets were converted, nothing needs redoing.")

    # ------------------------------------------------------------------ automatic steps
    def start(self, step, msg=None):
        core = self.core
        if step not in AUTO_STEPS:
            return False
        if self.running:
            core._event("blocked", "A calibration step is already running.", "warn")
            return False
        if core.mode == "auto":
            core._event("blocked", "Switch the autopilot off before calibrating.", "warn")
            return False
        self.error, self.phase, self.progress = "", "starting", 0.0
        self.step = step
        self._home = (core.pan_t, core.tilt_t)
        core.drive = {"throttle": 0.0, "steer": 0.0, "nitro": False, "diff": False, "ts": 0.0}
        core.cam_vel = (0.0, 0.0, 0.0)
        script = {"pitch_fov": self._run_pitch_fov, "straight": self._run_straight, "tilt_gain": self._run_tilt_gain,
                  "pan_gain": self._run_pan_gain, "lag": self._run_lag, "verify": self._run_verify}[step]
        self._gen = script(msg or {})
        return True

    def cancel(self, why="cancelled"):
        if not self.running:
            return
        self._gen = None
        with self._lock:
            self._req = None
        if self._home is not None:
            self.core.pan_t, self.core.tilt_t = self._home
            self.core._clamp_cam()
        self.error = f"{self.step}: {why}"
        self.step, self.phase, self.progress = None, "", 0.0

    def tick(self, now):
        """Advance the running step by one control tick (cheap: the image work is done in the vision thread)."""
        self.now = now
        if not self.running:
            return
        core = self.core
        if core.mode == "auto" or core.estop or not core.link_ok:
            self.cancel("stopped (autopilot, emergency stop or console disconnected)")
            return
        try:
            next(self._gen)
        except StopIteration:
            self._gen = None
            self.step, self.phase, self.progress = None, "", 1.0
        except CalibrationError as e:
            step = self.step
            self.cancel(str(e))
            self.error = f"{step}: {e}"
            core._event("blocked", f"Calibration ({step}): {e}", "warn")
        except Exception as e:                      # a bug must not stop the control loop
            print("calibration error:", repr(e))
            step = self.step
            self.cancel(repr(e))
            self.error = f"{step}: internal error {e!r}"

    # helpers used by the scripts ("yield" = wait one control tick)
    def _move(self, pan, tilt, extra=0.0):
        core, cfg = self.core, self.cfg
        core.pan_t, core.tilt_t = float(pan), float(tilt)
        core._clamp_cam()
        while abs(core.pan - core.pan_t) > 0.01 or abs(core.tilt - core.tilt_t) > 0.01:
            yield
        t_end = self.now + SETTLE_S + float(cfg["cam_servo_lag_s"]) + extra
        while self.now < t_end:
            yield

    def _collect(self, kind, n, timeout=4.0):
        """Ask the vision thread for n measurements of `kind` from frames taken from now on."""
        since = self.now
        with self._lock:
            self._samples = []
            self._req = (kind, since)
        t_end = self.now + timeout
        while True:
            with self._lock:
                got = [s for s in self._samples if s["ts"] >= since]
            if len(got) >= n or self.now > t_end:
                break
            yield
        with self._lock:
            self._req = None
        return got

    def _strips_at_pose(self, n=4):
        """Median rows of the two strips (near, far) seen from the current pose, or raises."""
        got = yield from self._collect("strips", n)
        two = [s for s in got if len(s["strips"]) >= 2]
        if len(two) < max(2, n // 2):
            raise CalibrationError("could not see the two tape strips across the floor (lay them flat, about "
                                   "30 and 60 cm in front of the lens, well lit)")
        near = [s["strips"][0] for s in two]       # lowest in the picture = nearest
        far = [s["strips"][1] for s in two]
        f = lambda lst, k: _median([x[k] for x in lst])  # noqa: E731
        return ({"u": f(near, "u"), "v": f(near, "v"), "slope": f(near, "slope")},
                {"u": f(far, "u"), "v": f(far, "v"), "slope": f(far, "slope")}, two[-1]["size"])

    def _tape_at_pose(self, n=4):
        """Median tape measurement at the current pose: true camera yaw (from the tape's heading), etc."""
        got = yield from self._collect("tape", n)
        ok = [s for s in got if s.get("line")]
        if len(ok) < max(2, n // 2):
            raise CalibrationError("could not see a straight tape (put the car on a straight tape, pointing along it)")
        return {"yaw_true": _median([s["yaw_model"] - s["line"]["heading"] for s in ok]),
                "yaw_model": _median([s["yaw_model"] for s in ok]),
                "heading": _median([s["line"]["heading"] for s in ok]),
                "x0": _median([s["line"]["x0"] for s in ok]), "x30": _median([s["line"]["x30"] for s in ok]),
                "width": _median([s["width"] for s in ok if s.get("width")]) if any(s.get("width") for s in ok)
                else None, "pitch_model": _median([s["pitch_model"] for s in ok])}

    def _limits(self, axis):
        return float(self.cfg[f"cam_{axis}_min"]), float(self.cfg[f"cam_{axis}_max"])

    # ---- b: pitch + field of view from the two strips, found automatically
    def _run_pitch_fov(self, msg):
        core = self.core
        d1, d2 = _num(msg, "d1_cm", 30.0), _num(msg, "d2_cm", 60.0)
        if not (5.0 <= d1 < d2 <= 150.0):
            raise CalibrationError("D1 and D2 must be 5-150 cm, D1 < D2")
        pan = float(self.cfg["cam_calib_pan"]) if self.done() & BIT["straight"] else core.pan_t
        self.phase = "looking straight ahead"
        yield from self._move(pan, round(core.tilt_t))      # whole degrees: cam_calib_tilt is stored as an integer
        self.phase, self.progress = "finding the strips", 0.3
        near, far, (w, h) = yield from self._strips_at_pose(5)
        sx, sy = self.perc.frame_size[0] / w, self.perc.frame_size[1] / h
        pts = [(near["u"] * sx, near["v"] * sy, d1 / 100.0), (far["u"] * sx, far["v"] * sy, d2 / 100.0)]
        if self._store_pitch_fov(pts, source="automatic") is None:
            raise CalibrationError("the strips found do not fit the distances: check D1, D2 and the lens height")
        self.progress = 1.0

    # ---- c: straight-ahead pan from a straight tape along the car
    def _run_straight(self, msg):
        core, cfg = self.core, self.cfg
        lo, hi = self._limits("pan")
        pan, tilt = core.pan_t, core.tilt_t
        prev = None
        for it in range(7):
            self.phase, self.progress = f"measuring the tape (try {it + 1})", min(0.9, 0.15 * (it + 1))
            yield from self._move(pan, tilt)
            m = yield from self._tape_at_pose(4)
            y = m["yaw_true"]                         # where the camera really looks (+ = right of the car's axis)
            if abs(y) < 0.4:
                break
            g = float(cfg["cam_pan_gain"]) or -1.0    # deg of yaw per pan degree (sign included)
            if prev is not None and abs(pan - prev[0]) > 0.5:
                slope = (y - prev[1]) / (pan - prev[0])     # measured: works even if the configured gain is wrong
                if 0.3 <= abs(slope) <= 3.0:
                    g = slope
            prev = (pan, y)
            new = float(np.clip(pan - float(np.clip(y / g, -25.0, 25.0)), lo, hi))
            if abs(new - pan) < 0.05:
                raise CalibrationError("the pan servo cannot turn far enough to look straight ahead (check the pan "
                                       "limits)")
            pan = new
        else:
            raise CalibrationError("the tape heading did not settle (is the tape straight and the car parallel to it?)")
        g = float(cfg["cam_pan_gain"]) or -1.0
        straight = float(np.clip(pan - y / g, lo, hi))
        cfg.set("cam_calib_pan", straight)
        core.pan_t = straight
        self._mark("straight")
        self.results["straight"] = {"pan": round(straight, 1), "residual_deg": round(y, 2),
                                    "tape_x_cm": round(m["x0"] * 100, 1)}
        core._event("saved", f"Straight ahead = pan {straight:.1f} deg. The tape is {abs(m['x0']) * 100:.1f} cm "
                             f"{'right' if m['x0'] > 0 else 'left'} of the lens.")
        self.progress = 1.0

    # ---- d: tilt gain from the strips at three tilts
    def _run_tilt_gain(self, msg):
        core, cfg = self.core, self.cfg
        d1, d2 = _num(msg, "d1_cm", 30.0), _num(msg, "d2_cm", 60.0)
        if not (5.0 <= d1 < d2 <= 150.0):
            raise CalibrationError("D1 and D2 must be 5-150 cm, D1 < D2")
        lo, hi = self._limits("tilt")
        pan, tilt0 = core.pan_t, core.tilt_t
        step = float(_num(msg, "step_deg", TILT_STEP_DEG))
        step = min(step, tilt0 - lo, hi - tilt0)
        if step < 4.0:
            raise CalibrationError("the tilt is too close to its limit: move the head to the middle of its range")
        yaw = servo_to_pose(cfg, pan, tilt0).yaw_deg
        tilts, pitches = [], []
        for k, d in enumerate((0.0, -step, step)):
            for dd_ in ((d,) if d == 0.0 else (d, d / 2.0)):     # a strip left the picture: try half the step
                self.phase, self.progress = f"tilt {tilt0 + dd_:.0f} deg: finding the strips", 0.1 + 0.28 * k
                yield from self._move(pan, tilt0 + dd_)
                try:
                    near, far, (w, h) = yield from self._strips_at_pose(4)
                except CalibrationError:
                    if d == 0.0:
                        raise
                    continue
                sx, sy = self.perc.frame_size[0] / w, self.perc.frame_size[1] / h
                W, H = self.perc.frame_size
                ests = [pitch_from_strip(cfg, yaw, s["u"] * sx, s["v"] * sy, dist / 100.0, W, H)
                        for s, dist in ((near, d1), (far, d2))]
                yield
                tilts.append(tilt0 + dd_)
                pitches.append(float(np.mean(ests)))
                break
        self.phase = "back to the start"
        yield from self._move(pan, tilt0, extra=-SETTLE_S)
        if len(tilts) < 2:
            raise CalibrationError("the strips were seen at only one tilt: put them a bit closer (25 and 45 cm)")
        gain, p0 = np.polyfit(np.array(tilts) - float(cfg["cam_calib_tilt"]), pitches, 1)
        if not 0.3 <= abs(gain) <= 2.0:
            raise CalibrationError(f"measured {gain:+.2f} deg of pitch per servo degree: not plausible (strips moved?)")
        resid = float(np.max(np.abs(np.polyval([gain, p0], np.array(tilts) - float(cfg["cam_calib_tilt"]))
                                    - np.array(pitches))))
        cfg.set("cam_tilt_gain", float(gain))
        self._mark("tilt_gain")
        self.results["tilt_gain"] = {"gain": round(float(gain), 3), "pitch_at_calib": round(float(p0), 2),
                                     "pitch_stored": round(float(cfg["cam_pitch_deg"]), 2),
                                     "residual_deg": round(resid, 2), "points": len(tilts)}
        core._event("saved", f"Tilt gain {gain:+.2f} deg of camera pitch per servo degree.")
        self.progress = 1.0

    # ---- e: pan gain from the tape's heading at three pans
    def _run_pan_gain(self, msg):
        core, cfg = self.core, self.cfg
        lo, hi = self._limits("pan")
        pan0 = float(cfg["cam_calib_pan"]) if self.done() & BIT["straight"] else core.pan_t
        tilt = core.tilt_t
        step = min(float(_num(msg, "step_deg", PAN_STEP_DEG)), pan0 - lo, hi - pan0)
        if step < 5.0:
            raise CalibrationError("the pan is too close to its limit: centre the head first")
        pans, yaws = [], []
        for k, d in enumerate((0.0, -step, step)):
            self.phase, self.progress = f"pan {pan0 + d:.0f} deg: measuring the tape", 0.1 + 0.28 * k
            yield from self._move(pan0 + d, tilt)
            m = yield from self._tape_at_pose(4)
            pans.append(pan0 + d)
            yaws.append(m["yaw_true"])
        self.phase = "back to the start"
        yield from self._move(pan0, tilt, extra=-SETTLE_S)
        gain, y0 = np.polyfit(np.array(pans) - pan0, yaws, 1)
        if not 0.3 <= abs(gain) <= 2.0:
            raise CalibrationError(f"measured {gain:+.2f} deg of yaw per servo degree: not plausible (tape lost?)")
        resid = float(np.max(np.abs(np.polyval([gain, y0], np.array(pans) - pan0) - np.array(yaws))))
        cfg.set("cam_pan_gain", float(gain))
        straight = float(np.clip(pan0 - y0 / gain, lo, hi))
        cfg.set("cam_calib_pan", straight)          # the same fit also says where straight ahead is
        self._mark("pan_gain")
        self._mark("straight")
        core.pan_t = straight
        self.results["pan_gain"] = {"gain": round(float(gain), 3), "straight_pan": round(straight, 1),
                                    "residual_deg": round(resid, 2)}
        core._event("saved", f"Pan gain {gain:+.2f} deg of camera yaw per servo degree "
                             f"({'right' if gain > 0 else 'left'} for a larger angle); straight ahead = pan {straight:.1f}.")
        self.progress = 1.0

    # ---- f: servo lag
    def _run_lag(self, msg):
        core, cfg = self.core, self.cfg
        lo, hi = self._limits("pan")
        pan0, tilt = core.pan_t, core.tilt_t
        amp = LAG_STEP_DEG if pan0 + LAG_STEP_DEG <= hi else -LAG_STEP_DEG
        if not lo <= pan0 + amp <= hi:
            raise CalibrationError("the pan is too close to its limits")
        lags = []
        for k, target in enumerate((pan0 + amp, pan0, pan0 + amp, pan0)):
            self.phase, self.progress = f"step {k + 1} of 4", 0.1 + 0.22 * k
            start = core.pan_t
            yield from self._move(start, tilt, extra=0.2)
            with self._lock:
                self._shift_ref = None
            got_iter = self._collect("shift", 10 ** 6, timeout=0.35)    # baseline frames
            base = yield from got_iter
            t_cmd = self.now
            core.pan_t = target
            core._clamp_cam()
            rest = yield from self._collect("shift", 10 ** 6, timeout=1.0)
            samples = sorted(base + rest, key=lambda s: s["ts"])
            t50 = core.servo_hist.crossing("pan", (start + target) / 2.0, after=t_cmd - 0.05)
            lag = self._step_lag(samples, t_cmd, t50)
            if lag is not None:
                lags.append(lag)
        if len(lags) < 2:
            raise CalibrationError("the picture did not move clearly: point the camera at something with texture "
                                   "(the tape, a strip, an object) and try again")
        lag = float(np.clip(np.median(lags), 0.0, 0.5))
        cfg.set("cam_servo_lag_s", lag)
        self._mark("lag")
        self.results["lag"] = {"lag_s": round(lag, 3), "runs": [round(x, 3) for x in lags]}
        core._event("saved", f"Head servo lag {lag * 1000:.0f} ms.")
        self.progress = 1.0

    @staticmethod
    def _step_lag(samples, t_cmd, t50_cmd):
        """Time the picture reached half of its shift, minus the time the command did."""
        if t50_cmd is None or len(samples) < 6:
            return None
        ts = np.array([s["ts"] for s in samples])
        dx = np.array([s["dx"] for s in samples])
        before, after = dx[ts < t_cmd], dx[ts > t_cmd + 0.7]
        if len(before) < 1 or len(after) < 2:
            return None
        a, b = float(np.median(before)), float(np.median(after))
        if abs(b - a) < 4.0:
            return None
        half = (a + b) / 2.0
        sgn = 1.0 if b > a else -1.0
        for i in range(1, len(ts)):
            if ts[i] < t_cmd:
                continue
            if sgn * (dx[i] - half) >= 0 and sgn * (dx[i - 1] - half) < 0:
                f = (half - dx[i - 1]) / (dx[i] - dx[i - 1])
                return float(ts[i - 1] + f * (ts[i] - ts[i - 1]) - t50_cmd)
        return None

    # ---- g: check that the tape stays put while the head moves
    def _run_verify(self, msg):
        core, cfg = self.core, self.cfg
        plo, phi = self._limits("pan")
        tlo, thi = self._limits("tilt")
        pan0, tilt0 = core.pan_t, core.tilt_t
        poses = [(pan0, tilt0)]
        for dp, dt in ((-15, 0), (15, 0), (0, -8), (0, 8)):
            p, t = float(np.clip(pan0 + dp, plo, phi)), float(np.clip(tilt0 + dt, tlo, thi))
            if (p, t) not in poses:
                poses.append((p, t))
        rows = []
        for k, (p, t) in enumerate(poses):
            self.phase, self.progress = f"pose {k + 1} of {len(poses)}", 0.1 + 0.85 * k / len(poses)
            yield from self._move(p, t)
            try:
                m = yield from self._tape_at_pose(3)
            except CalibrationError:
                continue                              # the tape is out of view from this pose
            rows.append({"pan": round(p, 1), "tilt": round(t, 1), "yaw": round(m["yaw_model"], 1),
                         "pitch": round(m["pitch_model"], 1), "x30_cm": round(m["x30"] * 100, 1),
                         "heading": round(m["heading"], 1),
                         "width_cm": None if m["width"] is None else round(m["width"] * 100, 1)})
        self.phase = "back to the start"
        yield from self._move(pan0, tilt0, extra=-SETTLE_S)
        if len(rows) < 3:
            raise CalibrationError("the tape was lost at most poses: put the car on a straight tape")
        xs, hs = [r["x30_cm"] for r in rows], [r["heading"] for r in rows]
        ws = [r["width_cm"] for r in rows if r["width_cm"] is not None]
        spread_x, spread_h = max(xs) - min(xs), max(hs) - min(hs)
        good = spread_x <= 1.5 and spread_h <= 3.0
        self._mark("verify", good)
        self.results["verify"] = {"poses": rows, "spread_cm": round(spread_x, 1), "spread_deg": round(spread_h, 1),
                                  "width_cm": round(_median(ws), 1) if ws else None,
                                  "tape_cm": float(cfg["tape_width_cm"]), "ok": good}
        core._event("saved" if good else "blocked",
                    f"Check: the tape moved {spread_x:.1f} cm / {spread_h:.1f} deg while the head moved "
                    + ("- good." if good else "- redo the gains (or the strips step)."), "info" if good else "warn")
        self.progress = 1.0

    # ------------------------------------------------------------------ vision thread
    def probe(self, frame, res):
        """Called by Perception after each frame (vision thread). Does work only when asked."""
        with self._lock:
            req = self._req
        self._frame_n += 1
        if req is None and not self.open:
            return
        kind = req[0] if req is not None and res.ts >= req[1] else None
        sample = None
        if kind == "strips":
            sample = {"ts": res.ts, "strips": find_strips(frame), "size": (frame.shape[1], frame.shape[0])}
        elif kind == "tape":
            sample = self._tape_sample(frame, res)
        elif kind == "shift":
            g = _small_grey(frame)
            with self._lock:
                ref = self._shift_ref
                if ref is None:
                    self._shift_ref = ref = g
            dx, dy, resp = image_shift(ref, g)
            sample = {"ts": res.ts, "dx": dx, "dy": dy, "resp": resp}
        if sample is not None:
            with self._lock:
                if self._req is req:
                    self._samples.append(sample)
        if self.open:
            self._update_live(frame, res, sample if kind in ("tape", "strips") else None)

    def _tape_sample(self, frame, res):
        r = res
        if not res.debug.get("tape"):
            # the measurement uses the tape detector whatever the line detector chosen for driving
            r = self.perc._process_tape(frame, res.ts, res.frame_id, res.debug.get("cam"))
        pts = r.path_m if r.found and r.path_m else (r.points_m if r.found else [])
        line = tape_line(pts)
        width = None
        if r.found and r.debug.get("tape"):
            try:
                width = self.perc._tape_width_m(r.debug["m"], r.debug["det"])
            except Exception:
                width = None
        return {"ts": res.ts, "line": line, "width": width, "yaw_model": res.cam_yaw_deg,
                "pitch_model": res.cam_pitch_deg}

    def _update_live(self, frame, res, sample):
        live = dict(self.live)
        live["yaw"], live["pitch"] = round(res.cam_yaw_deg, 1), round(res.cam_pitch_deg, 1)
        if sample is not None and "strips" in sample:
            strips = sample["strips"]
        elif self._frame_n % 3 == 0:
            strips = find_strips(frame)
        else:
            strips = None
        if strips is not None:
            cam = self.perc.view_camera(res, frame.shape[1], frame.shape[0])
            for s in strips:
                _, Z = cam.pixel_to_ground(np.array([s["u"]]), np.array([s["v"]]))
                s["z_cm"] = round(float(Z[0]) * 100, 1) if np.isfinite(Z[0]) else None
            live["strips"] = strips
        if sample is not None and "line" in sample:
            line, width = sample["line"], sample["width"]
        else:
            pts = res.path_m if res.found and res.path_m else (res.points_m if res.found else [])
            line, width = tape_line(pts), None
            if res.found and res.debug.get("tape") and self._frame_n % 2 == 0:
                try:
                    width = self.perc._tape_width_m(res.debug["m"], res.debug["det"])
                except Exception:
                    width = None
            elif "tape" in live and live["tape"]:
                width = (live["tape"].get("width_cm") or 0) / 100.0 or None
        if line is not None:
            now = res.ts
            self._live_hist = [h for h in self._live_hist if now - h[0] < 10.0] + [(now, line["x30"], line["heading"])]
            xs = [h[1] for h in self._live_hist]
            hs = [h[2] for h in self._live_hist]
            live["tape"] = {"x30_cm": round(line["x30"] * 100, 1), "heading": round(line["heading"], 1),
                            "width_cm": None if width is None else round(width * 100, 1),
                            "spread_cm": round((max(xs) - min(xs)) * 100, 1), "spread_deg": round(max(hs) - min(hs), 1),
                            "yaw_true": round(res.cam_yaw_deg - line["heading"], 1)}
        else:
            live["tape"] = None
        self.live = live

    def draw(self, img, res):
        """Calibration overlay on the camera views: the strips found (with the distance the car measures)."""
        if not self.open:
            return
        h, w = img.shape[:2]
        fw = res.size[0] if res is not None and res.size else w
        s = w / float(fw or w)
        for st in self.live.get("strips") or []:
            u0, u1 = 0.1 * w, 0.9 * w
            v0 = (st["v"] + st["slope"] * (u0 / s - st["u"])) * s
            v1 = (st["v"] + st["slope"] * (u1 / s - st["u"])) * s
            cv2.line(img, (int(u0), int(v0)), (int(u1), int(v1)), (60, 230, 90), 1, cv2.LINE_AA)
            if st.get("z_cm") is not None:
                cv2.putText(img, f"strip {st['z_cm']:.1f} cm", (int(u0), int(v0) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (60, 230, 90), 1, cv2.LINE_AA)
        if self.step:
            cv2.putText(img, f"CALIBRATING: {self.step} - {self.phase}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 180, 255), 2, cv2.LINE_AA)


def _num(msg, key, default=0.0):
    try:
        return float(msg.get(key, default))
    except (TypeError, ValueError):
        return default


__all__ = ["Calibration", "find_strips", "tape_line", "pitch_from_strip", "STEPS", "BIT"]

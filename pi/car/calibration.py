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

SMART CALIBRATION ([G], round 4): one automatic flow replaces the seven steps (they stay available as "manual
steps"). The car stands on a straight tape, pointing along it; the user types the tape's width (and, if he wants,
the lens height measured with a ruler, or lays the printed chessboard of tools/calib_target.py on the floor):
  smart     finds the tape, moves the head to ~15 poses, measures the tape's two edges in each (car/tapecal.py),
            and fits the WHOLE head chain by least squares (servo gains with their signs, straight-ahead pan,
            pitch, roll, lens height, field of view); then automatic checks (pass / fail with what to fix), a
            quality score, the servo lag, and the Auto view (car/viewpoint.py) as the new line view.
  remount   "Recalibrate (camera remounted)": the camera is held by a pin, so taking it off and putting it back
            changes only how it sits on the bracket. Five to seven head poses on a straight tape re-solve those
            angles (pitch, roll, yaw on the bracket) and the lens height; the servo model is kept. Under 15 s.
Why it works: the edges of a straight tape meet on the horizon (-> pitch), the tape's width in pixels grows with
the distance below the horizon at a rate W cos(pitch) / H (-> lens height from the known width W), and the head's
own motion (known servo angles) ties the views together (-> gains, roll, field of view).

ROBUST AND SELF-EXPLAINING ([C], round 5: "the smart calibration does not work as intended"):
  * a live PRE-CHECK while the dialog is open (car/calib_guide.py): tape seen / straight / centred, its width in
    pixels, sharpness, glare, light, with a green / amber / red verdict and one precise instruction;
  * an ADAPTIVE head sweep (Param calib_sweep): the head steps outwards in each direction, steps scaled to the field
    of view, and a direction stops as soon as the tape leaves the picture (one half step is tried first);
  * every pose is measured twice: the round-4 band and the ROBUST band (creases, reflections beside the tape);
  * the solver tries, in order, the whole head -> fewer unknowns (field of view from the sensor) -> one view ->
    "manual" numbers, each with strict then relaxed limits, leaving out views that disagree (car/calib_solve.py);
  * inconsistent inputs are explained (ruler measured to the top of the camera, wrong tape width);
  * nothing is saved unless the checks pass; from the console (msg "review") the result WAITS: the live picture
    shows the distance rings before (red) and after (green) and the tape's edges as the new calibration sees them,
    and the user presses Accept or Reject (closing the dialog = Reject);
  * every run leaves a log folder (car/calib_log.py) that tools/calib_replay.py re-solves offline.
"""
import math
import threading
import time

import cv2
import numpy as np

from .calib_watch import CalibWatch, geometry_trusted
from .camera_pose import (HEAD_PRESETS, CameraPose, apply_head_preset, camera_at, camera_for_pose, lens_offset,
                          servo_to_pose)
from .geometry import calibrate_pitch
from .perception import solve_pitch_fov
from . import calib_guide, calib_log, calib_solve, tapecal, viewpoint

STEPS = ("height", "pitch_fov", "straight", "tilt_gain", "pan_gain", "lag", "verify")
BIT = {s: 1 << i for i, s in enumerate(STEPS)}
AUTO_STEPS = ("pitch_fov", "straight", "tilt_gain", "pan_gain", "lag", "verify", "smart", "remount")
# [G] smart calibration: head poses as (pan, tilt) offsets in servo degrees around the pose that sees the tape
SMART_POSES = ((0, 0), (0, 7), (0, -7), (0, 14), (0, -14), (0, 21), (0, -21), (10, 0), (-10, 0), (20, 0), (-20, 0),
               (12, 10), (-12, 10), (12, -10), (-12, -10))
REMOUNT_POSES = ((0, 0), (12, 0), (-12, 0), (0, 8), (0, -8), (8, 6), (-8, -6))
BAND_MIN_ROWS = 30         # rows (of 240) of straight tape for a view to count
MIN_QUALITY = 50           # a fit scoring less is not saved
SETTLE_S = 0.45          # after the head stopped moving (plus the servo lag) before frames are measured
TILT_STEP_DEG = 12.0
PAN_STEP_DEG = 20.0
LAG_STEP_DEG = 12.0
LAG_STEPS = 6             # lag: head steps, each commanded at a different point between two frames (see _run_lag)
LAG_MIN_RESP = 0.33      # [C2] lag: frames with a phase-correlation peak under this share of the typical one are noise
STRIP_PROC_W = 320       # strip finder works on a small grey image (cheap on the Pi)
# [C] adaptive sweep: outward steps (servo degrees, for a 54 deg camera; scaled with the field of view)
SWEEP_STEPS = {("tilt", 1): (7, 14, 21), ("tilt", -1): (7, 14, 21), ("pan", 1): (10, 20), ("pan", -1): (10, 20)}
SWEEP_REF_FOV = 54.0
PRECHECK_EVERY = 3       # pre-check on one frame out of this many while the dialog is open
RING_CM = (20, 30, 50, 75)          # before / after rings drawn while a result waits for Accept / Reject
FINAL_WIDTH_TOL = 0.15   # the tape measured from the line view with the new geometry: within 15 % of its width
FINAL_TRACK_PX = 15.0    # [C2] final check: the tape is the band within this (rms px) of where the new calibration puts it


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


SHIFT_TPL = (0.4, 0.5)   # [C2] image_shift: the middle of the reference (share of width, height) searched for


def image_shift(ref, img):
    """Horizontal / vertical shift (pixels of the small image) of `img` relative to `ref` (+ = the picture moved
    right / down), and how well they match (0..1).

    [C2] Normalised cross-correlation of the middle of `ref` searched in `img` (was: phase correlation). Phase
    correlation gives every spatial frequency the same weight, so on a floor with little texture the sensor's
    noise pattern decides: when it repeats (fixed-pattern noise; the simulator's noise frames every 0.3 s) the
    frame "did not move" (shift 0), and the servo lag was measured 0.29-0.48 s instead of 0.13 s on the simulated
    glossy floor. The scene's large features (tape, texture, reflections) dominate a plain correlation. Shifts up
    to 30 % of the width / 25 % of the height (the lag step is sized for that)."""
    h, w = ref.shape[:2]
    tw, th = max(8, int(SHIFT_TPL[0] * w)), max(8, int(SHIFT_TPL[1] * h))
    x0, y0 = (w - tw) // 2, (h - th) // 2
    tpl = ref[y0:y0 + th, x0:x0 + tw]
    if float(tpl.std()) < 1e-3:
        return 0.0, 0.0, 0.0
    r = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (px, py) = cv2.minMaxLoc(r)

    def sub(a, b, c):                       # parabola through three neighbours: sub-pixel peak
        den = a - 2.0 * b + c
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    sx = sub(r[py, px - 1], r[py, px], r[py, px + 1]) if 0 < px < r.shape[1] - 1 else 0.0
    sy = sub(r[py - 1, px], r[py, px], r[py + 1, px]) if 0 < py < r.shape[0] - 1 else 0.0
    return float(px + sx - x0), float(py + sy - y0), float(mx)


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
        # [G] smart calibration, self-check while driving, Auto view
        self.watch = CalibWatch(self.cfg)
        self.view = None                 # explanation of the last Auto view (dict)
        self._want_board = False
        self._last_band = None           # (ts, Band) for the overlay
        self._watch_event = None         # text from the vision thread, raised as an event by tick()
        # [C] round 5: pre-check, review before saving, calibration logs
        self.precheck = None             # last live pre-check (vision thread, dialog open)
        self._pre_frame = None
        self.pending = None              # a passed result waiting for Accept / Reject (review from the console)
        self.log = calib_log.CalibLog(calib_log.default_root(getattr(self.cfg, "path", None)))
        self._run_log = None             # CalibRun of the running smart / remount calibration
        self._start_home = None          # head pose before the calibration (Reject goes back there)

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
        pend = self.pending
        return {"open": self.open, "step": self.step, "phase": self.phase, "progress": round(self.progress, 2),
                "error": self.error, "done": self.done(), "results": dict(self.results),
                "live": live if self.open else {},
                "watch": self.watch.snapshot(), "quality": int(self.cfg["cam_calib_quality"]), "view": self.view,
                # [C] round 5
                "precheck": self.precheck if self.open and not self.step else None,
                "pending": None if pend is None else {"kind": pend["kind"], "quality": pend["report"]["quality"],
                                                      "level": pend["report"]["level"]},
                "log": self.log.last, "calib_time": int(self.cfg["cam_calib_time"])}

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
        if t == "set" and msg.get("key") == "head_hardware":       # [G] another head: its known dimensions
            name = msg.get("value")
            if name in HEAD_PRESETS and name != cfg["head_hardware"] and not self.running:
                pre = apply_head_preset(cfg, name)
                self.watch.reset()
                core._event("saved", f"Head hardware '{name}': lever arms and sensor mount ({pre['sonic_mount']}) "
                                     f"set. Now run the Smart calibration (Calibrate camera) on a straight tape.", "warn")
            return True
        if t == "cam_auto_view":                 # [G] console button "Auto view"
            self.auto_view(move=True, announce=True)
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
            if self.pending is not None:                 # [C] closing without a decision keeps the old calibration
                self.reject("the dialog was closed before Accept")
            self.open = False
            self.live = {}
            self.precheck = None
        elif t == "calib_accept":                        # [C] review: save the result that waits
            self.accept()
        elif t == "calib_reject":
            self.reject("rejected")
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
        if self.pending is not None:                     # [C] a new run replaces the result that waited
            self.reject("replaced by a new calibration run")
        self.error, self.phase, self.progress = "", "starting", 0.0
        self.step = step
        self._home = (core.pan_t, core.tilt_t)
        core.drive = {"throttle": 0.0, "steer": 0.0, "nitro": False, "diff": False, "ts": 0.0}
        core.cam_vel = (0.0, 0.0, 0.0)
        script = {"pitch_fov": self._run_pitch_fov, "straight": self._run_straight, "tilt_gain": self._run_tilt_gain,
                  "pan_gain": self._run_pan_gain, "lag": self._run_lag, "verify": self._run_verify,
                  "smart": self._run_smart, "remount": self._run_remount}[step]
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
        if self._watch_event:                       # [G] self-check (vision thread) -> console event
            text, self._watch_event = self._watch_event, None
            self.core._event("calib", text, "warn")
        if not self.running:
            note = self.watch.refine(now) if self.core.mode == "auto" else None
            if note:
                self.core._event("calib", note.capitalize() + ".")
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
    def _run_lag(self, msg, store=True):
        """Measures the servo lag; stores it (store=True, the manual step) and returns it (seconds)."""
        core, cfg = self.core, self.cfg
        lo, hi = self._limits("pan")
        pan0, tilt = core.pan_t, core.tilt_t
        # [C2] the picture must move by about a fifth of its width (image_shift searches up to 30 %)
        step = min(LAG_STEP_DEG, 0.22 * float(cfg["cam_hfov_deg"]))
        amp = step if pan0 + step <= hi else -step
        if not lo <= pan0 + amp <= hi:
            raise CalibrationError("the pan is too close to its limits")
        lags = []
        for k in range(LAG_STEPS):
            target = pan0 + amp if k % 2 == 0 else pan0
            self.phase, self.progress = f"step {k + 1} of {LAG_STEPS}", 0.1 + 0.85 * k / LAG_STEPS
            start = core.pan_t
            yield from self._move(start, tilt, extra=0.2)
            with self._lock:
                self._shift_ref = None
            got_iter = self._collect("shift", 10 ** 6, timeout=0.35)    # baseline frames
            base = yield from got_iter
            # The picture is sampled once per frame (50-100 ms), so one step alone is timed to +-half a frame, and
            # which half depends on when the command falls between two frames (in the simulator the result
            # followed the lag guessed before: 0.17 s measured for 0.146 s). Each step is therefore commanded at
            # a different point of the frame period, spread evenly, and the errors average out.
            ts_b = [s["ts"] for s in base]
            period = float(np.median(np.diff(ts_b))) if len(ts_b) >= 3 else 0.0
            if 0.02 < period < 0.3:
                t_go = ts_b[-1] + (k + 0.5) / LAG_STEPS * period
                while t_go < self.now:
                    t_go += period
                while self.now < t_go:
                    yield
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
        med = float(np.median(lags))
        near = [x for x in lags if abs(x - med) <= 0.06] or [med]   # a step disturbed by noise is left out
        lag = float(np.clip(np.mean(near), 0.0, 0.5))
        if not store:
            return lag
        cfg.set("cam_servo_lag_s", lag)
        self._mark("lag")
        self.results["lag"] = {"lag_s": round(lag, 3), "runs": [round(x, 3) for x in lags]}
        core._event("saved", f"Head servo lag {lag * 1000:.0f} ms.")
        self.progress = 1.0
        return lag

    @staticmethod
    def _step_lag(samples, t_cmd, t50_cmd):
        """Time the picture reached half of its shift, minus the time the command did.

        [C2] Frames whose phase correlation has almost no peak (response under a third of the typical one) are not
        used: on a floor with little texture the camera's fixed noise pattern (and in the simulator its repeating
        noise frames) correlates at ZERO shift, and one such frame right after the step made a false crossing
        (simulated glossy floor: 0.29-0.48 s measured for a 0.13 s lag). The picture must also STAY past half (the
        next usable frame too)."""
        if t50_cmd is None or len(samples) < 6:
            return None
        ts = np.array([s["ts"] for s in samples])
        dx = np.array([s["dx"] for s in samples])
        resp = np.array([s.get("resp", 1.0) for s in samples])
        late = resp[ts > t_cmd]
        if len(late):
            good = resp >= max(0.02, LAG_MIN_RESP * float(np.median(late)))
            ts, dx = ts[good], dx[good]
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
            stays = i + 1 >= len(ts) or sgn * (dx[i + 1] - half) >= 0
            if sgn * (dx[i] - half) >= 0 and sgn * (dx[i - 1] - half) < 0 and stays:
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

    # ================================================================== [G] smart calibration (round 4)
    def _self_check(self, frame, res):
        """Vision thread, every frame while no calibration runs: the tape-width watch (car/calib_watch.py)."""
        text = self.watch.observe(frame, res)
        self.perc.geometry_suspect = self.watch.suspect      # the width test is not trusted while it looks wrong
        if text:
            self._watch_event = text

    def auto_view(self, move=False, announce=False, speed_mps=None):
        """Compute the Auto view for the cruise speed, save it as the line view, optionally go there.
        With a camera that was never calibrated on this car (or that the self-check flags) the view is only
        computed and explained, not saved: it would be a guess that overwrites the user's hand-made line view."""
        core = self.core
        if not geometry_trusted(self.cfg, self.watch.suspect):
            self.view = exp = viewpoint.best_view(self.cfg, viewpoint.cruise_speed_mps(self.cfg)
                                                  if speed_mps is None else speed_mps)[2]
            exp["text"] = ("Auto view NOT applied: the camera is not calibrated on this car (or the self-check says the "
                           "calibration looks wrong). Run 'Calibrate camera' first. With the current settings it would "
                           "be: " + exp["text"][len("Auto view: "):])
            exp["applied"] = False
            if announce:
                core._event("saved", exp["text"], "warn")
            return exp
        self.view = exp = viewpoint.apply_auto_view(self.cfg, speed_mps)
        exp["applied"] = True
        if move and core.mode != "auto":
            core.pan_t, core.tilt_t = float(self.cfg["line_pan"]), float(self.cfg["line_tilt"])
            core._clamp_cam()
        if announce:
            core._event("saved", exp["text"], "info" if not exp["limits"] else "warn")
        return exp

    def _wait_job(self, fn):
        """Run fn() in a worker thread (a least-squares fit takes 0.1-2 s: never in the 50 Hz loop); yields until
        it is done and returns its result."""
        box = {}

        def work():
            try:
                box["out"] = fn()
            except Exception as e:           # reported by the script
                box["err"] = e

        th = threading.Thread(target=work, daemon=True, name="calib-solve")
        th.start()
        while th.is_alive():
            yield
        if "err" in box:
            raise CalibrationError(f"the fit failed ({box['err']!r})")
        return box["out"]

    # ---- measuring one head pose -------------------------------------------------------------------------------
    def _view_here(self, n=3, timeout=1.5):
        """Median bands (round-4 and robust) and board seen from the current, settled pose, and one of its frames:
        {"band", "band_r", "board", "size", "frame"}."""
        got = yield from self._collect("band", n, timeout=timeout)

        def med(key):
            bs = [g[key] for g in got if g.get(key) is not None and g[key].n >= BAND_MIN_ROWS and g[key].frac >= 0.5]
            return tapecal.median_band(bs) if bs and len(bs) >= max(1, len(got) // 2) else None
        return {"band": med("band"), "band_r": med("band_r"), "cands": _median_cands(got),
                "board": next((g["board"] for g in got if g.get("board") is not None), None),
                "size": got[-1]["size"] if got else self.perc.frame_size, "frame": got[-1].get("frame") if got else None}

    def _band_here(self, n=3, timeout=1.5):
        """(band, board, size) seen from the current pose: the robust band when there is one."""
        v = yield from self._view_here(n, timeout)
        return v["band_r"] or v["band"], v["board"], v["size"]

    def _find_tape(self):
        """Move the head until a straight tape is well in view; returns (pan, tilt). Tries the current pose, the
        line view, tilts across the servo range, then the line view panned a little to each side."""
        core, cfg = self.core, self.cfg
        tlo, thi = self._limits("tilt")
        cands = [(core.pan_t, core.tilt_t), (float(cfg["line_pan"]), float(cfg["line_tilt"]))]
        cands += [(float(cfg["cam_center_pan"]), t) for t in np.arange(tlo + 5.0, thi - 4.9, 10.0)]
        cands += [(float(cfg["line_pan"]) + d, float(cfg["line_tilt"])) for d in (-15.0, 15.0)]
        best = None
        for k, (p, t) in enumerate(cands):
            self.phase = "looking for the tape" + ("" if k == 0 else f" (try {k + 1} of {len(cands)})")
            yield from self._move(p, t)
            v = yield from self._view_here(2, timeout=1.0)
            band = v["band_r"] or v["band"]
            if band is None:
                continue
            span = (band.v1 - band.v0) / float(v["size"][1])
            if span >= 0.35:
                return core.pan_t, core.tilt_t
            if best is None or span > best[0]:
                best = (span, core.pan_t, core.tilt_t)
        if best is None:
            raise CalibrationError("I cannot see a straight tape. Put the car on a straight piece of tape (60 cm or "
                                   "more), pointing along it, tape under the camera; check the light (no big "
                                   "reflection on the tape) and the pre-check in the dialog, and try again")
        return best[1], best[2]

    def _take(self, p, t, views, rows, label=""):
        """Go to (p, t), measure, keep the view if the tape (or the board) was seen. Returns True if the tape was."""
        core = self.core
        self.phase = f"view {len(rows) + 1}: pan {p:.0f}, tilt {t:.0f}" + (f" ({label})" if label else "")
        yield from self._move(p, t)
        v = yield from self._view_here(3)
        seen = v["band"] is not None or v["band_r"] is not None
        cands = v.get("cands") or []
        if seen or v["board"] is not None:
            views.append(tapecal.View(core.pan, core.tilt, v["band"], v["board"], v["size"], v["band_r"], cands))
        rows.append({"pan": round(core.pan, 1), "tilt": round(core.tilt, 1), "tape": seen,
                     "robust_only": v["band"] is None and v["band_r"] is not None, "board": v["board"] is not None,
                     "bands": len(cands)})
        if self._run_log is not None:
            self._run_log.view({"pan": round(core.pan, 2), "tilt": round(core.tilt, 2), "size": list(v["size"]),
                                "band": None if v["band"] is None else v["band"].as_dict(),
                                "band_r": None if v["band_r"] is None else v["band_r"].as_dict(),
                                "cands": [b.as_dict() for b in cands],
                                "board": None if v["board"] is None else np.round(v["board"], 2).tolist(),
                                "label": label}, v["frame"])
        return seen

    def _take_views(self, p0, t0, offsets, lo_prog=0.1, hi_prog=0.75):
        """The round-4 fixed poses (Param calib_sweep = fixed, and Recalibrate)."""
        plo, phi = self._limits("pan")
        tlo, thi = self._limits("tilt")
        poses = []
        for dp, dt in offsets:
            pose = (float(np.clip(p0 + dp, plo, phi)), float(np.clip(t0 + dt, tlo, thi)))
            if pose not in poses:
                poses.append(pose)
        views, rows = [], []
        for k, (p, t) in enumerate(poses):
            self.progress = lo_prog + (hi_prog - lo_prog) * k / len(poses)
            yield from self._take(p, t, views, rows)
        self.phase = "back to the start"
        yield from self._move(p0, t0, extra=-SETTLE_S)
        return views, rows

    def _sweep(self, p0, t0, fov_deg, lo_prog=0.1, hi_prog=0.75):
        """[C] Adaptive head sweep: from the pose that sees the tape, step outwards along each axis (steps scaled to
        the field of view: a narrow camera needs small steps to keep the tape in view) and stop a direction as soon
        as the tape leaves the picture (one half step is tried first). Then diagonal poses within what each axis
        reached. With a 54 deg camera and the tape in view everywhere these are the 15 poses of round 4."""
        plo, phi = self._limits("pan")
        tlo, thi = self._limits("tilt")
        scale = float(np.clip(fov_deg / SWEEP_REF_FOV, 0.35, 1.0))
        views, rows = [], []
        n_planned = 15
        clip = lambda p, t: (float(np.clip(p, plo, phi)), float(np.clip(t, tlo, thi)))  # noqa: E731
        self.progress = lo_prog
        yield from self._take(p0, t0, views, rows, "start")
        reach = {}
        for (axis, sgn), steps in SWEEP_STEPS.items():
            last_ok, prev_pose = 0.0, (p0, t0)
            for s in steps:
                d = sgn * s * scale
                pose = clip(p0 + d, t0) if axis == "pan" else clip(p0, t0 + d)
                if abs(pose[0] - prev_pose[0]) + abs(pose[1] - prev_pose[1]) < 1.0:
                    break                                     # servo limit reached
                self.progress = lo_prog + (hi_prog - lo_prog) * min(1.0, len(rows) / n_planned)
                if (yield from self._take(*pose, views, rows, f"{axis} {'+' if sgn > 0 else '-'}{s * scale:.0f}")):
                    last_ok, prev_pose = d, pose
                    continue
                half = 0.5 * (last_ok + d)
                if abs(half - last_ok) >= 2.0:
                    pose = clip(p0 + half, t0) if axis == "pan" else clip(p0, t0 + half)
                    if (yield from self._take(*pose, views, rows, f"{axis} half step (the tape left the picture)")):
                        last_ok = half
                break                                         # the tape left the picture: this direction is done
            reach[(axis, sgn)] = last_ok
        for sp in (1, -1):
            for st in (1, -1):
                dp, dt = 0.6 * reach[("pan", sp)], 0.5 * reach[("tilt", st)]
                if abs(dp) >= 3.0 and abs(dt) >= 3.0:
                    self.progress = lo_prog + (hi_prog - lo_prog) * min(1.0, len(rows) / n_planned)
                    yield from self._take(*clip(p0 + dp, t0 + dt), views, rows, "diagonal")
        self.phase = "back to the start"
        yield from self._move(p0, t0, extra=-SETTLE_S)
        return views, rows

    # ---- inputs, logs ----------------------------------------------------------------------------------------
    def _smart_inputs(self, msg):
        cfg = self.cfg
        tape = _num(msg, "tape_cm", float(cfg["tape_width_cm"]))
        if not 1.0 <= tape <= 15.0:
            raise CalibrationError("tape width: enter 1-15 cm (measure it with a ruler)")
        ruler = _num(msg, "height_cm", 0.0)
        if ruler and not 3.0 <= ruler <= 40.0:
            raise CalibrationError("lens height: enter 3-40 cm, or leave it empty")
        self._want_board = bool(msg.get("board"))
        return tape, (ruler or None), _num(msg, "square_mm", tapecal.BOARD_SQUARE_MM)

    def _camera_info(self):
        return dict(getattr(self.core.camera, "info", None) or {})

    def _begin_log(self, kind, inputs, fov):
        """[C] The run's log folder (Param calib_log), with the pre-check of the moment Start was pressed."""
        self._run_log = None
        if not self.cfg["calib_log"]:
            return None
        cam = self.core.camera
        run = self.log.begin(kind, {"inputs": inputs, "camera_backend": getattr(cam, "backend", None),
                                    "camera_info": self._camera_info(), "fov_prior": list(fov),
                                    "head": {"pan": round(self.core.pan, 2), "tilt": round(self.core.tilt, 2)},
                                    "config": self.cfg.as_dict()})
        if self.precheck is not None:
            run.json("precheck.json", self.precheck)
            run.frame("precheck.jpg", self._pre_frame)
        self._run_log = run
        return run

    def _end_log(self, report, decision, error=""):
        run, self._run_log = self._run_log, None
        if run is not None:
            run.finish(dict(report or {}, decision=decision, error=error))

    def _set_phase(self, text):          # (called from the solver's worker thread: a plain attribute write)
        self.phase = text

    # ---- the two automatic flows -----------------------------------------------------------------------------
    def _run_smart(self, msg):
        """The whole calibration in one go (see the module docstring)."""
        yield from self._run_tape_flow("smart", msg)

    def _run_remount(self, msg):
        """Recalibrate after the camera was taken off and put back: only how it sits on the bracket."""
        cfg = self.cfg
        if not cfg["cam_calibrated"] or int(cfg["cam_calib_quality"]) <= 0:
            raise CalibrationError("run the full smart calibration once first (the servo model is not known yet)")
        yield from self._run_tape_flow("remount", msg)

    def _run_tape_flow(self, kind, msg):
        core, cfg = self.core, self.cfg
        tape, ruler, square = self._smart_inputs(msg)
        review = bool(msg.get("review"))
        self.results.pop(kind, None)
        self._start_home = (core.pan_t, core.tilt_t)
        ruler_pose = (round(core.pan, 2), round(core.tilt, 2))  # the user measured with the head where it is now
        fov = calib_solve.fov_prior(cfg, self._camera_info())
        inputs = {"kind": kind, "tape_cm": tape, "ruler_cm": ruler, "ruler_pose": list(ruler_pose),
                  "square_mm": square, "board": self._want_board, "review": review, "lag": bool(msg.get("lag", True))}
        self._begin_log(kind, inputs, fov)
        decision, report = "failed", None
        try:
            p0, t0 = yield from self._find_tape()
            if kind == "smart":
                t0 = float(round(t0))                           # cam_calib_tilt is a whole number of degrees
                if cfg["calib_sweep"] == "fixed":
                    views, rows = yield from self._take_views(p0, t0, SMART_POSES)
                else:
                    views, rows = yield from self._sweep(p0, t0, fov[0])
            else:
                views, rows = yield from self._take_views(p0, t0, REMOUNT_POSES, 0.1, 0.8)
            self._want_board = False
            base = tapecal.chain_params(cfg)
            if kind == "smart":
                base.update(cam_calib_pan=p0, cam_calib_tilt=t0, cam_mount_yaw_deg=0.0)
                if float(cfg["calib_expect_height_cm"]) > 0:
                    base["cam_height_cm"] = float(cfg["calib_expect_height_cm"])
            inputs.update(p0=round(p0, 2), t0=round(t0, 2))
            self.phase, self.progress = "solving the head geometry", 0.78
            allow = bool(cfg["calib_relaxed_retry"])
            if self._run_log is not None:
                self._run_log.json("solve.json", {"inputs": inputs, "base": base, "fov": list(fov),
                                                  "allow_relaxed": allow, "rows": rows})
            passes = []
            for prefer_robust in (False, True):
                report = yield from self._wait_job(
                    lambda: calib_solve.solve_all(views, inputs, base, fov, allow, progress=self._set_phase,
                                                  prefer_robust=prefer_robust))
                report.update(views=rows, inputs=inputs, log=None if self._run_log is None else self._run_log.name,
                              board=any(v.board is not None for v in views), prefer_robust=prefer_robust)
                passes.append(report)
                self.results[kind] = report
                if not report["ok"]:
                    break
                new = dict(report["params"])
                if kind == "smart":
                    new.update(cam_calib_tilt=t0, cam_mount_yaw_deg=0.0)
                yield from self._finish_view(report, tape, new, views)
                # the final proof: the tape seen from the line view must measure its width with the new geometry.
                # A fit that is consistent but wrong (every view measured a reflection beside the tape) fails here.
                fw = report.get("final_width_cm")
                dev = None if fw is None else abs(fw / tape - 1.0)
                good = dev is None or dev <= FINAL_WIDTH_TOL
                fix = ("the new calibration does not measure the tape right from the line view: a reflection or another "
                       "band was probably measured during the sweep. Check the live picture and the light, and run again.")
                if fov[1] >= 10.0 and not ruler:
                    fix = ("the camera did not report its field of view and the tape alone could not measure it: choose "
                           "your camera in Tuning > Geometry > 'Calibration: camera to expect' (or a Calibration preset), "
                           "or type the lens height measured with a ruler (then the field of view is measured too), and "
                           "run again.")
                where = (report.get("final_pose") or {}).get("which", "line view")
                report["checks"].append(calib_solve._check(
                    "final", good, f"final check from the {where}: " + ("tape not in view" if fw is None else
                                                                       f"the {tape:g} cm tape measures {fw:.2f} cm"),
                    fix))
                if good:
                    break
                report["ok"] = False
                report["explain"].append(f"Final check failed (the tape measures {fw:.2f} cm from the line view)"
                                         + ("." if prefer_robust else ": solving again with the robust tape "
                                                                     "measurement of every view."))
            if self._run_log is not None:
                self._run_log.json("solve.json", {"inputs": inputs, "base": base, "fov": list(fov),
                                                  "allow_relaxed": allow, "rows": rows, "passes": passes})
            if len(passes) > 1:
                report["explain"] = passes[0]["explain"] + report["explain"]
            if not report["ok"]:
                bad = next((c for c in reversed(report.get("checks", [])) if c["level"] == "bad" and c["fix"]), None)
                why = bad["fix"] if bad else " ".join(report["explain"][-1:]) or "poor fit, run again"
                raise CalibrationError("not saved (quality %d): %s" % (report.get("quality", 0), why))
            if kind == "smart" and inputs["lag"]:               # servo lag: nice to have, never fails the calibration
                self.progress = 0.85
                try:
                    lag = yield from self._run_lag({}, store=False)
                    new["cam_servo_lag_s"] = lag
                    report["lag_ms"] = round(lag * 1000)
                except CalibrationError as e:
                    report["lag_note"] = f"servo lag not measured ({e}): the current value is kept"
                yield from self._move(*self._home)               # back to the line view chosen above
            decision = "waiting" if review else "automatic"
            self._stage(kind, report, new, tape, review)
        except CalibrationError as e:
            if report is not None:
                report.setdefault("error", str(e))
            self._end_log(report, "failed", str(e))
            raise
        except GeneratorExit:                                   # cancelled (button, dialog closed, autopilot)
            self._end_log(report, "cancelled", "cancelled")
            raise
        except Exception as e:                                  # a bug: logged, then reported by tick()
            self._end_log(report, "failed", f"internal error {e!r}")
            raise
        if decision == "automatic":
            self._end_log(report, "automatic")

    def _finish_view(self, report, tape, new=None, views=None):
        """After a fit that passed: the line view the NEW geometry would choose (Auto view), the head goes there,
        and the tape is measured once more with the new and with the old geometry (the proof shown to the user)."""
        core, cfg = self.core, self.cfg
        self.phase, self.progress = "final check from the line view", 0.95
        merged = dict(cfg.as_dict(), **(new or {}))
        target = (float(cfg["line_pan"]), float(cfg["line_tilt"]))
        if cfg["auto_view"]:
            pan, tilt, exp = viewpoint.best_view(merged, viewpoint.cruise_speed_mps(cfg))
            report["view"] = dict(exp, applied=False)
            target = (pan, tilt)
        # [C2] the tape is looked for WHERE THE NEW CALIBRATION PUTS IT (on a glossy floor the best-looking band of the
        # line view may be a window's reflection lying against the tape); when the line view does not show it there,
        # from the sweep's start pose, then from the sweep pose that saw the longest clean tape. Not found anywhere:
        # the best-looking band of the line view, as before (then the check fails: the model is wrong).
        # (only after a fit over many views: a one-view fit reproduces its own view exactly, so measuring the tape
        # again from that pose would prove nothing - its check stays the line view)
        poses = [target]
        inp = report.get("inputs") or {}
        multi = report.get("level") in ("chain", "fov_fixed", "remount")
        if multi and inp.get("p0") is not None and inp.get("t0") is not None:
            poses.append((float(inp["p0"]), float(inp["t0"])))
        kept = [v for i, v in enumerate(views or []) if i not in set(report.get("dropped_views") or ())
                and (v.band_r or v.band) is not None]
        if kept and multi:
            v = max(kept, key=lambda v: (v.band_r or v.band).n)
            poses.append((v.pan, v.tilt))
        x0 = float((report.get("scene") or {}).get("x0") or 0.0)
        found, first = None, None
        for k, pose in enumerate(poses):
            if k and min(abs(pose[0] - p[0]) + abs(pose[1] - p[1]) for p in poses[:k]) < 1.0:
                continue
            yield from self._move(*pose)
            v = yield from self._view_here(3)
            if first is None:
                first = (v["band_r"] or v["band"], v["size"], core.pan, core.tilt)
            vw = tapecal.View(core.pan, core.tilt, v["band"], None, v["size"], v["band_r"], v.get("cands") or [])
            best = None
            for b in calib_solve.view_cands(vw):
                e = calib_solve._band_rms(merged, vw, b, x0, tape / 100.0)
                if best is None or e < best[0]:
                    best = (e, b)
            if best is not None and best[0] <= FINAL_TRACK_PX:
                found = (best[1], v["size"], core.pan, core.tilt, k)
                break
        band, size, pan, tilt = found[:4] if found else first
        report["final_pose"] = None if found is None else {"pan": round(pan, 1), "tilt": round(tilt, 1),
                                                            "which": ("line view", "start pose", "sweep pose")[found[4]]}
        if band is not None:
            w_new = tapecal.band_width_m(camera_at(merged, pan, tilt, *size), band)
            w_old = tapecal.band_width_m(camera_at(cfg, pan, tilt, *size), band)
            report["final_width_cm"] = None if w_new is None else round(w_new * 100.0, 2)
            report["final_width_before_cm"] = None if w_old is None else round(w_old * 100.0, 2)
        if (core.pan_t, core.tilt_t) != target:
            yield from self._move(*target)
        self._home = (core.pan_t, core.tilt_t)              # stay in the line view
        self.progress = 1.0

    # ---- review: accept / reject -------------------------------------------------------------------------------
    def _stage(self, kind, report, new, tape, review):
        pend = {"kind": kind, "report": report, "new": new, "tape": tape, "t": self.now,
                "old": tapecal.chain_params(self.cfg)}
        if review:
            self.pending = pend
            report["decision"] = "waiting"
            fw, fb = report.get("final_width_cm"), report.get("final_width_before_cm")
            self.core._event("calib", f"Calibration ready (quality {report['quality']}/100): "
                             + (f"the {tape:g} cm tape now measures {fw:.2f} cm (before: "
                                f"{'--' if fb is None else f'{fb:.1f}'} cm). " if fw is not None else "")
                             + "Compare the rings in the picture (green = new, red = before), then Accept or Reject.")
        else:
            self._accept(pend, decision="automatic")

    def accept(self):
        """Save the result that waits for the user's decision."""
        pend, self.pending = self.pending, None
        if pend is None:
            self.core._event("blocked", "No calibration result waits to be saved.", "warn")
            return
        self._accept(pend, decision="accepted")
        self._end_log(pend["report"], "accepted")

    def reject(self, why="rejected"):
        """Forget the result that waits: the old calibration stays, the head goes back to where it was."""
        pend, self.pending = self.pending, None
        if pend is None:
            return
        pend["report"]["decision"] = "rejected"
        if self._start_home is not None and self.core.mode != "auto":
            self.core.pan_t, self.core.tilt_t = self._start_home
            self.core._clamp_cam()
        self._end_log(pend["report"], "rejected", why)
        self.core._event("calib", f"Calibration NOT saved ({why}): the previous calibration is kept.", "warn")

    def _accept(self, pend, decision):
        core, cfg = self.core, self.cfg
        kind, report, new = pend["kind"], pend["report"], pend["new"]
        level, free = report["level"], set(report.get("free") or ())
        quality = int(report["quality"])
        cfg.set("tape_width_cm", pend["tape"])
        if kind == "smart":
            for k in tapecal.FULL_FREE + ("cam_calib_tilt", "cam_mount_yaw_deg"):
                cfg.set(k, new[k])
            bits = BIT["height"] | BIT["pitch_fov"] | BIT["straight"]
            if level == "chain" or "cam_tilt_gain" in free:
                bits |= BIT["tilt_gain"]
            if level == "chain" or "cam_pan_gain" in free:
                bits |= BIT["pan_gain"]
            if level == "chain":
                bits |= BIT["verify"]
            if "cam_servo_lag_s" in new:
                cfg.set("cam_servo_lag_s", new["cam_servo_lag_s"])
                bits |= BIT["lag"]
            cfg.set("cam_calib_done", (self.done() & BIT["lag"]) | bits)
            cfg.set("cam_calibrated", True)
        else:
            for k in tapecal.REMOUNT_FREE:
                cfg.set(k, new[k])
        cfg.set("cam_calib_quality", quality)
        cfg.set("cam_calib_time", int(time.time()))
        self.watch.reset()
        report["decision"] = decision
        P = new
        if kind == "smart":
            core._event("saved", f"Camera calibrated (quality {quality}/100, {calib_solve.LEVEL_TEXT[level]}): pitch "
                                 f"{P['cam_pitch_deg']:.1f} deg at tilt {P['cam_calib_tilt']:.0f}, lens "
                                 f"{P['cam_height_cm']:.1f} cm high, field of view {P['cam_hfov_deg']:.0f} deg, roll "
                                 f"{P['cam_roll_deg']:+.1f} deg, gains pan {P['cam_pan_gain']:+.2f} / tilt "
                                 f"{P['cam_tilt_gain']:+.2f}.")
        else:
            old = pend["old"]
            ch = {k: P[k] - old[k] for k in tapecal.REMOUNT_FREE}
            report["change"] = {k: round(v, 2) for k, v in ch.items()}
            core._event("saved", f"Camera mount recalibrated (quality {quality}/100): pitch {ch['cam_pitch_deg']:+.1f} "
                                 f"deg, roll {ch['cam_roll_deg']:+.1f} deg, yaw {ch['cam_mount_yaw_deg']:+.1f} deg, lens "
                                 f"height {ch['cam_height_cm']:+.1f} cm. The servo model was kept.")
        if cfg["auto_view"]:
            report["view"] = self.auto_view(move=True)
            self._home = (core.pan_t, core.tilt_t)

    # ------------------------------------------------------------------ vision thread
    def probe(self, frame, res):
        """Called by Perception after each frame (vision thread). Does work only when asked."""
        with self._lock:
            req = self._req
        self._frame_n += 1
        if req is None and not self.open:
            self._self_check(frame, res)            # [G] tape-width watch (cheap, a few times per second)
            return
        kind = req[0] if req is not None and res.ts >= req[1] else None
        sample = None
        if kind == "strips":
            sample = {"ts": res.ts, "strips": find_strips(frame), "size": (frame.shape[1], frame.shape[0])}
        elif kind == "band":                        # [G] the tape's two edges (+ the printed board when asked)
            band = tapecal.measure_band(frame)
            # [C] robust: creases, reflections beside the tape; [C2] and every straight band of the picture: the
            # solver tracks the tape through the sweep (a window or a reflection may look better than the tape)
            band_r, cands = tapecal.measure_band_and_bands(frame, robust=True)
            board = tapecal.find_board(frame) if self._want_board else None
            sample = {"ts": res.ts, "band": band, "band_r": band_r, "board": board, "cands": cands,
                      "size": (frame.shape[1], frame.shape[0]), "frame": frame}
            self._last_band = (res.ts, band_r or band)
        elif self.open and req is None and not self.step and self._frame_n % PRECHECK_EVERY == 0:
            self._precheck(frame, res)              # [C] the live pre-check of the dialog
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

    def _precheck(self, frame, res):
        """[C] "Can I calibrate from what I see now?" (car/calib_guide.py), for the dialog and the log."""
        band = tapecal.measure_band(frame, robust=True)
        cam = res.debug.get("cam") if res.debug else None
        self.precheck = calib_guide.precheck(frame, self.cfg, cam, band, geometry_trusted(self.cfg, self.watch.suspect))
        self._pre_frame = frame
        self._last_band = (res.ts, band)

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
        lb = self._last_band
        if lb is not None and lb[1] is not None and res is not None and abs(res.ts - lb[0]) < 1.0:
            b = lb[1]
            for (a, k), col in ((b.left, (255, 120, 40)), (b.right, (40, 120, 255))):
                cv2.line(img, (int((a + k * b.v0) * s), int(b.v0 * s)), (int((a + k * b.v1) * s), int(b.v1 * s)),
                         col, 2, cv2.LINE_AA)
        if self.step:
            cv2.putText(img, f"CALIBRATING: {self.step} - {self.phase}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 180, 255), 2, cv2.LINE_AA)
        pend = self.pending
        if pend is not None and res is not None:
            self._draw_compare(img, res, pend)

    def _draw_compare(self, img, res, pend):
        """[C] Before / after while a result waits for Accept / Reject: distance rings with the old geometry (red,
        thin) and the new one (green), and the tape's edges where the NEW geometry puts them (green dashes): they
        must sit on the tape's real edges."""
        h, w = img.shape[:2]
        a = self.core.servo_hist.at(res.ts, float(self.cfg["cam_servo_lag_s"]))
        pan, tilt = a if a is not None else (self.core.pan, self.core.tilt)
        old = self.cfg.as_dict()
        new = dict(old, **pend["new"])
        xs = np.linspace(-0.5, 0.5, 41)
        for params, col, thick, tag in ((old, (60, 60, 230), 1, "before"), (new, (60, 220, 60), 2, "after")):
            cam = camera_at(params, pan, tilt, w, h)
            for z in RING_CM:
                zs = np.full_like(xs, z / 100.0)
                front = cam.ground_depth(xs, zs) > 0.03
                if front.sum() < 2:
                    continue
                uv = np.clip(cam.ground_to_pixel(xs[front], zs[front]), -5000, 5000)
                cv2.polylines(img, [uv.astype(np.int32).reshape(-1, 1, 2)], False, col, thick, cv2.LINE_AA)
                inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                if inside.any() and tag == "after":
                    u1, v1 = uv[inside][-1]
                    cv2.putText(img, f"{z} cm", (int(min(u1, w - 60)), int(max(v1 - 4, 12))), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, col, 1, cv2.LINE_AA)
        scene = pend["report"].get("scene") or {}
        x0, half = float(scene.get("x0") or 0.0), 0.5 * float(pend["tape"]) / 100.0
        cam = camera_at(new, pan, tilt, w, h)
        zs = np.linspace(0.02, 1.2, 60)
        for side in (-1.0, 1.0):
            X = np.full_like(zs, x0 + side * half)
            front = cam.ground_depth(X, zs) > 0.03
            uv = np.clip(cam.ground_to_pixel(X[front], zs[front]), -5000, 5000).astype(np.int32)
            for k in range(0, len(uv) - 1, 2):
                cv2.line(img, tuple(uv[k]), tuple(uv[k + 1]), (60, 255, 60), 1, cv2.LINE_AA)
        cv2.putText(img, "green = new calibration, red = before: Accept or Reject", (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 255, 60), 1, cv2.LINE_AA)


def _median_cands(samples):
    """[C2] The straight bands seen in several frames of one head pose: bands of different frames that describe the
    same stripe are grouped, and each group seen in at least half of the frames gives its median band (best score
    first). Long enough bands only (BAND_MIN_ROWS, half of the blob straight), as for the main band."""
    groups = []
    for g in samples:
        for b in g.get("cands") or []:
            if b.n < BAND_MIN_ROWS or b.frac < 0.5:
                continue
            for grp in groups:
                if grp[0].same_as(b):
                    grp.append(b)
                    break
            else:
                groups.append([b])
    need = max(1, len(samples) // 2)
    out = []
    for grp in groups:
        if len(grp) >= need:
            m = tapecal.median_band(grp)
            m.score = float(np.median([b.score for b in grp]))
            out.append(m)
    out.sort(key=lambda b: -b.score)
    return out


def _num(msg, key, default=0.0):
    try:
        return float(msg.get(key, default))
    except (TypeError, ValueError):
        return default


__all__ = ["Calibration", "find_strips", "tape_line", "pitch_from_strip", "STEPS", "BIT", "SMART_POSES",
           "REMOUNT_POSES"]

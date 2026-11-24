"""Self-check of the camera calibration while driving ([G], round 4, November 2026).

The tape has a known width. Whenever a STRAIGHT piece of it is clearly in view, its width measured with the
calibrated geometry must come out right. If it stays wrong (the camera was knocked, or taken off and put back on its
pin; the calibration was never run), the car says "calibration looks wrong" and tells the perception to stop
rejecting the tape for its width - instead of silently losing the line, as happened in the first real tests
("a 11-19 cm wide band is not the 5 cm tape").

Sources of the measurement:
  * our own measure_band() on the frame (car/tapecal.py), on one frame out of EVERY, only while the head is still:
    sub-pixel edges of a long straight band;
  * without a picture (tools, tests): [P]'s `TrackResult.evidence` (car/tape_detector.py): `width_m` counts only
    on a STRAIGHT tape, which [P] marks by giving `vanish_px` (the two borders are straight lines that meet:
    residual under 1.5 px over 25+ rows); a band "above the floor edge" never counts. [P]'s width is not used on
    pictures: it reads ~12 % narrow (mask edges).
  * [P]'s vanishing point `vanish_px`, a second, independent check: it lies ON the horizon for any straight line on
    the floor, so its distance to the model's horizon is the pitch error (whatever the lens height). It is only
    REPORTED (snapshot "horizon_deg"): on the real footage of 18 Nov [P] gave a vanishing point on 1 frame in 245
    (wide, wrinkled tape), and that one was 37 deg off.
Only confident samples count: a long straight band with sub-pixel straight edges, not too slanted.

geometry_trusted(cfg, suspect) is the one place that says whether the metric width check may veto a band
(Perception.geometry_trusted() calls it): calibrated by the wizard or the smart calibration with a good score, and
not flagged by this self-check.

Optional slow refinement (Param `calib_auto_refine`, off by default): with a steady drift, the camera pitch and the
lens height are nudged towards what the tape says (what one view of a straight tape gives: tapecal.solve_single),
by at most REFINE_STEP per update and REFINE_TOTAL in total since the last calibration.
"""
import math
import threading

import numpy as np
from collections import deque

from .camera_pose import camera_at
from .tapecal import band_width_m, chain_params, measure_band, solve_single

EVERY = 6                  # own measurement on one frame out of this many
WINDOW_S = 60.0            # samples older than this are forgotten
MIN_SAMPLES = 6
OK_RATIO = 1.15            # measured / real width within x or / this: fine
BAD_RATIO = 1.30           # beyond this (median over the window): "calibration looks wrong"
MIN_ROWS = 40              # rows (of 240) of straight band for a confident sample
MAX_RMS_PX = 1.6           # edge straightness (full-frame pixels)
REFINE_EVERY_S = 4.0
REFINE_STEP = (0.5, 0.2)   # deg of pitch, cm of height per update
REFINE_TOTAL = (6.0, 2.0)  # at most this far from the calibrated values


TRUST_QUALITY = 50         # a smart calibration scoring less does not make the width check strict


def geometry_trusted(cfg, suspect=False):
    """May the metric tape-width check veto a band? Only with a geometry measured on this car: the calibration
    wizard ran (`cam_calib_done`), the smart calibration (if it ran: `cam_calib_quality` > 0) scored at least
    TRUST_QUALITY, and the driving self-check does not say the calibration looks wrong (`suspect`)."""
    try:
        if not cfg["cam_calibrated"] or int(cfg["cam_calib_done"]) <= 0:
            return False
        q = int(cfg["cam_calib_quality"])
    except (KeyError, TypeError, ValueError):
        return False
    return not (0 < q < TRUST_QUALITY) and not suspect


def _straight_evidence(ev):
    """[P]'s evidence describes a straight piece of tape on the floor (see the module docstring)."""
    if not isinstance(ev, dict) or ev.get("straight") is False or ev.get("above_floor_edge"):
        return False
    if "vanish_px" in ev:                    # round-4 tape detector: straight borders <=> a vanishing point
        return ev["vanish_px"] is not None
    return True                              # (an older / other detector: its width is taken as is)


def horizon_error_deg(res):
    """Angle (deg) between the tape's vanishing point ([P]'s evidence.vanish_px) and the horizon of the frame's
    camera model: + = the real horizon is LOWER in the picture than the model's (the camera looks less down than
    calibrated). None when unknown."""
    ev = getattr(res, "evidence", None)
    cam = (getattr(res, "debug", None) or {}).get("cam")
    if not isinstance(ev, dict) or cam is None or not _straight_evidence(ev) or ev.get("vanish_px") is None:
        return None
    try:
        u, v = (float(x) for x in ev["vanish_px"])
        a, b, c = cam.horizon_line()
    except (TypeError, ValueError, AttributeError):
        return None
    d = a * u + b * v + c
    return math.degrees(math.atan2(d, cam.fy)) if math.isfinite(d) else None


def band_on_tape(band, res, min_points=3):
    """[E] Is the straight band measure_band() found the tape the detector chose in this frame? measure_band takes
    the biggest straight bright blob of the WHOLE picture: on a glossy floor that can be the reflection of a window
    (simulator, round 5: a perfectly calibrated car read the 3 cm tape as 5.0 cm and said "calibration looks wrong",
    which also switches off the width check against reflections). The band's centre line must run along the
    detected tape (res.points_px, full-frame pixels) within one band width - or along the band the width check
    rejected (alternative "wrong width": exactly the case this self-check is for, a knocked camera)."""
    pts = list(getattr(res, "points_px", None) or []) if getattr(res, "found", False) else []
    if not pts:
        cam = (getattr(res, "debug", None) or {}).get("cam")
        for alt in getattr(res, "alternatives", None) or []:
            if cam is not None and alt.get("why") == "wrong width" and alt.get("path_m"):
                try:
                    P = np.array(alt["path_m"], float)
                    uv = cam.for_size(*band.size).ground_to_pixel(P[:, 0], P[:, 1])
                    pts = [(float(u), float(v)) for u, v in uv if np.isfinite(u) and np.isfinite(v)]
                except (TypeError, ValueError, IndexError):
                    pts = []
                break
    if not pts:
        return False
    d = []
    for u, v in pts:
        if band.v0 <= v <= band.v1:
            d.append(abs(band.centre(v) - u) / max(band.width_px(v), 6.0))
    return len(d) >= min_points and sorted(d)[len(d) // 2] <= 1.0


def evidence_width_m(res):
    """Measured width of a straight tape from [P]'s evidence, or None (field names are tolerant)."""
    ev = getattr(res, "evidence", None)
    if not _straight_evidence(ev):
        return None
    for key, scale in (("width_m", 1.0), ("tape_width_m", 1.0), ("width_cm", 0.01)):
        v = ev.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            return float(v) * scale
    return None


class CalibWatch:
    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.samples = deque(maxlen=60)      # (t, ratio, width_m, source)
            self.horizon = deque(maxlen=60)      # (t, deg) vanishing point of a straight tape vs the model's horizon
            self.horizon_deg = None
            self.singles = deque(maxlen=20)      # (t, pitch_ref_deg, height_ref_cm) from single-view fits
            self.state = "unknown"               # "unknown" | "ok" | "drift" | "suspect"
            self.width_cm = None
            self.ratio = None
            self.alerted = False
            self._n = 0
            self._last_pose = None
            self._last_refine = 0.0
            self._refined = [0.0, 0.0]
            self._cfg_version = None

    @property
    def suspect(self):
        return self.state == "suspect"

    # ------------------------------------------------------------------ vision thread
    def observe(self, frame, res):
        """Called after each frame. Cheap: most frames return at once. Returns an event text once when the
        calibration starts to look wrong, else None."""
        cfg = self.cfg
        if not cfg["calib_watch"] or not cfg["cam_calibrated"] or cfg["vision_mode"] == "simple":
            if self.state != "unknown":
                self.reset()
            return None
        self._n += 1
        pose = (round(float(getattr(res, "cam_yaw_deg", 0.0)), 1), round(float(getattr(res, "cam_pitch_deg", 0.0)), 1))
        still = pose == self._last_pose
        self._last_pose = pose
        tape = float(cfg["tape_width_cm"]) / 100.0
        t = float(res.ts)
        herr = horizon_error_deg(res)
        if herr is not None:
            with self._lock:
                self.horizon.append((t, herr))
                while self.horizon and t - self.horizon[0][0] > WINDOW_S:
                    self.horizon.popleft()
        width, band, source = None, None, "band"
        if frame is None:
            # no picture (tools, tests): [P]'s measured width of a straight tape. On pictures our own sub-pixel
            # measurement is used instead: [P]'s mask width reads about 12 % narrow (4.4 cm for the 5 cm tape on a
            # perfect simulated picture, 4.35 cm on the real straight tape), and the two must not be mixed.
            width, source = evidence_width_m(res), "evidence"
        elif still and self._n % EVERY == 0 and float(getattr(res, "blur", 0.0) or 0.0) <= 0.3:
            # ([E] not on a blurred frame: at guide speed, 0.35 m/s, motion blur widened the tape in the bends and
            # the simulated car said "calibration looks wrong" with an exact calibration)
            band = measure_band(frame)
            if band is None or band.n < MIN_ROWS or band.rms > MAX_RMS_PX or band.frac < 0.6 \
                    or abs(band.left[1]) > 1.2 or abs(band.right[1]) > 1.2 or not band_on_tape(band, res):
                band = None
            cam = res.debug.get("cam") if getattr(res, "debug", None) else None
            if band is not None and cam is not None:
                # the near two thirds of the band (best resolution). A tape seen ABOVE the model's horizon is the
                # clearest sign of a wrong geometry: counted as "far too wide".
                width = band_width_m(cam.for_size(*band.size), band, near=0.65)
                ev_w = (getattr(res, "evidence", None) or {}).get("width_m")
                if width is not None and isinstance(ev_w, (int, float)) and ev_w > 0 and width > 1.6 * ev_w:
                    # [E] the band is much wider than the tape the detector measured in this very frame (same
                    # geometry, so a wrong calibration scales both alike): the tape merged with a reflection
                    width, band = None, None
                elif width is None or width > 8.0 * tape:
                    width = 8.0 * tape
        if width is None or width < 0.2 * tape:
            return self._judge(t) if herr is not None else None
        width = min(width, 8.0 * tape)
        with self._lock:
            self.samples.append((t, width / tape, width, source))
            while self.samples and t - self.samples[0][0] > WINDOW_S:
                self.samples.popleft()
        if band is not None and cfg["calib_auto_refine"]:
            self._single(band, res, t)
        return self._judge(t)

    def _judge(self, t):
        with self._lock:
            ratios = sorted(s[1] for s in self.samples)
            hs = sorted(h[1] for h in self.horizon)
        # (the horizon check is reported, not acted upon: on the real wrinkled tape [P] rarely gives a vanishing
        # point, and a single wrong one is tens of degrees off - see the module docstring)
        self.horizon_deg = hs[len(hs) // 2] if len(hs) >= MIN_SAMPLES else None
        if len(ratios) < MIN_SAMPLES:
            self.state = "unknown" if self.state != "suspect" else self.state
            return None
        r = ratios[len(ratios) // 2]
        self.ratio, self.width_cm = r, r * float(self.cfg["tape_width_cm"])
        dev = max(r, 1.0 / r)
        was = self.state
        if dev >= BAD_RATIO:
            self.state = "suspect"
        elif dev <= OK_RATIO:
            self.state = "ok"
        elif was != "suspect" or dev < 0.5 * (OK_RATIO + BAD_RATIO):
            self.state = "drift"
        if self.state == "ok":
            self.alerted = False
        if self.state == "suspect" and not self.alerted:
            self.alerted = True
            return (f"Calibration looks wrong: the {float(self.cfg['tape_width_cm']):g} cm tape measures "
                    f"{self.width_cm:.1f} cm. If the camera was taken off or knocked, put the car on a straight "
                    f"tape and press 'Recalibrate (camera remounted)'. Until then the tape is not rejected for its width.")
        return None

    # ------------------------------------------------------------------ slow refinement (optional)
    def _single(self, band, res, t):
        """What this one view says about the pitch and height at the reference pose (kept for refine())."""
        cfg = self.cfg
        P = chain_params(cfg)
        # the head angles of this frame, as logical servo angles of the model
        hy = float(getattr(res, "cam_yaw_deg", 0.0))
        hp = float(getattr(res, "cam_pitch_deg", P["cam_pitch_deg"]))
        pan = P["cam_calib_pan"] + hy / (P["cam_pan_gain"] or -1.0)
        tilt = P["cam_calib_tilt"] + (hp - P["cam_pitch_deg"]) / (P["cam_tilt_gain"] or 1.0)
        sol = solve_single(band, P, float(cfg["tape_width_cm"]), pan, tilt)
        if sol is not None and sol.ok and sol.rms_px < 0.5:
            with self._lock:
                self.singles.append((t, sol.params["cam_pitch_deg"], sol.params["cam_height_cm"]))

    def refine(self, now):
        """Control thread, once in a while: nudge pitch / height towards the tape's verdict. Returns a text or None."""
        cfg = self.cfg
        if not cfg["calib_auto_refine"] or now - self._last_refine < REFINE_EVERY_S:
            return None
        with self._lock:
            recent = [s for s in self.singles if now - s[0] < WINDOW_S]
        if len(recent) < 5:
            return None
        ps = sorted(s[1] for s in recent)
        hs = sorted(s[2] for s in recent)
        if ps[-2] - ps[1] > 3.0 or hs[-2] - hs[1] > 1.5:          # the views disagree: not a clean drift
            return None
        self._last_refine = now
        p_t, h_t = ps[len(ps) // 2], hs[len(hs) // 2]
        dp = max(-REFINE_STEP[0], min(REFINE_STEP[0], p_t - float(cfg["cam_pitch_deg"])))
        dh = max(-REFINE_STEP[1], min(REFINE_STEP[1], h_t - float(cfg["cam_height_cm"])))
        if abs(self._refined[0] + dp) > REFINE_TOTAL[0] or abs(self._refined[1] + dh) > REFINE_TOTAL[1]:
            return None                                             # too far: this needs a real recalibration
        if abs(p_t - float(cfg["cam_pitch_deg"])) < 0.4 and abs(h_t - float(cfg["cam_height_cm"])) < 0.15:
            return None                                             # within the noise of single views: leave it
        self._refined[0] += dp
        self._refined[1] += dh
        cfg.set("cam_pitch_deg", float(cfg["cam_pitch_deg"]) + dp)
        cfg.set("cam_height_cm", float(cfg["cam_height_cm"]) + dh)
        with self._lock:
            self.samples.clear()                                    # measured with the old geometry
            self.horizon.clear()
            self.singles.clear()
        return f"calibration refined from the tape: pitch {dp:+.2f} deg, height {dh:+.2f} cm"

    def snapshot(self):
        return {"state": self.state, "width_cm": None if self.width_cm is None else round(self.width_cm, 1),
                "ratio": None if self.ratio is None else round(self.ratio, 2), "n": len(self.samples),
                "horizon_deg": None if self.horizon_deg is None else round(self.horizon_deg, 1),
                "refined": [round(self._refined[0], 2), round(self._refined[1], 2)]}


def model_camera(cfg, pan, tilt, size=(640, 480)):
    """Camera model of the saved calibration at servo angles (helper for tools and tests)."""
    return camera_at(cfg, pan, tilt, *size)

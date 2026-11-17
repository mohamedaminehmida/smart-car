"""Active camera ("gaze"): the autopilot moves the camera head to see the line better.

Written for the "autopilot v3" round (November 2026, engineer C2), from the team's request: "control the camera to
look right and left, and take into account where the line is expected as we move (from far away a bend can be seen
coming; the camera's field of view is small, so do not forget the old information). And when we start detecting
anything (scattered, random lines), understand that it is light, and follow the line looking at it from closer."

What it does, in auto mode, when the Param `auto_gaze` is on:

  * LOOK INTO BENDS. The pilot knows where the line should be ahead (`pilot.expected_line()`: what it remembers of
    the line, what it sees now, and the continuation it predicts), in the car frame. The head turns so that the
    middle of the picture aims at that line `gaze_look_cm` ahead (further when faster), times `gaze_gain` (less
    than 1, so the near part of the line stays in view), never more than `gaze_max_deg`. A dead band of a few
    degrees, a smoothing filter and a rate limit keep the head still on straights and free of jitter.
    No feedback loop: the line positions are measured in the CAR frame whatever the head does (pose-aware
    perception, engineer B), so moving the head does not move the expected line.
  * CLOSE-UP IN GLARE. Many scattered bright blobs (`TrackResult.clutter`), burnt-out floor (`glare_frac`) or an
    unsure detection mean reflections: the far part of the picture is the worst (ceiling lights reflect far away on
    the floor). The camera tilts down by `gaze_closeup_deg` to look at the line from closer (the line is bigger, fewer
    far reflections), and the car slows down to `gaze_glare_speed` x cruise (it sees less far ahead). It comes back
    up slowly, only after the view has been clean for a while (hysteresis: no pumping).
  * SCAN WHEN LOST. When the pilot searches for the line, the head looks left and right, towards the side where the
    line was last expected first, holding each position long enough for a sharp frame.
  * It never moves the head while the obstacle check raises it (core._look); a manual camera command (pad, arrow
    keys, presets) pauses it for PAUSE_S seconds; when the autopilot stops the head goes back to the line view.

Safety: if perception is not pose-aware (`Perception.POSE_AWARE`), moving the head would make the line measurements
wrong, so the head is never moved (only the slow-down in glare works). The same in "simple" vision mode.

The head angles are servo angles around the saved line view (`line_pan`, `line_tilt`), converted with the
calibrated gains (`cam_pan_gain`: servo deg -> camera yaw deg, `cam_tilt_gain`: servo deg -> pitch deg).
"""
import math

from .controller import _extend, clamp

PAUSE_S = 4.0            # a manual camera command pauses the gaze this long
DEADBAND_DEG = 4.0       # aim offsets smaller than this are ignored (straight line, car a bit off it)
SMOOTH_S = 0.4           # time constant of the head yaw filter
RATE_DEG_S = 90.0        # head yaw rate limit (the servos themselves slew at 240 deg/s)
CLOSE_IN_S = 0.6         # time to tilt fully down into the close-up view
CLOSE_OUT_S = 3.0        # time to come back up to the line view (progressively)
CLEAN_HOLD_S = 1.5       # the view must be clean this long before the camera comes back up
QUALITY_S = 0.3          # time constant of the clutter / glare / confidence filters
LOW_CONF, OK_CONF = 0.45, 0.6   # detection confidence that triggers / ends the close-up
OFF_RATIO = 0.65         # clutter and glare must fall below this x their "on" threshold to end the close-up
SCAN = (0.5, 1.0, 0.0, -0.5, -1.0, 0.0)   # search pattern, x gaze_max_deg, first towards the expected side
SCAN_HOLD_S = 0.4        # hold each search position this long (a frame taken while the head moves is blurred)
SCAN_DELAY_S = 0.25      # the pilot must search this long before the head scans (not for the first frames)
SPEED_REASON = "glare: looking closer"


def pose_aware():
    """True once perception measures each frame with the camera angles it had (engineer B's work)."""
    from .perception import Perception
    return bool(getattr(Perception, "POSE_AWARE", False))


def expected_line(pilot, res=None):
    """Where the line should be ahead, [(X, Z)] metres in the current CAMERA frame (X right, Z ahead).

    The pilot's own prediction when it has one (`expected_line()`, engineer C1). Otherwise (PathFollower before C1's
    models): its line memory moved by odometry (`trail`, kept relative to the turning point, hence the `shift`),
    extended straight on when the line left the picture; or else the last detection's traced tape."""
    f = getattr(pilot, "expected_line", None)
    if callable(f):
        try:
            pts = f()
        except Exception as e:          # a bug there must not stop the car's head
            print("expected_line error:", repr(e))
            pts = None
        if pts:
            return [(float(p[0]), float(p[1])) for p in pts]
    trail = getattr(pilot, "trail", None)
    if trail and hasattr(pilot, "_to_current_frame") and hasattr(pilot, "pose"):
        shift = float(getattr(pilot, "shift", 0.0))
        pts = [(x, z - shift) for x, z in pilot._to_current_frame(trail, *pilot.pose) if z - shift > 0.0]
        if len(pts) >= 2 and getattr(pilot, "leaves_view", False):
            pts += _extend(pts, 0.3)
        if pts:
            return pts
    if res is not None and getattr(res, "found", False) and getattr(res, "path_m", None):
        return [(float(x), float(z)) for x, z in res.path_m]
    return []


def pilot_confidence(pilot, res):
    """0..1: the pilot's own confidence (engineer C1) or, before that, the detection confidence."""
    f = getattr(pilot, "confidence", None)
    if callable(f):
        try:
            return float(f())
        except Exception:
            pass
    return float(res.conf) if res is not None and getattr(res, "found", False) else 0.0


class GazeController:
    def __init__(self):
        self.paused_until = 0.0
        self.reset()

    def reset(self):
        self.state = "off"
        self.enabled = False
        self.active = False        # the gaze has been moving the head (so it puts it back when the pilot stops)
        self.yaw = 0.0             # deg, + = right of the car axis, what the gaze asks for
        self.close = 0.0           # 0..1, how far into the close-up view
        self.closeup = False       # close-up wanted (with hysteresis)
        self.clean_since = None
        self.clutter_f = self.glare_f = 0.0
        self.conf_f = 1.0
        self.last_id = None
        self.last_ts = None
        self.aim = None            # (X, Z) the head aims at
        self.side = 1              # side where the line was last expected (+1 right, -1 left)
        self.scan_t0 = None
        self.target = None         # (pan, tilt) last asked
        self.speed_factor = 1.0

    # -- inputs -----------------------------------------------------------------------------------------------
    def manual(self, now):
        """The user moved the camera by hand: leave the head alone for a while."""
        self.paused_until = now + PAUSE_S

    def _watch_quality(self, res, pilot):
        """Filter clutter, glare and confidence over the new frames (one noisy frame must not move the head)."""
        if res is None or res.frame_id == self.last_id or res.frame_id < 0:
            return
        fdt = clamp(res.ts - self.last_ts, 0.01, 0.3) if self.last_ts is not None else 0.05
        self.last_id, self.last_ts = res.frame_id, res.ts
        a = 1.0 - math.exp(-fdt / QUALITY_S)
        self.clutter_f += a * (float(getattr(res, "clutter", 0.0)) - self.clutter_f)
        self.glare_f += a * (float(getattr(res, "glare_frac", 0.0)) - self.glare_f)
        if getattr(res, "found", False):            # a lost line is the scan's business, not the close-up's
            self.conf_f += a * (pilot_confidence(pilot, res) - self.conf_f)

    def _want_closeup(self, now, cfg):
        on_c, on_g = float(cfg["gaze_clutter_on"]), float(cfg["gaze_glare_on"])
        bad = self.clutter_f > on_c or self.glare_f > on_g or self.conf_f < LOW_CONF
        clean = self.clutter_f < OFF_RATIO * on_c and self.glare_f < OFF_RATIO * on_g and self.conf_f > OK_CONF
        if bad:
            self.closeup, self.clean_since = True, None
        elif self.closeup and clean:
            if self.clean_since is None:
                self.clean_since = now
            elif now - self.clean_since >= CLEAN_HOLD_S:
                self.closeup = False
        else:
            self.clean_since = None
        return self.closeup

    # -- one control tick -------------------------------------------------------------------------------------
    def update(self, now, dt, cfg, *, auto, pilot, res, state, looking):
        """Head targets (pan, tilt) in servo degrees for this tick, or None to leave the head alone.

        auto: the autopilot is driving; pilot: the following model; res: latest TrackResult; state: the pilot's
        state this tick ("follow", "memory", "search", ...); looking: the obstacle check holds the head."""
        self._watch_quality(res, pilot)
        line_view = (float(cfg["line_pan"]), float(cfg["line_tilt"]))
        self.enabled = bool(cfg["auto_gaze"])
        if not (auto and self.enabled and cfg["vision_mode"] != "simple"):
            was = self.active and now >= self.paused_until
            self.yaw, self.close, self.closeup, self.clean_since, self.scan_t0 = 0.0, 0.0, False, None, None
            self.active, self.state, self.speed_factor, self.aim = False, "off", 1.0, None
            return line_view if was else None          # the pilot stopped: back to the line view, once
        if looking:
            self.state = "checking"                     # obstacle check: the head belongs to core for now
            return None
        if now < self.paused_until:
            self.state = "paused"
            self.close = max(0.0, self.close - dt / CLOSE_OUT_S)
            self.speed_factor, self.active = 1.0, False
            return None

        # close-up level and the speed that goes with it
        want = self._want_closeup(now, cfg)
        self.close = clamp(self.close + (dt / CLOSE_IN_S if want else -dt / CLOSE_OUT_S), 0.0, 1.0)
        self.speed_factor = 1.0 - self.close * (1.0 - float(cfg["gaze_glare_speed"]))

        # where to look sideways
        max_yaw = float(cfg["gaze_max_deg"])
        if state == "search":
            if self.scan_t0 is None:
                self.scan_t0 = now
                if self.aim is None and getattr(pilot, "last_sign", 0):
                    self.side = 1 if pilot.last_sign > 0 else -1     # no expected line: where the pilot last turned
            t_scan = now - self.scan_t0 - SCAN_DELAY_S
            if t_scan >= 0.0:                    # (the servos slew fast enough: no smoothing between positions)
                self.yaw = clamp(SCAN[int(t_scan / SCAN_HOLD_S) % len(SCAN)] * self.side * max_yaw, -max_yaw, max_yaw)
            label = "scan"
        else:
            self.scan_t0 = None
            yaw_t = self._aim_yaw(cfg, pilot, res, max_yaw)
            a = 1.0 - math.exp(-dt / SMOOTH_S)
            step = RATE_DEG_S * dt
            self.yaw += clamp(a * (yaw_t - self.yaw), -step, step)
            label = "look-into-bend" if abs(self.yaw) >= 3.0 else "follow"
        if self.close > 0.3 and label != "scan":
            label = "close-up (glare)"

        if not pose_aware():
            # Perception would measure the line wrongly with the head turned: keep it still, only slow down.
            self.state = "slow (glare)" if label == "close-up (glare)" else "head fixed"
            self.active = False
            return None
        self.state = label
        pan_gain = float(cfg["cam_pan_gain"]) if abs(float(cfg["cam_pan_gain"])) > 0.05 else -1.0
        tilt_gain = float(cfg["cam_tilt_gain"]) if abs(float(cfg["cam_tilt_gain"])) > 0.05 else 1.0
        pan = line_view[0] + self.yaw / pan_gain
        tilt = line_view[1] + self.close * float(cfg["gaze_closeup_deg"]) / tilt_gain
        pan = clamp(pan, float(cfg["cam_pan_min"]), float(cfg["cam_pan_max"]))
        tilt = clamp(tilt, float(cfg["cam_tilt_min"]), float(cfg["cam_tilt_max"]))
        self.active, self.target = True, (pan, tilt)
        return self.target

    def _aim_yaw(self, cfg, pilot, res, max_yaw):
        """Yaw (deg) that points the middle of the picture at the expected line, a speed-dependent distance ahead."""
        pts = expected_line(pilot, res)
        v = max(float(getattr(pilot, "v_now", 0.0) or 0.0), 0.0)
        look = clamp(float(cfg["gaze_look_cm"]) / 100.0 + 0.5 * v, 0.25, 1.0)
        ahead = [p for p in pts if p[1] > 0.10]
        aim = next((p for p in ahead if math.hypot(*p) >= look), None)
        if aim is None and ahead and math.hypot(*ahead[-1]) >= 0.25:
            aim = ahead[-1]                              # the line known is shorter than the look distance
        self.aim = aim
        if aim is None:
            return 0.0
        if abs(aim[0]) > 0.03:
            self.side = 1 if aim[0] > 0 else -1
        yaw = math.degrees(math.atan2(aim[0], aim[1])) * float(cfg["gaze_gain"])
        yaw = math.copysign(max(abs(yaw) - DEADBAND_DEG, 0.0), yaw)
        return clamp(yaw, -max_yaw, max_yaw)

    def limit_speed(self, pilot, cfg):
        """Slow the pilot down in the close-up view: an external speed limit, combined with the obstacle limit
        (the smaller wins). Called right before pilot.update(); core resets pilot.v_limit every tick."""
        f = self.speed_factor
        if f >= 0.999 or pilot is None or not hasattr(pilot, "v_limit"):
            return
        lim = f * float(cfg["auto_speed"]) / 100.0 * float(cfg["car_speed_mps"])
        if pilot.v_limit is None or lim < float(pilot.v_limit):
            pilot.v_limit, pilot.limit_reason = lim, SPEED_REASON

    # -- core glue ----------------------------------------------------------------------------------------------
    def step(self, core, now, dt):
        """Called by core._tick every tick (after the pilot): sets core.pan_t / tilt_t when the gaze drives the head."""
        cfg = core.cfg
        auto = core.mode == "auto" and not core.estop and core.link_ok
        aim = self.update(now, dt, cfg, auto=auto, pilot=core.pilot, res=core.vision.result,
                          state=core.auto_state, looking=core._look is not None)
        if aim is not None:
            core.pan_t, core.tilt_t = aim
            core._clamp_cam()

    def snapshot(self, now):
        return {"on": self.enabled, "state": self.state, "yaw": round(self.yaw, 1), "close": round(self.close, 2),
                "aim": None if self.aim is None else [round(self.aim[0], 3), round(self.aim[1], 3)],
                "target": None if self.target is None or not self.active
                else [round(self.target[0], 1), round(self.target[1], 1)],
                "clutter": round(self.clutter_f, 2), "glare": round(self.glare_f, 3), "conf": round(self.conf_f, 2),
                "speed": round(self.speed_factor, 2), "paused_s": round(max(0.0, self.paused_until - now), 1),
                "pose_aware": pose_aware()}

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

Round 4 ([G], November 2026), "make good use of the fact that the camera moves":
  * AUTO VIEW. With the Param `auto_view` on and a camera calibrated by the smart calibration, the line view is
    not a saved guess any more: car/viewpoint.py computes it from the geometry (steepest view that still sees the
    stopping distance, no walls). It is recomputed and saved when the autopilot engages (and the head goes there,
    even with `auto_gaze` off), and with `auto_gaze` on the base tilt FOLLOWS THE SPEED while driving: faster ->
    looks further, slower -> looks closer (slow, with hysteresis: the head does not pump). [P]'s floor limit
    (`TrackResult.floor_limit_v`), when present, replaces the configured "floor ends here" distance.
  * HEAD REQUESTS. Engineer [T]'s recovery logic sets `core.head_request = {"yaw_deg", "pitch_deg" or None,
    "reason", "until", "priority"}` (lost-line scans, looking towards a remembered turn). A valid request is obeyed
    before the gaze's own aim, also when `auto_gaze` is off - but never during the obstacle check (`core._look`),
    never after a manual camera command (PAUSE_S; a request with priority >= 10 also overrides that), never outside
    the servo range, and only in auto mode with pose-aware perception. When it ends the head returns to the base
    view. Yaw / pitch are CAMERA angles in the car frame (+ right, + down), converted with the calibrated chain.
  * RADAR SWEEP. With the distance sensor on the pan stage (`sonic_mount` = "pan", printed head option B), a car
    waiting in front of an obstacle sweeps the head once and notes the distance per bearing (snapshot "radar"):
    how wide the obstacle is and which side is free.
"""
import math

from . import viewpoint
from .camera_pose import pose_to_servo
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
BASE_RATE_DEG_S = 10.0   # how fast the base tilt follows the speed (slow: a moving head blurs the picture)
BASE_DEADBAND_DEG = 2.0  # the base tilt only starts to move when the wanted view differs by more than this
BASE_SPEED_STEP = 0.04   # the auto view is recomputed when the speed changed by this much (m/s)
REQUEST_OVERRIDE = 10    # a head request with at least this priority also overrides the manual-camera pause
RADAR_YAWS = (-35.0, -18.0, 0.0, 18.0, 35.0)
RADAR_HOLD_S, RADAR_AFTER_S = 0.45, 1.0   # per bearing; a blocked car waits this long before sweeping


def auto_view_ready(cfg):
    """Auto view is used only with a camera calibrated by the smart calibration (quality > 0): with a guessed
    geometry the computed view would be a guess too."""
    try:
        return bool(cfg["auto_view"]) and bool(cfg["cam_calibrated"]) and int(cfg["cam_calib_quality"]) > 0
    except (KeyError, TypeError, ValueError):
        return False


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
    # [G] this controller drives `core.head_request` itself (priority over its own aim, never during the obstacle
    # check, servo limits): [T]'s fallback `tracking.apply_head_request` in core then does nothing
    obeys_requests = True

    def __init__(self):
        self.paused_until = 0.0
        self.requests_ok = False   # [T3] the autopilot was engaged after the last manual camera command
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
        # [G] auto view, head requests, radar sweep
        self._was_auto = False
        self.base_tilt = None      # servo deg: the speed-dependent line-view tilt (None = the saved line view)
        self._base_moving = False
        self._bv = None            # (key, pan, tilt) of the last computed auto view
        self.view = None           # its explanation (dict)
        self.floor_m = None        # [P]'s floor limit as a distance, filtered
        self.request = None        # the head request being obeyed
        self.radar = []            # [(bearing deg, cm or None)] of the last sweep
        self._radar = None         # sweep in progress
        self._blocked_since = None

    # -- inputs -----------------------------------------------------------------------------------------------
    def manual(self, now):
        """The user moved the camera by hand: leave the head alone for a while."""
        self.paused_until = now + PAUSE_S
        self.requests_ok = False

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
        # [G] where the floor ends according to the perception ([P]'s floor_limit_v), as a distance on the floor
        v_lim, cam = getattr(res, "floor_limit_v", None), (res.debug or {}).get("cam") if hasattr(res, "debug") else None
        if v_lim is not None and cam is not None:
            try:
                X, Z = cam.pixel_to_ground(cam.cx, float(v_lim))
                d = math.hypot(float(X), float(Z))
                if math.isfinite(d) and d > 0.2:
                    self.floor_m = d if self.floor_m is None else self.floor_m + a * (d - self.floor_m)
            except Exception:
                pass

    # -- [G] auto view and head requests ------------------------------------------------------------------------
    def _base_view(self, cfg, now, dt, pilot, line_view):
        """(pan, tilt) the gaze works around: the saved line view, or the Auto view for the current speed."""
        if not auto_view_ready(cfg):
            self.base_tilt, self._bv = None, None
            return line_view
        v = max(float(getattr(pilot, "v_now", 0.0) or 0.0), 0.0)
        key = (getattr(cfg, "version", 0), int(v / BASE_SPEED_STEP), None if self.floor_m is None else round(self.floor_m, 1))
        if self._bv is None or self._bv[0] != key:
            # never flatter... never STEEPER than what 70 % of the cruise speed needs: the car is about to speed up
            v_view = max(v, 0.7 * viewpoint.cruise_speed_mps(cfg))
            # [T2] (round 5b, end-to-end simulator) the perception's floor limit may make the view STEEPER to keep
            # walls out of the picture, but never shorter than the look-ahead the car needs: on the glossy floor
            # it read 21-28 cm (window reflections taken for the wall), the head tilted 14 deg down, the camera saw
            # 25 cm of tape and lost the S-bends ("gaze on" worse than off). A wall nearer than that is an obstacle
            # for the obstacle detector, not a view limit.
            floor = self.floor_m
            if floor:
                floor = max(floor, viewpoint.look_distance_m(cfg, v_view) / 0.9)
            cond = {"floor_limit_m": floor} if floor else None
            pan, tilt, self.view = viewpoint.best_view(cfg, v_view, cond)
            self._bv = (key, pan, tilt)
        _, pan, tilt = self._bv
        if self.base_tilt is None:
            self.base_tilt = line_view[1]
        err = tilt - self.base_tilt
        if abs(err) > BASE_DEADBAND_DEG:
            self._base_moving = True
        if self._base_moving:
            step = BASE_RATE_DEG_S * dt
            self.base_tilt += clamp(err, -step, step)
            if abs(tilt - self.base_tilt) < 0.25:
                self._base_moving = False
        return pan, self.base_tilt

    @staticmethod
    def _valid_request(request, now):
        """The head request if it is well formed and not over, else None."""
        if not isinstance(request, dict):
            return None
        try:
            yaw = float(request["yaw_deg"])
            until = float(request.get("until", 0.0))
            pitch = request.get("pitch_deg")
            pitch = None if pitch is None else float(pitch)
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(yaw) or now >= until or (pitch is not None and not math.isfinite(pitch)):
            return None
        return {"yaw_deg": yaw, "pitch_deg": pitch, "reason": str(request.get("reason", "")),
                "priority": int(request.get("priority", 0) or 0), "until": until}

    def _obey(self, req, cfg, base):
        """Servo targets for a head request (camera yaw / pitch in the car frame), inside the servo range."""
        yaw = clamp(req["yaw_deg"], -90.0, 90.0)
        if req["pitch_deg"] is None:
            pan, _ = pose_to_servo(cfg, yaw, float(cfg["cam_pitch_deg"]))
            tilt = base[1]
        else:
            pan, tilt = pose_to_servo(cfg, yaw, clamp(req["pitch_deg"], -10.0, 89.0))
        pan = clamp(pan, float(cfg["cam_pan_min"]), float(cfg["cam_pan_max"]))
        tilt = clamp(tilt, float(cfg["cam_tilt_min"]), float(cfg["cam_tilt_max"]))
        self.request, self.yaw = req, yaw
        self.state = "request: " + (req["reason"] or "head")
        self.active, self.target, self.scan_t0 = True, (pan, tilt), None
        return self.target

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
    def update(self, now, dt, cfg, *, auto, pilot, res, state, looking, request=None):
        """Head targets (pan, tilt) in servo degrees for this tick, or None to leave the head alone.

        auto: the autopilot is driving; pilot: the following model; res: latest TrackResult; state: the pilot's
        state this tick ("follow", "memory", "search", ...); looking: the obstacle check holds the head;
        request: engineer [T]'s `core.head_request` (see the module docstring)."""
        self._watch_quality(res, pilot)
        engaged, self._was_auto = auto and not self._was_auto, auto
        if engaged:
            # [T3] engaging the autopilot hands the head over to the tracking: a camera preset pressed just before
            # ("line" view, the usual way to start) paused every head request for PAUSE_S - the first 3-4 s of
            # driving, the first corner of a zigzag and the first bend of an S included (end-to-end simulator). The
            # tracking's requests now pass; the gaze's own aim still waits for the pause to end.
            self.requests_ok = True
        elif not auto:
            self.requests_ok = False
        usable = auto and cfg["vision_mode"] != "simple"
        go_to_view = False
        if engaged and usable and auto_view_ready(cfg):
            # [G] the autopilot starts: the line view is computed for the cruise speed and saved
            self.view = viewpoint.apply_auto_view(cfg)
            self.base_tilt, self._bv = None, None
            go_to_view = pose_aware() and now >= self.paused_until
        line_view = (float(cfg["line_pan"]), float(cfg["line_tilt"]))
        self.enabled = bool(cfg["auto_gaze"])
        req = self._valid_request(request, now) if usable and pose_aware() else None
        if req is None:
            self.request = None
        if not usable or (not self.enabled and req is None):
            was = self.active and now >= self.paused_until
            self.yaw, self.close, self.closeup, self.clean_since, self.scan_t0 = 0.0, 0.0, False, None, None
            self.active, self.state, self.speed_factor, self.aim = False, "off", 1.0, None
            # the pilot stopped (or a head request ended): back to the line view, once
            return line_view if (was or (go_to_view and not looking)) else None
        if looking:
            self.state = "checking"                     # obstacle check: the head belongs to core for now
            return None
        if now < self.paused_until and not (req is not None and (req["priority"] >= REQUEST_OVERRIDE
                                                                 or self.requests_ok)):
            self.state = "paused"
            self.close = max(0.0, self.close - dt / CLOSE_OUT_S)
            self.speed_factor, self.active = 1.0, False
            return None
        base = self._base_view(cfg, now, dt, pilot, line_view) if self.enabled else line_view
        if req is not None:
            if not self.enabled:
                self.speed_factor = 1.0
            return self._obey(req, cfg, base)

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
        pan = base[0] + self.yaw / pan_gain
        tilt = base[1] + self.close * float(cfg["gaze_closeup_deg"]) / tilt_gain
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
                          state=core.auto_state, looking=core._look is not None,
                          request=getattr(core, "head_request", None))
        sweep = self._radar_sweep(core, now, auto)
        if sweep is not None:
            aim = sweep
        if aim is not None:
            core.pan_t, core.tilt_t = aim
            core._clamp_cam()

    def _radar_sweep(self, core, now, auto):
        """[G] sensor on the pan stage (`sonic_mount` = "pan"): a car waiting in front of an obstacle sweeps the
        head once and notes the sensor's distance at each bearing. Returns head targets while sweeping, else None."""
        cfg = core.cfg
        waiting = (auto and getattr(core, "blocked", False) and cfg["sonic_mount"] == "pan" and cfg["sonic_enabled"]
                   and core._look is None and now >= self.paused_until and self.request is None and pose_aware()
                   and cfg["vision_mode"] != "simple")
        if not waiting:
            self._blocked_since, self._radar = None, None
            return None
        if self._blocked_since is None:
            self._blocked_since = now
        if self._radar is None:
            if now - self._blocked_since < RADAR_AFTER_S or self._radar == "done":
                return None
            self._radar = {"t0": now, "got": []}
        if self._radar == "done":
            return None
        k = int((now - self._radar["t0"]) / RADAR_HOLD_S)
        got = self._radar["got"]
        while len(got) < min(k, len(RADAR_YAWS)):               # the bearing just left: keep its reading
            cm = core.sonic.reading_cm(now, max_age=0.6 * RADAR_HOLD_S)
            got.append((RADAR_YAWS[len(got)], None if cm is None else round(cm)))
        if k >= len(RADAR_YAWS):
            self.radar, self._radar = got, "done"
            free = [f"{'left' if y < 0 else 'right'} ({abs(y):.0f} deg)" for y, cm in got
                    if y != 0.0 and (cm is None or cm > 80)]
            core._event("obstacle", "Radar sweep: " + ", ".join(f"{y:+.0f} deg {'-' if cm is None else cm} cm"
                                                                 for y, cm in got)
                        + (". Free: " + ", ".join(free) + "." if free else ". No free side."))
            return float(cfg["line_pan"]), core.tilt_t
        pan, _ = pose_to_servo(cfg, RADAR_YAWS[k], float(cfg["cam_pitch_deg"]))
        self.state = "radar sweep"
        return clamp(pan, float(cfg["cam_pan_min"]), float(cfg["cam_pan_max"])), core.tilt_t

    def snapshot(self, now):
        return {"on": self.enabled, "state": self.state, "yaw": round(self.yaw, 1), "close": round(self.close, 2),
                "aim": None if self.aim is None else [round(self.aim[0], 3), round(self.aim[1], 3)],
                "target": None if self.target is None or not self.active
                else [round(self.target[0], 1), round(self.target[1], 1)],
                "clutter": round(self.clutter_f, 2), "glare": round(self.glare_f, 3), "conf": round(self.conf_f, 2),
                "speed": round(self.speed_factor, 2), "paused_s": round(max(0.0, self.paused_until - now), 1),
                "pose_aware": pose_aware(),
                # [G]
                "request": None if self.request is None else self.request["reason"],
                "base_tilt": None if self.base_tilt is None else round(self.base_tilt, 1),
                "view": None if self.view is None else {k: self.view.get(k) for k in
                                                         ("tilt", "pitch_deg", "near_cm", "far_cm", "look_cm",
                                                          "speed_mps", "limits")},
                "floor_cm": None if self.floor_m is None else round(self.floor_m * 100),
                "radar": [[y, cm] for y, cm in self.radar]}

"""Two manoeuvres on top of the autopilot (Aymen KHECHINE, pillar 1, late November 2026).

"bypass"  OBSTACLE ON THE LINE. The autopilot already stops in front of an obstacle standing on the tape and
          waits (core._watch_obstacles). With Param `obstacle_action` = "bypass" the car then goes around it:
            confirm   the obstacle is still there on `bypass_confirm_n` separate observations (camera frames,
                      sensor echoes) -> "Obstacle on the line" message;
            scan      the head looks at the obstacle low / middle / high and searches an ARROW sign on it
                      (car/arrows.py). Arrow -> that side; no arrow -> `bypass_default_side` (right);
            reverse   only if the car stands too close to swing out (beeps first, at most `bypass_reverse_max_cm`);
            swing     out to a lane beside the obstacle, then along it; the head looks where the car goes, then
                      towards the tape's side, and straight ahead again every now and then (distance sensor);
            approach  the tape is seen again beyond the obstacle (at the same place of the floor from two car
                      positions: a reflection moves with the car, tape does not) -> one smooth curve back onto it,
                      no back-and-forth; the following model takes over when the car is on the tape and aligned.
"join"    JOIN A LINE. The car is not on a tape: it looks around with the head (look), turns on the spot-ish if
          nothing is seen (turn), drives to the tape it found and merges onto it (approach), same ending.

Both are ONE state machine here because they share everything after "a tape has been found": Maneuvers.update()
replaces the following model's output while a manoeuvre runs (core._tick), then hands back. Nothing here runs
while no manoeuvre is active, so the line following itself is untouched.

For later feedback algorithms: `Maneuvers.listeners` (callables receiving every phase change / decision as a dict),
`Maneuvers.snapshot()` (the live state, also in the console's state message and the recorded sessions) and
`Maneuvers.history`. The side decision is one method (`_decide_side`): a cone colour or a spoken order can replace
the arrow there.

Frames: the pilots' odometry frame ("world": x right, z forward at power-up, heading + = turned right; from
linemap.Odometry, dead reckoning + visual odometry) and the car frame (origin: front axle, x right, z forward).
"""
import math
from collections import deque

import numpy as np

from .arrows import ArrowVote
from .camera_pose import pose_to_servo, servo_to_pose
from .controller import AutoOutput
from .drive import vector_torque, vectored_yaw_gain
from .linemap import to_frame, to_world
from .ranging import sonic_coverage_m

# the car's body around the car frame's origin (front axle), metres
CAR_HALF_W = 0.095
NOSE_M = 0.05                 # body ahead of the front axle
TAIL_M = 0.04                 # ... and behind the rear axle
TRAILER_M = 0.03              # the lane is this much further out than the clearance asks: the rear follows late

MIN_LINE_M = 0.18             # shortest piece of tape worth going to
MATCH_M = 0.07                # two detections of the same tape: median distance below this (odometry frame)
PARALLAX_M = 0.08             # the car must come this much nearer before tape / reflection is decided
STEADY_DEG = 2.5              # frames taken while the head turned more than this are not used
LOOK_HOLD_S = 0.75            # one head position of the look-around
LOOK_SETTLE_S = 0.30
SCAN_HOLD_S = 0.8             # one head tilt of the arrow scan
STOP_AHEAD_M = 0.17           # something this near straight ahead: stop
WAIT_BLOCKED_S = 4.0          # ... and give up after this long
TURN_STEP_DEG = 120.0         # "join": the car turns this much between two look-arounds
TURN_MAX_DEG = 730.0           # two rounds: on the spot, then a wider one (the tape is only seen from ~40 cm)
SWING_DEG = 45.0              # heading reached when swinging out beside an obstacle
RETURN_DEG = 25.0             # ... and the angle of the way back towards where the tape was
SEE_TAPE_M = 0.40             # the 3 cm tape is seen from the 8 cm high camera up to about this far to the side
JOINED_OFFSET_M = 0.03        # on the tape ...
JOINED_ANGLE_DEG = 8.0        # ... and along it
JOINED_HOLD_S = 0.3
HANDOVER_WAIT_S = 2.5
TIMEOUT_S = 150.0
LOOK_MIN_M, LOOK_MAX_M, LOOK_GAIN = 0.18, 0.30, 0.35     # pure-pursuit look-ahead on the way onto the tape
SWING_LOOK_M = 0.10           # ... and along the planned way around the obstacle
LOST_SIGHT_M = 0.14           # driven this far towards a tape without seeing it: stop and look again


def _length(P):
    P = np.asarray(P, np.float64)
    return float(np.hypot(*np.diff(P, axis=0).T).sum()) if len(P) > 1 else 0.0


def _resample(P, step=0.02):
    P = np.asarray(P, np.float64).reshape(-1, 2)
    if len(P) < 2:
        return P
    seg = np.hypot(*np.diff(P, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])
    P, seg = P[keep], seg[seg > 1e-6]
    if len(P) < 2:
        return P
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def _extend(P, before=0.0, after=0.0):
    """The polyline continued straight at its ends (2 cm points)."""
    P = np.asarray(P, np.float64)
    out = [P]
    if after > 0 and len(P) >= 2:
        k = min(len(P) - 1, 5)
        d = P[-1] - P[-1 - k]
        d = d / (np.hypot(*d) or 1.0)
        out.append(P[-1] + np.outer(np.arange(0.02, after + 1e-9, 0.02), d))
    if before > 0 and len(P) >= 2:
        k = min(len(P) - 1, 5)
        d = P[0] - P[k]
        d = d / (np.hypot(*d) or 1.0)
        out.insert(0, P[0] + np.outer(np.arange(before, 0.0, -0.02), d))
    return np.concatenate(out)


def _dist(Q, P):
    """Distance of every point of Q to the (dense) polyline P."""
    Q, P = np.asarray(Q, np.float64).reshape(-1, 2), np.asarray(P, np.float64).reshape(-1, 2)
    return np.sqrt(((Q[:, None, :] - P[None, :, :]) ** 2).sum(2)).min(1)


def turn_radius_m(cfg, boost=1.0, margin=1.2):
    """Radius (m) the car is planned to turn at: full lock, the inner rear wheel slowed by the torque vectoring
    (`boost`, as in the sharp-corner manoeuvre), times a margin so the steering keeps some authority."""
    r = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05) / math.tan(math.radians(float(cfg["steer_max_deg"])))
    if boost <= 0.0:
        return margin * r
    left, right = vector_torque(30.0, 1.0, cfg, boost)
    return margin * r / max(vectored_yaw_gain(left, right, 1.0, cfg), 1.0)


def body_side(front, wheelbase_m):
    """The car's inner side while its front axle runs along `front` ((N, 2) as (y, z), starting along z): the rear
    axle is dragged behind like a trailer (it cuts the corners), so the body is not along the path. Returns the
    points (y, z) of the inner side (the side towards y = 0) for every position, shape (N, 5, 2): front corner,
    three points along the side, rear corner."""
    F = np.asarray(front, np.float64)
    rear = F[0] - np.array([0.0, wheelbase_m])
    out = np.empty((len(F), 5, 2))
    for k, f in enumerate(F):
        d = f - rear
        d = d / (np.hypot(*d) or 1.0)
        rear = f - wheelbase_m * d
        inward = np.array([-d[1], d[0]])                  # 90 deg from the heading, towards smaller y
        if inward[0] > 0:
            inward = -inward
        for m, along in enumerate(np.linspace(NOSE_M, -(wheelbase_m + TAIL_M), 5)):
            out[k, m] = f + along * d + CAR_HALF_W * inward
    return out


def swing_path(lane_m, edge_m, gap_m, radius_m, reverse_max_m, clear_m=0.08, depth_m=0.25, wheelbase_m=0.17,
               angles=(SWING_DEG, 55.0, 65.0, 75.0)):
    """The way out beside an obstacle, in the LINE frame of the stopped car (z along the tape, y sideways towards
    the passing side): an arc out, a straight diagonal, an arc back, then parallel to the tape `lane_m` beside it.

    edge_m: the obstacle's edge on the passing side (m from the tape); gap_m: front axle -> its near face;
    depth_m: how deep it is taken to be.
    Returns (points (N, 2) as (y, z), reverse_m, swing_deg): the car must first back up reverse_m so that its whole
    inner side (front corner to rear corner, the rear dragged behind the front) stays clear_m away from the
    obstacle. The gentlest swing angle that fits is used; reverse_m is None when even the steepest one with
    reverse_max_m is not enough (that plan is returned all the same)."""
    R = radius_m
    last = None
    for deg in angles:
        th = math.radians(deg)
        if 2.0 * R * (1.0 - math.cos(th)) > lane_m:
            th = math.acos(max(1.0 - lane_m / (2.0 * R), -1.0))
        d = max((lane_m - 2.0 * R * (1.0 - math.cos(th))) / max(math.sin(th), 1e-6), 0.0)
        pts = []                                        # (y, z)
        for a in np.linspace(0.0, th, max(int(R * th / 0.015), 3)):
            pts.append((R * (1.0 - math.cos(a)), R * math.sin(a)))
        y0, z0 = pts[-1]
        for q in np.arange(0.015, d + 1e-9, 0.015):
            pts.append((y0 + q * math.sin(th), z0 + q * math.cos(th)))
        y0, z0 = pts[-1]
        for a in np.linspace(th, 0.0, max(int(R * th / 0.015), 3))[1:]:
            pts.append((y0 + R * (math.cos(a) - math.cos(th)), z0 + R * (math.sin(th) - math.sin(a))))
        P = np.array(pts)
        tail = np.arange(P[-1, 1] + 0.015, P[-1, 1] + depth_m + gap_m + reverse_max_m + 0.6, 0.015)
        full = np.concatenate([P, np.stack([np.full(len(tail), lane_m), tail], 1)])     # ... and along the lane
        side = body_side(full, wheelbase_m).reshape(-1, 2)
        for rev in np.arange(0.0, reverse_max_m + 1e-9, 0.02):
            z = side[:, 1] - rev
            hit = (z >= gap_m - clear_m) & (z <= gap_m + depth_m + clear_m) & (side[:, 0] < edge_m + clear_m)
            if not hit.any():
                return np.stack([P[:, 0], P[:, 1] - rev], 1), float(rev), math.degrees(th)
        last = (np.stack([P[:, 0], P[:, 1] - reverse_max_m], 1), None, math.degrees(th))
    return last


class AxleOdometry:
    """Dead reckoning of the CAR FRAME'S ORIGIN (the front axle, under the lens) during a manoeuvre, from the wheel
    and steering COMMANDS (bicycle model + the torque-vectoring yaw gain of drive.py).

    Two differences with the pilots' odometry (linemap.Odometry), both measured in the end-to-end simulator:
      * that one moves its point along the car's heading, exact for the REAR axle only: the front axle also swings
        sideways by wheelbase x yaw rate (13 cm on a 50 deg swing beside an obstacle);
      * that one takes the speed from the camera (visual odometry). In a tight turn the floor patch rotates out of
        the camera's view and the camera says "standing still": a 169 deg turn was counted as 120 deg. Here the
        speed is the commanded one times the command-to-speed ratio learned on the line just before (`scale`),
        capped at what the manoeuvre asks for (the start-up kick sends much more power for a moment).
    Origin: where the car stood when the manoeuvre started (x right, z ahead, heading 0)."""

    def __init__(self):
        self.reset(0.0)

    def reset(self, now, scale=1.0):
        self.pose = (0.0, 0.0, 0.0)
        self.distance = 0.0
        self.scale = max(0.6, min(1.4, float(scale)))
        self.poses = deque([(now, 0.0, 0.0, 0.0)], maxlen=400)

    def step(self, now, dt, left_pct, right_pct, steer, cfg, v_max):
        vmax = float(cfg["car_speed_mps"])
        wheelbase = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
        v = (left_pct + right_pct) / 200.0 * vmax * self.scale
        v = max(-v_max, min(v_max, v))
        omega = v * math.tan(steer * math.radians(float(cfg["steer_max_deg"]))) / wheelbase
        if left_pct != right_pct:
            omega *= vectored_yaw_gain(left_pct, right_pct, steer, cfg)
        x, z, th = self.pose
        mid = th + 0.5 * omega * dt
        lever = wheelbase * omega * dt
        self.pose = (x + v * dt * math.sin(mid) + lever * math.cos(mid),
                     z + v * dt * math.cos(mid) - lever * math.sin(mid), th + omega * dt)
        self.distance += math.hypot(v * dt, lever)
        self.poses.append((now,) + self.pose)

    def pose_at(self, t):
        prev = None
        for te, x, z, th in self.poses:
            if te >= t:
                if prev is None:
                    return (x, z, th)
                f = (t - prev[0]) / max(te - prev[0], 1e-6)
                return tuple(p + f * (q - p) for p, q in zip(prev[1:], (x, z, th)))
            prev = (te, x, z, th)
        return self.pose


class Maneuvers:
    """The manoeuvre supervisor of a CarCore: at most one manoeuvre at a time. See the module docstring."""

    def __init__(self, core):
        self.core = core
        self.listeners = []                  # callables(dict): every phase change and decision
        self.history = deque(maxlen=80)
        self.last = None                     # how the last manoeuvre ended
        self._confirm = None
        self._retry_after = -1e9
        self._now = 0.0
        self.odo = AxleOdometry()
        self._clear()

    # ------------------------------------------------------------------------------------------------ state
    def _clear(self):
        self.kind = None                     # None | "bypass" | "join"
        self.phase = "idle"
        self.t0 = self.phase_t0 = 0.0
        self.side, self.side_source = 0, ""
        self.vote = ArrowVote()
        self.obs = None                      # the obstacle: {"gap", "x", "half_w", "source"} at the stop
        self.frame = None                    # line frame: (ox, oz, heading) in the odometry frame
        self.path = None                     # swing / lane reference (odometry frame)
        self.lane = 0.0
        self.z_merge = 0.0
        self.after_bypass = False            # "join" used to find the tape again after a bypass
        self._returning = False              # past the obstacle: on the way back towards where the tape was
        self.prefer_dir = None               # "join" after a bypass: the direction the tape was followed in
        self.line = None                     # the tape we go to (odometry frame, in the driving direction)
        self.anchor = None                   # ... as first seen (parallax check)
        self.verified = False
        self.e0 = self.e0_seen = 0.0
        self.anchor_c = None
        self.moved_n = 0
        self.lock_dist = self.match_dist = 0.0
        self.seen = []                       # look-around / pass: candidate tapes {"w", "hits", "len", "dist0", ...}
        self.phantoms = []                   # reflections found out: offset from the car when dropped
        self.head = None                     # (yaw_deg, pitch_deg) wanted, None = line view
        self._head_cmd = None
        self._head_t = -1e9
        self._straight_since = None
        self._look_i = 0
        self._turned = 0.0
        self._turn_from = 0.0
        self._turn_dir = 1
        self._rev_from = None
        self._rev_need = 0.0
        self._joined_since = None
        self._handover_t0 = None
        self._blocked_since = None
        self._frame_id = -1
        self._fresh = None
        self._obst = deque(maxlen=40)        # (t, x, z, half_w) obstacle points seen on the way (odometry frame)
        self._conf = None
        self._beeped = False
        self.note = ""

    @property
    def active(self):
        return self.kind is not None

    def _emit(self, what, **info):
        ev = dict(info, what=what, kind=self.kind, phase=self.phase, t=round(self._now, 2))
        self.history.append(ev)
        for f in list(self.listeners):
            try:
                f(ev)
            except Exception as e:           # a feedback algorithm must never stop the car's control
                print("maneuver listener error:", repr(e))

    def _say(self, text, level="info", sfx=None):
        self.core._event("maneuver", text, level)
        if sfx:
            self.core.sound.sfx(sfx, interrupt=sfx in ("reverse_beep", "recover_alert"))

    def _go(self, phase, now):
        self.phase, self.phase_t0 = phase, now
        self._emit("phase")

    def _odo(self):
        return self.odo

    def _begin(self, now):
        """Odometry of the manoeuvre starts here (origin: the car now)."""
        self.odo.reset(now, getattr(self.core.models.map.odo, "scale", 1.0))

    def snapshot(self):
        """Live state for the console, the recorded sessions and later feedback algorithms."""
        if not self.active:
            return {"active": None, "last": self.last}
        o = self.obs or {}
        return {"active": self.kind, "phase": self.phase, "secs": round(self._now - self.t0, 1),
                "side": {1: "right", -1: "left"}.get(self.side), "side_source": self.side_source,
                "checks": (self._conf or {}).get("n", 0),
                "arrow": self.vote.as_dict(), "obstacle_cm": None if not o else round(100 * o["gap"]),
                "obstacle_width_cm": None if not o else round(200 * o["half_w"]),
                "lane_cm": round(100 * self.lane), "line_found": self.line is not None, "verified": self.verified,
                "candidates": len(self.seen), "phantoms": len(self.phantoms), "note": self.note}

    # ------------------------------------------------------------------------------------------------ starting
    def note_blocked(self, now, res):
        """Called every tick while the autopilot waits in front of an obstacle on the line (Param `obstacle_action`
        = "bypass"): once the car stands still the bypass starts with its own check of the obstacle. Returns True
        when it started."""
        core, cfg = self.core, self.core.cfg
        self._now = now
        if self.active or cfg["obstacle_action"] != "bypass" or cfg["vision_mode"] == "simple":
            return False
        if now < self._retry_after or abs(core.speed) > 1.0:
            return False
        if not cfg["cam_calib_done"]:
            # Distances from an uncalibrated camera are up to 1.5 x off: in the simulator the car then touched the
            # box while swinging out. No going around before the camera is calibrated: it waits, as before.
            self._retry_after = now + 20.0
            core._event("maneuver", "Go around needs a calibrated camera (Calibrate camera > Smart calibration): "
                                    "waiting for the obstacle to go instead.", "warn")
            return False
        c = self._confirm
        if c is None:
            c = self._confirm = {"t0": now}
        if now - c["t0"] < 0.3:
            return False
        self._start_bypass(now, res)
        return True

    def clear_confirm(self):
        self._confirm = None

    def _start_bypass(self, now, res):
        core, cfg = self.core, self.core.cfg
        self._clear()
        self._confirm = None
        self._begin(now)
        self.kind, self.t0 = "bypass", now
        view = core.obstacle
        cam = res.obstacle if res is not None else None
        gap = view.distance_m if view.distance_m is not None else (cam or {}).get("distance_m")
        if gap is None:
            gap = getattr(core, "_hidden_by", None) or float(cfg["obstacle_stop_cm"]) / 100.0
        # what the camera saw of it from the line view (later frames, head level, are added in the confirm phase)
        self._conf = {"n": 0, "miss": 0, "t": now, "cm": [], "d": [], "fid": -1,
                      "x": [float(cam["x_cm"]) / 100.0] if cam else [],
                      "w": [float(cam["width_cm"]) / 100.0] if cam and cam.get("width_cm") else []}
        self.obs = {"gap": float(gap), "x": 0.0, "half_w": float(cfg["bypass_obstacle_width_cm"]) / 200.0,
                    "source": view.source or "camera"}
        # line frame: the tape's direction at the car, from the last detection (else the car's own axis)
        ox, oz, th = self._odo().pose
        lean = 0.0
        if res is not None and res.found and res.path_m and len(res.path_m) >= 3:
            P = np.asarray(res.path_m, np.float64)
            lean = math.atan2(P[-1, 0] - P[0, 0], P[-1, 1] - P[0, 1])
            lean = max(-0.5, min(0.5, lean))
        self.frame = (ox, oz, th + lean)
        core.pilot.v_limit = None
        self._emit("bypass_started", gap_cm=round(gap * 100), source=self.obs["source"])
        self._go("confirm", now)

    def _ph_confirm(self, now, dt):
        """Is it really there? The head looks level at it: `bypass_confirm_n` separate observations (an echo of the
        distance sensor, or the camera's obstacle detector), 0.25 s apart, before anything else is done. Nothing
        seen five times in a row: false alarm, the following model goes on."""
        core, cfg = self.core, self.core.cfg
        c = self._conf
        self._look_ahead(4.0)
        self.note = f"checking the obstacle ({c['n']}/{int(cfg['bypass_confirm_n'])})"
        ready = self._straight_since is not None and now - self._straight_since >= 0.45
        if ready and now - c["t"] >= 0.25:
            c["t"] = now
            hit = False
            if cfg["sonic_enabled"] and core.sonic.working(now):
                cm = core.sonic.reading_cm(now, max_age=0.2)
                if cm is not None and 3.0 <= cm <= 90.0 and cm / 100.0 < sonic_coverage_m(cfg, core.tilt, core.pan):
                    c["cm"].append(float(cm))
                    hit = True
            res = self._fresh if self._fresh is not None else core.vision.result
            if res is not None and res.frame_id != c["fid"]:
                c["fid"] = res.frame_id
                for o in (res.debug or {}).get("obstacles") or []:
                    if abs(o.x_m) - o.width_m / 2.0 < 0.12 and o.distance_m < 0.9:
                        c["d"].append(float(o.distance_m))
                        c["x"].append(float(o.x_m))
                        c["w"].append(float(o.width_m))
                        hit = True
                        break
            c["n"], c["miss"] = (c["n"] + 1, 0) if hit else (c["n"], c["miss"] + 1)
        if c["miss"] >= 5 or now - self.phase_t0 > 6.0:
            self.core._event("maneuver", "The obstacle is not there any more: driving on.")
            self._retry_after = now + 3.0
            self._finish("not confirmed", ok=False)
            return self.core.steer, 0.0, 0.0
        if c["n"] >= int(cfg["bypass_confirm_n"]):
            o = self.obs
            if c["cm"]:
                o["gap"], o["source"] = float(np.median(c["cm"])) / 100.0, ("camera+sensor" if c["d"] else "sensor")
            elif c["d"]:
                o["gap"], o["source"] = float(np.median(c["d"])), "camera"
            if c["x"]:
                o["x"] = float(np.median(c["x"]))
            if c["w"]:
                o["half_w"] = min(max(float(np.median(c["w"])) / 2.0, 0.03), 0.30)
            core.blocked, core._clear_since = False, None
            self._say(f"Obstacle on the line, {o['gap'] * 100:.0f} cm ahead (checked {c['n']} times, {o['source']}).",
                      "warn", "horn")
            self._emit("obstacle_confirmed", checks=c["n"], gap_cm=round(o["gap"] * 100), source=o["source"],
                       width_cm=round(200 * o["half_w"]), x_cm=round(100 * o["x"]))
            if cfg["bypass_arrow_scan"]:
                core.vision.arrow_scan = True
                self._go("scan", now)
                return self.core.steer, 0.0, 0.0
            return self._decide_side(now)
        return self.core.steer, 0.0, 0.0

    def start_join(self, now, turn_dir=1, why="asked", prefer=None):
        """Look for a tape around the car and join it. (Also the fallback of a bypass that lost the tape.)"""
        fallback = self.kind == "bypass"
        after = self.active and self.after_bypass            # (looking again after a bypass stays "after a bypass")
        keep = (self.phantoms, self.t0) if (fallback or self.active) else ([], now)
        turned = self._turned if self.kind == "join" else 0.0   # (looking again does not start the rounds anew)
        self._now = now
        self._clear()
        if not (fallback or after):
            self._begin(now)
        self.kind = "join"
        self.phantoms, self.t0 = keep
        self._turned = turned
        self.prefer_dir = prefer
        self.after_bypass = fallback or after
        self._turn_dir = 1 if turn_dir >= 0 else -1
        if not (fallback or after):
            self._say("Join a line: looking around for the tape.")
        self._emit("join_started", why=why)
        self._start_look(now)

    def cancel(self, why="cancelled"):
        """The autopilot was switched off (user, emergency stop, lost link) or the manoeuvre failed: forget it."""
        if not self.active:
            return
        if self.phase == "failed":               # (its result is already in self.last)
            self.core.vision.arrow_scan = False
            self._clear()
        else:
            self._finish(why, ok=False, quiet=True)

    def _finish(self, how, ok=True, quiet=False):
        self.core.vision.arrow_scan = False
        self.last = {"kind": self.kind, "result": how, "ok": ok, "secs": round(self._now - self.t0, 1),
                     "side": {1: "right", -1: "left"}.get(self.side), "side_source": self.side_source}
        self._emit("finished", result=how, ok=ok)
        confirm = self._confirm
        self._clear()
        self._confirm = confirm
        if not quiet:
            self.core.gaze.paused_until = 0.0

    # ------------------------------------------------------------------------------------------------ one tick
    def update(self, now, dt, res):
        """One control tick of the running manoeuvre -> AutoOutput (None when it has just handed back)."""
        core, cfg = self.core, self.core.cfg
        self._now = now
        self._fresh = None
        if cfg["steer_mode"] == "servo":                 # (what the wheels were told since the last tick)
            self.odo.step(now, dt, core.wheels[0], core.wheels[1], core.steer, cfg, 1.3 * self._speed())
        if res is not None and res.frame_id != self._frame_id:
            self._frame_id = res.frame_id
            from .tracking import pose_spread_deg
            if pose_spread_deg(core.servo_hist, cfg, res.ts) <= STEADY_DEG:
                self._fresh = res
                self._note_obstacles(res)
        core.gaze.paused_until = now + 0.5          # the gaze controller leaves the head to the manoeuvre
        core.head_request = None
        if now - self.t0 > TIMEOUT_S:
            return self._fail("Manoeuvre took too long: stopped.")
        steer, v, vector = getattr(self, "_ph_" + self.phase)(now, dt)
        if not self.active:
            return None
        if self.phase == "failed":
            return AutoOutput(0.0, 0.0, "maneuver_failed", stop=True)
        vmax = max(float(cfg["car_speed_mps"]), 0.05)
        pct = 0.0 if abs(v) < 1e-6 else math.copysign(max(abs(v) / vmax * 100.0, float(cfg["min_drive"])), v)
        return AutoOutput(float(max(-1.0, min(1.0, steer))), pct, f"{self.kind}:{self.phase}",
                          plan={"limit": self.note or f"{self.kind}: {self.phase}", "v": round(abs(v), 2)},
                          vector=vector)

    def _fail(self, text):
        self._say(text, "danger", "recover_alert")
        self._emit("failed", text=text)
        self.core.vision.arrow_scan = False
        self.last = {"kind": self.kind, "result": text, "ok": False, "secs": round(self._now - self.t0, 1)}
        self.phase = "failed"
        return AutoOutput(0.0, 0.0, "maneuver_failed", stop=True)

    def _ph_failed(self, now, dt):
        return 0.0, 0.0, 0.0

    # ------------------------------------------------------------------------------------------------ the head
    def apply_head(self, now):
        """After the gaze controller in core._tick: the manoeuvre's own head target (saccades, not a sweep)."""
        if not self.active:
            return
        core, cfg = self.core, self.core.cfg
        if self.head is None:
            pan, tilt = float(cfg["line_pan"]), float(cfg["line_tilt"])
        else:
            pan, tilt = pose_to_servo(cfg, float(self.head[0]), float(self.head[1]))
        pan = max(float(cfg["cam_pan_min"]), min(float(cfg["cam_pan_max"]), pan))
        tilt = max(float(cfg["cam_tilt_min"]), min(float(cfg["cam_tilt_max"]), tilt))
        cur = self._head_cmd
        if cur is None or abs(pan - cur[0]) > 6.0 or abs(tilt - cur[1]) > 6.0 or \
                (now - self._head_t > 0.5 and (abs(pan - cur[0]) > 1.5 or abs(tilt - cur[1]) > 1.5)):
            self._head_cmd, self._head_t = (pan, tilt), now
        core.pan_t, core.tilt_t = self._head_cmd
        pose = servo_to_pose(cfg, *self._head_cmd)
        if abs(pose.yaw_deg) < 8.0 and pose.pitch_deg < 14.0:
            if self._straight_since is None:
                self._straight_since = now
        else:
            self._straight_since = None

    def _look_ahead(self, pitch=6.0):
        self.head = (0.0, pitch)

    def _line_pitch(self):
        cfg = self.core.cfg
        return servo_to_pose(cfg, cfg["line_pan"], cfg["line_tilt"]).pitch_deg

    def _aim_at(self, x, z):
        """Head towards a floor point of the car frame (line view when it is close ahead)."""
        d = math.hypot(x, z)
        yaw = math.degrees(math.atan2(x, max(z, 0.02)))
        if abs(yaw) < 10.0 and d < 0.45:
            self.head = None
            return
        h = float(self.core.cfg["cam_height_cm"]) / 100.0
        pitch = math.degrees(math.atan2(h, max(d, 0.1)))
        self.head = (max(-65.0, min(65.0, yaw)), max(10.0, min(self._line_pitch(), pitch + 4.0)))

    # ------------------------------------------------------------------------------------------------ obstacles on the way
    def _note_obstacles(self, res):
        pose = self._odo().pose_at(res.ts)
        for o in (res.debug or {}).get("obstacles") or []:
            try:
                w = to_world([(o.x_m, o.distance_m)], pose)[0]
            except (AttributeError, TypeError):
                continue
            self._obst.append((self._now, float(w[0]), float(w[1]), max(float(o.width_m) / 2.0, 0.03)))

    def _known(self, x, z):
        """Is this odometry-frame point the obstacle we are going around?"""
        if self.obs is None or self.frame is None:
            return False
        f = to_frame([(x, z)], self.frame)[0]
        o = self.obs
        depth = float(self.core.cfg["bypass_depth_cm"]) / 100.0
        return o["gap"] - 0.12 <= f[1] <= o["gap"] + depth + 0.15 and abs(f[0] - o["x"]) <= o["half_w"] + 0.12

    def _ahead_blocked(self, now, known_ok=False):
        """Something new close in front of the car (distance sensor / camera, head looking straight)? Text or None."""
        core, cfg = self.core, self.core.cfg
        if self._straight_since is None or now - self._straight_since < 0.4:
            return None
        pose = self._odo().pose
        if cfg["sonic_enabled"] and core.sonic.working(now):
            cm = core.sonic.reading_cm(now, max_age=0.25)
            if cm is not None:
                cover = sonic_coverage_m(cfg, core.tilt, core.pan)
                d = cm / 100.0
                if d < min(cover, STOP_AHEAD_M):
                    hit = to_world([(0.0, d)], pose)[0]
                    if not (known_ok and self._known(hit[0], hit[1])) or d < 0.08:
                        return f"something {cm:.0f} cm ahead (sensor)"
        for t, x, z, hw in self._obst:
            if now - t > 0.6 or (known_ok and self._known(x, z)):
                continue
            c = to_frame([(x, z)], pose)[0]
            if 0.0 < c[1] < STOP_AHEAD_M + 0.05 and abs(c[0]) - hw < CAR_HALF_W + 0.03:
                return f"something {c[1] * 100:.0f} cm ahead (camera)"
        return None

    def _guard(self, now, v, known_ok=False):
        """Speed after the "do not crash" check: 0 while something stands in the way. known_ok: the obstacle we are
        swinging out from does not count (it is still in front of the car at the start of the swing)."""
        why = self._ahead_blocked(now, known_ok)
        if why is None:
            self._blocked_since = None
            return v
        if self._blocked_since is None:
            self._blocked_since = now
            self._say(f"Stopped: {why}.", "warn", "horn")
        elif now - self._blocked_since > WAIT_BLOCKED_S:
            self._fail(f"The way is blocked ({why}): manoeuvre stopped.")
        return 0.0

    # ------------------------------------------------------------------------------------------------ steering
    def _speed(self):
        return float(self.core.cfg["maneuver_speed_mps"])

    def _pursue(self, path, look):
        """Pure pursuit of an odometry-frame polyline. Returns (steer, target (x, z) car frame, nearest index,
        offset m (+ = line on the right), heading error deg, points in the car frame)."""
        cfg = self.core.cfg
        Pc = to_frame(path, self._odo().pose)
        d = np.hypot(Pc[:, 0], Pc[:, 1])
        i = int(np.argmin(d))
        j = i
        acc = 0.0
        while j < len(Pc) - 1 and acc < look:
            acc += float(np.hypot(*(Pc[j + 1] - Pc[j])))
            j += 1
        tx, tz = float(Pc[j, 0]), float(Pc[j, 1])
        # The steered wheel is at the car frame's origin: pointing it at the target makes the FRONT axle (the lens,
        # the point that must end on the tape) run towards a point that is always on the path, so it closes in
        # without crossing it; the rear follows like a trailer. (Classic pure pursuit steers the rear axle onto the
        # path: its look-ahead is one wheelbase longer and the car needed 1.4 m to get back onto the tape.)
        steer = math.degrees(math.atan2(tx, max(tz, 1e-3))) / float(cfg["steer_max_deg"])
        if tz < 0.02:                                          # beside / behind the car: full lock towards it
            steer = math.copysign(1.0, tx if abs(tx) > 1e-3 else 1.0)
        k = min(i + 4, len(Pc) - 1)
        k0 = max(k - 4, 0)
        tan = Pc[k] - Pc[k0]
        heading = math.degrees(math.atan2(tan[0], tan[1])) if np.hypot(*tan) > 1e-6 else 0.0
        return max(-1.0, min(1.0, steer)), (tx, tz), i, float(Pc[i, 0]), heading, Pc

    @staticmethod
    def _vector(steer):
        """Extra torque vectoring near full lock (the inner rear wheel slowed towards a stop, as in the autopilot's
        sharp-corner manoeuvre): the car turns in 15 cm instead of 24 cm, which is what lets it swing out beside an
        obstacle without backing up half a metre."""
        return max(0.0, min(1.0, (abs(steer) - 0.55) / 0.35))

    # ------------------------------------------------------------------------------------------------ tape candidates
    def _detections(self, res):
        """The tape-like lines of a frame, in the odometry frame."""
        cfg = self.core.cfg
        pose = self._odo().pose_at(res.ts)
        tape = float(cfg["tape_width_cm"]) / 100.0
        out = []

        def add(path, width, score, primary):
            if not path or len(path) < 2:
                return
            P = _resample(path)
            if _length(P) < MIN_LINE_M:
                return
            if width is not None and not 0.65 * tape <= float(width) <= 1.5 * tape:
                return
            W = to_world(P, pose)
            off = W.mean(0) - np.asarray(self._odo().pose[:2])
            if any(np.hypot(*(off - ph)) < 0.10 for ph in self.phantoms):
                return                                   # a reflection found out before: it follows the car
            out.append({"w": W, "len": _length(P), "score": float(score or 0.0), "primary": primary})
        ev = res.evidence or {}
        if res.found and res.conf >= float(cfg["min_conf"]):
            add(res.path_m, ev.get("width_m"), ev.get("score"), True)
        for a in res.alternatives or []:
            add(a.get("path_m"), a.get("width_m"), a.get("score"), False)
        return out

    def _collect(self, dets, accept=None):
        """Detections -> self.seen: the same tape seen again (same place of the floor) gains hits and the distance
        the car covered in between (parallax)."""
        dist = self._odo().distance
        for d in dets:
            if accept is not None:
                d = accept(d)
                if d is None:
                    continue
            for c in self.seen:
                # against the FIRST view of it (c["w0"]): a reflection that creeps along with the car must not
                # drag its own reference along
                if float(np.median(_dist(d["w"], _extend(c["w0"], 0.3, 0.3)))) < MATCH_M:
                    c["hits"] += 1
                    c["moved"] = max(c["moved"], dist - c["dist0"])
                    if d["len"] >= c["len"]:
                        c["w"], c["len"] = d["w"], d["len"]
                    c["score"] = max(c["score"], d["score"])
                    break
            else:
                self.seen.append(dict(d, hits=1, dist0=dist, moved=0.0, w0=d["w"]))

    def _lock(self, cand, now, direction=None, verified=False):
        """Go to this tape. direction: unit vector (odometry frame) to drive along it (default: the way that needs
        the least turning)."""
        W = np.asarray(cand["w"], np.float64)
        _, _, th = self._odo().pose
        fwd = np.array([math.sin(th), math.cos(th)]) if direction is None else np.asarray(direction, np.float64)
        if float(np.dot(W[-1] - W[0], fwd)) < 0:
            W = W[::-1].copy()
        self.line, self.anchor = W, W.copy()
        # how far beside the tape the car is now: closing in on it is what tells tape from a reflection
        self.e0 = float(_dist([self._odo().pose[:2]], _extend(W, 0.5, 0.5))[0])
        self.anchor_c = to_frame(W, self._odo().pose)        # ... and where it is seen from the car now
        self.e0_seen = float(_dist([(0.0, 0.0)], _extend(self.anchor_c, 0.5, 0.5))[0])
        # (a tape already under the car cannot be tested by closing in: it is trusted, as the autopilot would)
        self.verified = verified or (self.e0 < 0.12 and cand.get("hits", 0) >= 3 and cand.get("len", 0.0) >= 0.30)
        self.moved_n = 0
        self.lock_dist = self.match_dist = self._odo().distance
        self._joined_since = self._handover_t0 = None
        self._emit("line_locked", length_cm=round(100 * _length(W)), verified=verified)
        self._go("approach", now)

    # ================================================================================================ BYPASS
    def _ph_scan(self, now, dt):
        """Head low / middle / high on the obstacle: every steady frame votes for the arrow it shows (or none)."""
        core = self.core
        low = self._line_pitch()
        yaw = math.degrees(math.atan2(self.obs["x"], max(self.obs["gap"], 0.1)))
        pitches = (low, 0.5 * low - 4.0, -14.0, 0.5 * low - 4.0)
        k = int((now - self.phase_t0) / SCAN_HOLD_S)
        res = self._fresh
        if res is not None and now - self.phase_t0 - k * SCAN_HOLD_S >= LOOK_SETTLE_S and getattr(res, "arrow_checked", False):
            self.vote.add(getattr(res, "arrow", None))
        if k >= len(pitches) or (self.vote.decision() and self.vote.frames >= 6 and k >= 2):
            core.vision.arrow_scan = False
            return self._decide_side(now)
        self.head = (yaw, pitches[k])
        self.note = f"reading the obstacle ({self.vote.votes['left']} left / {self.vote.votes['right']} right arrow frames)"
        return core.steer, 0.0, 0.0

    def _decide_side(self, now):
        """Which side to pass on. Today: the arrow on the obstacle, else `bypass_default_side`. (A cone colour, a
        map or a spoken order would be decided here later.)"""
        cfg = self.core.cfg
        arrow = self.vote.decision()
        default = -1 if cfg["bypass_default_side"] == "left" else 1
        if arrow:
            self.side, self.side_source = (-1 if arrow == "left" else 1), "arrow"
            self._say(f"Arrow on the obstacle points {arrow.upper()}: passing on the {arrow}.")
        else:
            self.side, self.side_source = default, "default"
            seen = "no arrow found on it" if cfg["bypass_arrow_scan"] else "arrow reading is off"
            self._say(f"Obstacle: {seen}, passing on the {'left' if default < 0 else 'right'} (default).")
        self._emit("side_decided", side={1: "right", -1: "left"}[self.side], source=self.side_source,
                   votes=self.vote.as_dict())
        return self._plan_swing(now)

    def _plan_swing(self, now):
        cfg, o = self.core.cfg, self.obs
        margin = float(cfg["bypass_margin_cm"]) / 100.0
        edge = self.side * o["x"] + o["half_w"]              # the obstacle's edge on the passing side
        self.lane = max(edge + CAR_HALF_W + margin + TRAILER_M, 0.20)
        # where the car is now in the line frame (it stopped on the tape, more or less)
        cy, cz = to_frame([self._odo().pose[:2]], self.frame)[0]
        gap = o["gap"] - cz
        # (while swinging out the rear is dragged behind the front and only reaches the lane half a metre later:
        # half the lane's clearance is accepted for it, or the car would have to back up 40 cm for every box)
        P, rev, deg = swing_path(self.lane, edge, gap, turn_radius_m(cfg, boost=1.0, margin=1.3),
                                 float(cfg["bypass_reverse_max_cm"]) / 100.0, clear_m=max(0.6 * margin, 0.03),
                                 depth_m=float(cfg["bypass_depth_cm"]) / 100.0,
                                 wheelbase_m=max(float(cfg["wheelbase_cm"]) / 100.0, 0.05))
        if rev is None:
            # no blind attempt: the car would touch the obstacle's corner
            self._say(f"Not enough room to go around this obstacle (about {200 * o['half_w']:.0f} cm wide, "
                      f"{gap * 100:.0f} cm ahead; backing up is limited to {cfg['bypass_reverse_max_cm']} cm): "
                      f"waiting for it to go.", "warn", "recover_alert")
            self._emit("no_room", gap_cm=round(100 * gap), width_cm=round(200 * o["half_w"]))
            self._retry_after = now + 10.0
            core = self.core
            core.blocked = True                              # (wait as before; the sensor is asked again regularly)
            core._obst_memo, core._checked_until = (now, core.models.map.odo.distance, gap), now + 3.0
            self._finish("no room", ok=False)
            return self.core.steer, 0.0, 0.0
        depth = float(cfg["bypass_depth_cm"]) / 100.0
        self.z_merge = o["gap"] + depth
        lane_end = self.z_merge + float(cfg["bypass_search_max_cm"]) / 100.0 + 0.3
        zs = np.arange(P[-1, 1] + 0.02, max(lane_end, P[-1, 1] + 0.5), 0.02)
        Y = np.concatenate([P[:, 0], np.full(len(zs), self.lane)])
        Z = np.concatenate([P[:, 1] + cz, zs + cz])
        self.path = to_world(np.stack([self.side * Y, Z], 1), self.frame)
        self._emit("swing_planned", lane_cm=round(100 * self.lane), reverse_cm=round(100 * rev), swing_deg=round(deg),
                   gap_cm=round(100 * gap), obstacle_width_cm=round(200 * o["half_w"]))
        self._rev_need, self._rev_from, self._beeped = rev, None, False
        if rev > 0.005:
            self._go("reverse", now)
        else:
            self._go("swing", now)
        return self.core.steer, 0.0, 0.0

    def _ph_reverse(self, now, dt):
        """Straight back, after the truck beep, to make room for the swing."""
        self._look_ahead(self._line_pitch() * 0.5)
        self.note = f"backing up {self._rev_need * 100:.0f} cm to make room"
        if not self._beeped:
            self._beeped = True
            self._say(f"Too close to swing out: backing up {self._rev_need * 100:.0f} cm.", "warn", "reverse_beep")
        if now - self.phase_t0 < 0.7:                          # the beep comes BEFORE any movement backwards
            return 0.0, 0.0, 0.0
        z = to_frame([self._odo().pose[:2]], self.frame)[0][1]
        if self._rev_from is None:
            self._rev_from = z
        if self._rev_from - z >= self._rev_need - 0.03 or now - self.phase_t0 > 6.0:
            self._go("settle", now)
            return 0.0, 0.0, 0.0
        return 0.0, -min(self._speed(), 0.12), 0.0

    def _ph_settle(self, now, dt):
        """At rest before driving forward again (turning the wheels while still rolling back would send the car,
        and its dead reckoning, the wrong way)."""
        still = abs(self.core.speed) < 0.5 and not self.core.vodo.moving_at(now)
        if (still and now - self.phase_t0 > 0.4) or now - self.phase_t0 > 1.5:
            self._go("swing", now)
        return 0.0, 0.0, 0.0

    def _ph_swing(self, now, dt):
        """Out to the lane and along it: pure pursuit of the planned path, the head on the look-out, until the tape
        is seen again beyond the obstacle."""
        cfg = self.core.cfg
        steer, _, i, off, heading, _ = self._pursue(self.path, SWING_LOOK_M)
        cy, cz = to_frame([self._odo().pose[:2]], self.frame)[0]
        rel = math.degrees(self._odo().pose[2] - self.frame[2])        # heading relative to the tape
        out = abs(self.side * cy) < 0.6 * self.lane or abs(rel) > 20.0   # still swinging out
        if out and not self._returning:
            self._look_ahead()
            self.note = f"swinging out to the {'left' if self.side < 0 else 'right'}"
        else:
            # along the obstacle: towards the tape most of the time, straight ahead every now and then
            if (now - self.phase_t0) % 1.9 < 1.35:
                ahead = to_frame(to_world([(0.0, max(cz + 0.35, self.z_merge + 0.10))], self.frame), self._odo().pose)[0]
                self._aim_at(float(ahead[0]), float(ahead[1]))
            else:
                self._look_ahead()
            self.note = "passing the obstacle, looking for the tape"
            # (the REAR must be past the obstacle before the car turns in: it cuts the corner)
            wheelbase = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
            past = cz >= self.z_merge + 0.10 and self._way_back_clear()
            rear_past = cz >= self.z_merge + wheelbase + TAIL_M + 0.03
            if past and not self._returning:
                # The tape is only seen from about 40 cm: do not stay out in the lane (dead reckoning drifts there),
                # come back at a shallow angle towards where the tape was, then along it. If the tape is there it
                # comes into view on the way and the car merges onto it by sight.
                self._returning = True
                y0 = abs(cy)
                run = y0 / math.tan(math.radians(RETURN_DEG))
                zs = np.arange(0.0, run + float(cfg["bypass_search_max_cm"]) / 100.0, 0.02)
                ys = np.maximum(y0 - zs * math.tan(math.radians(RETURN_DEG)), 0.0)
                self.path = to_world(np.stack([math.copysign(1.0, cy) * ys, cz + zs], 1), self.frame)
                self._z_axis = cz + run
                self._emit("returning", from_cm=round(100 * y0))
            if self._fresh is not None:
                self._collect(self._detections(self._fresh), self._beyond_obstacle)
            best = [c for c in self.seen if c["hits"] >= 2]
            if best and past and rear_past:
                c = max(best, key=lambda c: c["len"])
                u = np.array([math.sin(self.frame[2]), math.cos(self.frame[2])])
                self._say("Tape found again beyond the obstacle: going back onto it.", sfx="recovered")
                self._lock(c, now, direction=u)
                return steer, self._guard(now, self._speed()), self._vector(steer)
            limit = float(cfg["bypass_search_max_cm"]) / 100.0
            if (self._returning and cz > self._z_axis + 0.35) or cz > self.z_merge + limit:
                self._say("No tape seen beyond the obstacle: stopping to look around.", "warn", "recover_stop")
                u = np.array([math.sin(self.frame[2]), math.cos(self.frame[2])])
                self.start_join(now, turn_dir=-self.side, why="bypass lost the tape", prefer=u)
                return 0.0, 0.0, 0.0
        return steer, self._guard(now, self._speed(), known_ok=out and not self._returning), self._vector(steer)

    def _beyond_obstacle(self, d):
        """Only the tape BEYOND the obstacle, near where the old tape pointed, counts for the way back."""
        F = to_frame(d["w"], self.frame)
        keep = F[:, 1] >= self.z_merge
        if int(keep.sum()) < 6:                              # less than ~12 cm beyond it
            return None
        F = F[keep]
        x = self.side * float(F[np.argmin(F[:, 1]), 0])        # + = on the passing side of the old tape
        car = self.side * float(to_frame([self._odo().pose[:2]], self.frame)[0][0])
        if x < -0.45 or x > max(car - 0.10, 0.10):              # (a "tape" right beside the car's lane is not it)
            return None
        W = to_world(F[np.argsort(F[:, 1])], self.frame)
        return dict(d, w=W, len=_length(W))

    def _way_back_clear(self):
        """No obstacle seen lately between the car and the place where it will meet the tape."""
        pose = self._odo().pose
        for t, x, z, hw in self._obst:
            if self._now - t > 2.5:
                continue
            c = to_frame([(x, z)], pose)[0]
            f = to_frame([(x, z)], self.frame)[0]
            if f[1] > self.z_merge - 0.02 and 0.0 < c[1] < 0.45 and abs(f[0]) < self.lane and \
                    self.side * f[0] > -(hw + CAR_HALF_W):
                return False
        return True

    # ================================================================================================ JOIN
    def _look_plan(self):
        low = self._line_pitch()
        return [None, (-35.0, 14.0), (-65.0, 14.0), (35.0, 14.0), (65.0, 14.0)] if low > 16.0 else \
               [None, (-35.0, low), (-65.0, low), (35.0, low), (65.0, low)]

    def _start_look(self, now):
        self.seen = []
        self._look_i = 0
        self._go("look", now)

    def _ph_look(self, now, dt):
        """Car still, the head looks ahead, left and right: every tape-like line is noted where it lies on the floor."""
        plan = self._look_plan()
        k = int((now - self.phase_t0) / LOOK_HOLD_S)
        if abs(self.core.speed) > 1.0:
            self.phase_t0 = now                               # still rolling: wait
            return self.core.steer, 0.0, 0.0
        if self._fresh is not None and now - self.phase_t0 - k * LOOK_HOLD_S >= LOOK_SETTLE_S:
            self._collect(self._detections(self._fresh))
        strong = [c for c in self.seen if c["hits"] >= 3 and c["len"] >= 0.30]
        if k >= len(plan) or strong:
            cands = strong or [c for c in self.seen if c["hits"] >= 2]
            if cands:
                pos = np.asarray(self._odo().pose[:2])
                c = max(cands, key=lambda c: c["len"] + 0.05 * c["hits"] - 0.4 * float(_dist([pos], c["w"])[0]))
                d = float(_dist([pos], c["w"])[0])
                self._say(f"Tape seen {d * 100:.0f} cm away: driving to it.")
                self._lock(c, now, direction=self.prefer_dir)
                return 0.0, 0.0, 0.0
            if self._turned >= TURN_MAX_DEG:
                self._fail("No tape found within about a metre of the car: put it nearer to the line.")
                return 0.0, 0.0, 0.0
            if self.after_bypass:
                # (no blind turning right behind an obstacle)
                self._fail("The tape was not found again after the obstacle: stopped. Put the car back on the line.")
                return 0.0, 0.0, 0.0
            self._turn_from = self._odo().pose[2]
            self._say("No tape in sight: turning to look elsewhere." if self._turned < 355.0 else
                      "No tape in sight: making a wider round.")
            self._go("turn", now)
            return 0.0, 0.0, 0.0
        self.head = plan[k]
        self.note = f"looking around ({k + 1}/{len(plan)})"
        return self.core.steer, 0.0, 0.0

    def _ph_turn(self, now, dt):
        """A tight forward arc (inner wheel almost stopped) to face another way, looking where the car goes."""
        self._look_ahead()
        done = abs(math.degrees(self._odo().pose[2] - self._turn_from))
        self.note = f"turning to look elsewhere ({done:.0f} deg)"
        if done >= TURN_STEP_DEG or now - self.phase_t0 > 25.0:
            self._turned += done
            self._start_look(now)
            return 0.0, 0.0, 0.0
        v = self._guard(now, min(self._speed(), 0.14)) if now - self.phase_t0 > 0.6 else 0.0
        # first round as tight as the car can (inner wheel almost stopped); then wider rounds: a spiral outwards,
        # because a tape further than ~40 cm away cannot be seen from where the car stands
        rounds = int(self._turned // 355.0)
        if rounds == 0:
            return float(self._turn_dir), v, 1.0
        return self._turn_dir * (0.6 if rounds == 1 else 0.4), v, 0.0

    # ================================================================================================ BOTH: onto the tape
    def _ph_approach(self, now, dt):
        """One smooth curve onto the tape (pure pursuit, the look-ahead longer when the tape is further away), then
        the hand-over to the following model once the car is on it and along it."""
        core = self.core
        odo = self._odo()
        if self._fresh is not None:
            dets = self._detections(self._fresh)
            pose_f = odo.pose_at(self._fresh.ts)
            if not self.verified:
                # Tape or a reflection on the glossy floor? Seen from the car, tape comes nearer exactly as fast as
                # the car closes in on it; a reflection keeps its place in the picture (on the floor it backs away).
                # Compared in the CAR frame (what the camera measures), so the dead reckoning only has to tell how
                # far the car came, not where things are.
                ref_w, ref_c = _extend(self.anchor, 0.3, 0.3), _extend(self.anchor_c, 0.3, 0.3)
                best, best_m = None, 0.10
                for d in dets:
                    C = to_frame(d["w"], pose_f)
                    m = min(float(np.median(_dist(d["w"], ref_w))), float(np.median(_dist(C, ref_c))))
                    if m < best_m:
                        best, best_m = C, m
                came = self.e0 - float(_dist([odo.pose[:2]], _extend(self.anchor, 0.5, 0.5))[0])
                if best is not None:
                    self.match_dist = odo.distance
                    nearer = self.e0_seen - float(_dist([(0.0, 0.0)], _extend(best, 0.5, 0.5))[0])
                    if came >= PARALLAX_M:
                        if nearer >= 0.5 * came:
                            self.moved_n = 0
                            self.verified = True
                            self._emit("line_verified", came_cm=round(100 * came), nearer_cm=round(100 * nearer))
                        elif nearer <= 0.3 * came:
                            self.moved_n += 1
                if self.moved_n >= 2:
                    return self._drop_phantom(now)
            if self.verified:
                ref = _extend(self.line, 0.3, 0.3)
                best = min(dets, key=lambda d: float(np.median(_dist(d["w"], ref))), default=None)
                # (a wide gate: while the car turns onto the tape its dead reckoning can be 10 cm off; the newest
                # view replaces the remembered tape, so that error does not build up)
                if best is not None and float(np.median(_dist(best["w"], ref))) < 0.12:
                    self.match_dist = odo.distance
                    self.line = self._merge(self.line, best["w"])
        path = _extend(self.line, 0.30, 0.5)                   # (the camera does not see the tape under the car)
        Pc0 = to_frame(self.line, odo.pose)
        e = float(np.hypot(Pc0[:, 0], Pc0[:, 1]).min())
        look = max(LOOK_MIN_M, min(LOOK_MAX_M, LOOK_MIN_M + LOOK_GAIN * e))
        steer, (tx, tz), i, off, heading, Pc = self._pursue(path, look)
        # on the tape: the car frame's origin (front axle, under the lens) less than 3 cm from it, and along it
        on_line = float(np.hypot(Pc[:, 0], Pc[:, 1]).min()) < JOINED_OFFSET_M and abs(heading) < JOINED_ANGLE_DEG
        # the tape ended under the car (nothing seen for 10 cm): the following model decides what that means
        at_end = (self.verified and i >= len(path) - 26 - 3 and abs(off) < 2 * JOINED_OFFSET_M
                  and odo.distance - self.match_dist > 0.10)                 # (26 points = the 0.5 m added)
        if i >= len(path) - 2 and not at_end:                # ran past everything we knew of it, still beside it
            return self._lost_sight(now, "Lost sight of the tape on the way to it")
        # the head: at the place where the car will meet the tape; straight ahead now and then when it looks far aside
        if self.head is not None and abs(self.head[0]) > 25.0 and (now - self.phase_t0) % 2.4 > 1.9:
            self._look_ahead()
        else:
            self._aim_at(tx, tz)
        self.note = f"driving onto the tape ({e * 100:.0f} cm away)"
        if (on_line and self.verified) or at_end:
            if self._joined_since is None:
                self._joined_since = now
            self.head = None                                  # line view for the following model
            if now - self._joined_since >= JOINED_HOLD_S:
                if self._handover_t0 is None:
                    self._handover_t0 = now
                # the hand-over is decided by what the camera sees NOW (no dead reckoning in it): a usable tape
                # under the car, along the car
                r = core.vision.result
                seen = (core.line_usable and r.metric and abs(r.offset_m) <= 0.05 and abs(r.heading_deg) <= 12.0
                        and odo.distance - self.match_dist <= 0.06)          # ... and it is the tape we came for
                if seen or at_end:
                    self._hand_over(now)
                    return steer, 0.0, 0.0
                if now - self._handover_t0 > HANDOVER_WAIT_S:
                    return self._lost_sight(now, "The tape is not where the car expected it")
        else:
            self._joined_since = self._handover_t0 = None
            if odo.distance - self.match_dist > LOST_SIGHT_M:
                return self._lost_sight(now, "Lost sight of the tape on the way to it")
        v = self._speed() * (0.75 if abs(steer) > 0.7 else 1.0)
        return steer, self._guard(now, v), self._vector(steer)

    def _lost_sight(self, now, why):
        """Driving on by dead reckoning alone would end beside the tape: stop and look around again."""
        self._say(f"{why}: looking around again.", "warn")
        self._emit("line_lost", why=why)
        prefer, turn = self.prefer_dir, self._turn_dir
        if self.kind == "bypass":
            prefer, turn = np.array([math.sin(self.frame[2]), math.cos(self.frame[2])]), -self.side
        self.start_join(now, turn_dir=turn, why="lost on the way", prefer=prefer)
        return 0.0, 0.0, 0.0

    def _drop_phantom(self, now):
        """The "tape" we were driving to backed away as we came nearer: a reflection. Forget it, look again."""
        off = self.anchor.mean(0) - np.asarray(self._odo().pose[:2])
        self.phantoms.append(off)
        self._say("That was a reflection (it kept its distance as the car came nearer), not the tape: looking again.", "warn")
        self._emit("phantom_dropped")
        self.line = self.anchor = None
        if self.kind == "bypass" and self.path is not None:
            self.seen = []
            self._go("swing", now)                           # back to the lane beside the obstacle
        else:
            self._start_look(now)
        return 0.0, 0.0, 0.0

    @staticmethod
    def _merge(old, new):
        """The newest view of the tape (nearest the truth: no odometry drift), plus what the old one knew beyond it."""
        new = np.asarray(new, np.float64)
        if float(np.dot(new[-1] - new[0], old[-1] - old[0])) < 0:
            new = new[::-1]
        k = min(len(new) - 1, 5)
        t = new[-1] - new[-1 - k]
        t = t / (np.hypot(*t) or 1.0)
        tail = old[(old - new[-1]) @ t > 0.02]
        return np.concatenate([new, tail]) if len(tail) else new.copy()

    def _hand_over(self, now):
        core = self.core
        kind = self.kind
        self._say("On the tape again: the autopilot follows it." if kind == "bypass" else
                  "On the tape: the autopilot follows it.", sfx="recovered")
        self._finish("joined", ok=True)
        core.pilot.reset()
        core.ctrl.reset()
        core.blocked, core._clear_since = False, None
        core.pilot.v_limit = None

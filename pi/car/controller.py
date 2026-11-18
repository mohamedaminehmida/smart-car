"""Autopilot steering: PID + heading feed-forward, filtered and rate-limited.

Convention everywhere: steer is -1 (full left) .. +1 (full right), a fraction of
the configured maximum steering angle. A line to the right of centre gives a
positive error and therefore a right turn.

Anti-overshoot measures, in order of importance:
  * derivative term on the (filtered) error damps the approach to the line,
  * the line heading and a look-ahead point let it start turning before the error grows,
  * gains drop and speed falls as the wheel turns / speed rises,
  * the command is smoothed and the steering rate is limited, matching the servo.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np



def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def line_length(res):
    """Length of the measured line (m): along the traced tape when there is one (it may run sideways after a
    corner), else its extent in depth."""
    path = getattr(res, "path_m", None)
    if path is not None and len(path) >= 2:
        p = np.asarray(path, np.float64)
        return float(np.hypot(*np.diff(p, axis=0).T).sum())
    return float(res.z_span[1] - res.z_span[0])


@dataclass
class AutoOutput:
    steer: float
    speed: float      # percent, forward only
    state: str        # follow | search | lost | end
    stop: bool = False
    plan: dict = field(default_factory=dict)   # what the planner decided (for the UI)
    vector: float = 0.0   # [T] extra rear-wheel torque vectoring 0..1 (sharp-corner manoeuvre, drive.vector_torque)


class SteeringController:
    def __init__(self):
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_err = None
        self.d_filt = 0.0
        self.target = 0.0
        self.steer = 0.0
        self.last_id = None
        self.prev_ts = None
        self.last_sign = 0
        self.lost_since = None
        self.last_speed = 0.0
        self.heading_norm = 0.0

    def update(self, res, cfg, now, dt, nitro=False):
        """Called every control tick; the PID only advances on a new vision frame."""
        base = 100.0 if nitro else float(cfg["auto_speed"])
        if res is not None and res.frame_id != self.last_id:
            self.last_id = res.frame_id
            fdt = clamp(res.ts - self.prev_ts, 0.01, 0.2) if self.prev_ts else 0.05
            self.prev_ts = res.ts
            if res.found:
                self._on_line(res, cfg, fdt)
            elif self.lost_since is None:
                self.lost_since = now
        if res is None or (not res.found and self.lost_since is None):
            self.lost_since = self.lost_since or now

        state = "follow"
        speed = base
        if self.lost_since is not None and (res is None or not res.found):
            lost_for = now - self.lost_since
            if lost_for > float(cfg["lost_stop_s"]):
                return AutoOutput(0.0, 0.0, "lost", stop=True)
            state = "search"
            sign = self.last_sign or 1
            self.target = sign * (0.7 if lost_for > float(cfg["lost_search_s"]) else max(abs(self.target), 0.4))
            speed = float(cfg["min_drive"])
        else:
            ratio = 1.0 - float(cfg["turn_slowdown"]) * (abs(self.steer) + 0.25 * abs(self.heading_norm))
            speed = base * max(float(cfg["min_speed_ratio"]), ratio)

        # Servo-rate limited output, every tick.
        max_step = float(cfg["steer_slew"]) * dt
        self.steer += clamp(self.target - self.steer, -max_step, max_step)
        self.last_speed = speed
        return AutoOutput(self.steer, speed, state)

    def _on_line(self, res, cfg, fdt):
        self.lost_since = None
        err = res.err
        deriv = 0.0 if self.prev_err is None else (err - self.prev_err) / fdt
        self.prev_err = err
        self.d_filt = 0.6 * self.d_filt + 0.4 * deriv
        if abs(err) < 0.5:
            self.integral = clamp(self.integral + err * fdt, -0.5, 0.5)
        else:
            self.integral *= 0.9  # no wind-up while far from the line
        # Differential steering: the sideways effect of one unit of steering grows with speed
        # squared, so every gain is divided down as the car goes faster.
        v = self.last_speed / 100.0
        comp = 1.0 / (1.0 + float(cfg["gain_speed_comp"]) * v * v)
        self.heading_norm = clamp(res.heading_deg / 45.0, -1.0, 1.0)
        raw = comp * (float(cfg["kp"]) * err + float(cfg["ki"]) * self.integral
                      + float(cfg["kd"]) * self.d_filt + float(cfg["kh"]) * self.heading_norm)
        raw = clamp(raw, -1.0, 1.0)
        a = float(cfg["steer_smooth"])
        self.target = a * raw + (1.0 - a) * self.target
        if abs(err) > 0.08:
            self.last_sign = 1 if err > 0 else -1


class PathFollower:
    """Autopilot for the metric line detector (cm and degrees in, steering and speed out).

    Per control tick:
      1. Latency compensation. The path was measured in the car frame at capture time. The car has
         moved since (camera + processing + control delay), so its motion is dead-reckoned from the
         wheel speeds it really ran, and the path is moved into the car's current frame.
      2. Pure pursuit. A look-ahead point is picked on that path (look-ahead grows with speed, and is
         cut short by how much line is visible), and the circle through the car and that point gives the
         curvature to drive. There are no gains to tune: only how far ahead to look.
      3. Curvature -> steering. The wheel mix (drive.mix_differential) gives a known curvature per unit of
         steering at each speed, so the curvature is converted with the exact inverse of it.
      4. Speed planning. Slower in curves (sideways acceleration limit), never faster than the car can
         stop within the visible line, slower near junctions, and a stop at the end of the line.

    November 2026 (pillar 1 going further, Aymen KHECHINE):
      * the line can be a traced polyline (tape detector, TrackResult.path_m) instead of a polynomial X(Z), so a
        sharp corner whose second leg runs sideways is followed, not taken for the end of the line;
      * holes in the tape are bridged by the detector (TrackResult.gaps_m); the end of the line is only accepted
        when the tape stops INSIDE the picture (end_in_view), never when it just leaves the picture;
      * speed plan over the whole visible path: at every point ahead the curvature gives a speed limit, and the car
        slows down early enough to reach it with `auto_decel` (it brakes BEFORE the bend, not in it); it then
        speeds up gently (`auto_accel`), and goes slower when the detection is unsure or the car is off the line;
      * an external speed limit (distance sensor / obstacle, set by core) is applied the same way.
    """

    BRAKE_DECEL = 1.0   # m/s2 used to bound speed by the visible line length
    MIN_LOOK = 0.10     # m, never aim closer than this (wheel-speed steering)
    MIN_LOOK_SERVO = 0.20   # m beyond the front axle (steering servo)
    GATE_BASE = 0.08    # m: a new detection may differ this much from the predicted line ...
    GATE_PER_S = 0.30   # ... plus this much per second since the last accepted one
    REJECTS_BEFORE_RELOCK = 4
    EXTEND = 0.30           # m: a line leaving the picture is assumed to go on this far (aiming only)
    MIN_FIRST_LOCK = 0.18   # m of line that must be seen to start following
    MIN_RELOCK = 0.25       # m of line needed to take over after the detection jumped
    MIN_STUB = 0.05         # m: a shorter piece, accepted only where the remembered line goes (corners)
    CONF_FLOOR = 0.65       # speed factor at the lowest accepted detection confidence (the safety knob moves it)
    MEMORY_FACTOR = 0.7     # speed factor while driving from memory (the safety knob moves it)

    def __init__(self):
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=250)   # (t_end, dt, v m/s, omega rad/s) of what the wheels did
        self.path = None                # (coef, (z_lo, z_hi), capture time)
        self.last_id = None
        self.steer = 0.0
        self.target_steer = 0.0
        self.lost_since = None
        self.last_sign = 0
        self.end_frames = 0
        self.t_junction = 99.0
        self.v_now = 0.0
        self.rejects = 0
        self.shift = 0.0
        self.pose = (0.0, 0.0, 0.0)       # odometry pose of the turning point since the autopilot started
        self.poses = deque(maxlen=400)    # (time, x, z, heading) after each tick
        self.trail = []                   # line already seen, in odometry coordinates, ordered near -> far
        self.leaves_view = False          # the last accepted line continued out of the picture
        self.v_plan = None                # m/s, the smoothed speed the planner asks for (None: not driving yet)
        self.v_limit = None               # m/s, external limit (obstacle ahead), set by core; None = none
        self.limit_reason = ""
        self.conf_f = 1.0                 # smoothed detection confidence factor

    # -- dead reckoning ------------------------------------------------------------------
    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        """Record what the car did during the last tick: wheel percent (+ = forward) and the steering used."""
        vmax = float(cfg["car_speed_mps"])
        self.v_now = (left_pct + right_pct) / 200.0 * vmax
        if cfg["steer_mode"] == "servo":
            # bicycle model about the rear wheel: yaw rate = v tan(delta) / wheelbase
            delta = steer * math.radians(float(cfg["steer_max_deg"]))
            omega = self.v_now * math.tan(delta) / self._wheelbase(cfg)
        else:
            track = float(cfg["track_width_cm"]) / 100.0
            omega = (left_pct - right_pct) / 100.0 * vmax / track   # + = turning right
        self.hist.append((now, dt, self.v_now, omega))
        x, z, th = self.pose
        mid = th + omega * dt / 2.0
        self.pose = (x + self.v_now * dt * math.sin(mid), z + self.v_now * dt * math.cos(mid), th + omega * dt)
        self.poses.append((now,) + self.pose)

    def _pose_at(self, t):
        """Odometry pose at time t (linear interpolation between ticks)."""
        prev, prev_t = self.pose, None
        for te, x, z, th in self.poses:
            if te >= t:
                if prev_t is None:
                    return (x, z, th)
                f = (t - prev_t) / max(te - prev_t, 1e-6)
                return tuple(p + f * (q - p) for p, q in zip(prev, (x, z, th)))
            prev, prev_t = (x, z, th), te
        return prev

    @staticmethod
    def _to_world(points, pose):
        px, pz, th = pose
        s, c = math.sin(th), math.cos(th)
        return [(px + x * c + z * s, pz - x * s + z * c) for x, z in points]

    @staticmethod
    def _line_points(res):
        """The measured line, ordered from the car outwards, in the camera frame at capture time (X right, Z ahead).
        The traced polyline when the detector gives one (it can turn a corner), else samples of the polynomial."""
        path = getattr(res, "path_m", None)
        if path is not None and len(path) >= 3:
            return np.asarray(path, np.float64)
        zs = np.linspace(res.z_span[0], res.z_span[1], 24)
        return np.stack([np.polyval(res.coef, zs), zs], 1)

    def _add_to_trail(self, res):
        """Remember the measured line. Old memory the new measurement covers is replaced; what lies
        nearer than the camera can see (the blind zone under the car) is kept."""
        pose_ts = self._pose_at(res.ts)
        pts = self._line_points(res)
        start = float(pts[0, 1]) + self.shift
        seen_from_capture = self._to_current_frame(self.trail, *pose_ts)
        keep = [w for w, c in zip(self.trail, seen_from_capture) if c[1] < start - 0.01]
        new = self._to_world([(float(x), float(z) + self.shift) for x, z in pts], pose_ts)
        self.trail = keep + new
        now_frame = self._to_current_frame(self.trail, *self.pose)
        self.trail = [w for w, c in zip(self.trail, now_frame) if c[1] > -0.25]   # far behind: forget

    @staticmethod
    def _wheelbase(cfg):
        return max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)

    def _sample(self, pts):
        """Points (X, Z) of a measured line, in the pilot's reference frame.

        The camera sits on the steering axle. With a steering servo the car turns about its REAR wheel, so
        everything is expressed relative to that point (shift = wheelbase). With wheel-speed steering the
        car turns about the camera and the shift is 0.
        The near part is outside the view: the line is extended 15 cm back along its first piece (short, safe)."""
        pts = np.asarray(pts, np.float64)
        far = next((q for q in pts[1:] if math.hypot(*(q - pts[0])) >= 0.05), pts[-1])
        d = far - pts[0]
        n = math.hypot(*d)
        d = d / n if n > 1e-6 else np.array([0.0, 1.0])
        back = [pts[0] - d * t for t in (0.15, 0.10, 0.05)]
        full = np.vstack([back, pts])
        return [(float(x), float(z) + self.shift) for x, z in full]

    def _motion_since(self, t0):
        """Car displacement (X right, Z forward, heading + = right) since time t0."""
        x = z = th = 0.0
        for t_end, dt, v, om in self.hist:
            a = max(t_end - dt, t0)
            d = t_end - a
            if d <= 0:
                continue
            mid = th + om * d / 2.0
            x += v * d * math.sin(mid)
            z += v * d * math.cos(mid)
            th += om * d
        return x, z, th

    @staticmethod
    def _to_current_frame(points, x, z, th):
        s, c = math.sin(th), math.cos(th)
        return [((X - x) * c - (Z - z) * s, (X - x) * s + (Z - z) * c) for X, Z in points]

    # -- one tick --------------------------------------------------------------------------
    def update(self, res, cfg, now, dt, nitro=False):
        self.shift = self._wheelbase(cfg) if cfg["steer_mode"] == "servo" else 0.0
        min_conf = float(cfg["min_conf"])
        seen = (res is not None and res.metric and res.found and res.coef is not None and res.conf >= min_conf)
        length = line_length(res) if seen else 0.0
        good = seen and length >= float(cfg["min_line_cm"]) / 100.0
        new_frame = res is not None and res.frame_id != self.last_id
        if new_frame:
            self.last_id = res.frame_id
            # In a sharp corner only a short stub of the next leg may be in view: shorter than a trustworthy line,
            # but accepted when it lies exactly where the remembered line goes.
            stub = (seen and not good and length >= self.MIN_STUB and self.path is not None
                    and self._plausible(res, need_overlap=True))
            if stub or (good and self._plausible(res)):
                self.path = (self._line_points(res), res.z_span, res.ts, res.coef)
                self.leaves_view = getattr(res, "end_in_view", None) is False
                self._add_to_trail(res)
                self.lost_since = None
                self.rejects = 0
                if res.junction_m is not None:
                    self.t_junction = 0.0
                if self._line_ends_here(res, cfg):
                    self.end_frames += 1
                else:
                    self.end_frames = 0
            elif good:
                self.rejects += 1           # a detection that jumps: keep driving on the old path for now
            elif self.lost_since is None:
                self.lost_since = now
        if res is None and self.lost_since is None:
            self.lost_since = now
        self.t_junction += dt

        if self.end_frames >= 5:
            return AutoOutput(0.0, 0.0, "end", stop=True)
        if self.path is None and self.lost_since is None:
            self.lost_since = now           # something was seen but never accepted as the line: nothing to follow
        if self.lost_since is not None:
            # Line out of view (e.g. leaving the camera field in a bend): keep following the remembered line
            # for a moment instead of turning blindly.
            if self.path is not None and now - self.lost_since <= float(cfg["lost_stop_s"]):
                out = self._follow(res, cfg, now, dt, nitro, memory_only=True)
                if out is not None:
                    return out
            return self._search(cfg, now, dt)
        return self._follow(res, cfg, now, dt, nitro)

    def _motion_between(self, t0, t1):
        x = z = th = 0.0
        for t_end, dt, v, om in self.hist:
            a, b = max(t_end - dt, t0), min(t_end, t1)
            d = b - a
            if d <= 0:
                continue
            mid = th + om * d / 2.0
            x += v * d * math.sin(mid)
            z += v * d * math.cos(mid)
            th += om * d
        return x, z, th

    @staticmethod
    def _path_length(pts):
        pts = np.asarray(pts, np.float64)
        return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) >= 2 else 0.0

    def _plausible(self, res, need_overlap=False):
        """Reject a detection that does not agree with where the line should be.

        The line we were following is moved to the new frame's pose with the wheel odometry; the new
        measurement has to land close to it. A small bright reflection that looks like a line segment
        does not. After a few rejections a new lock is accepted only if it is a long line (a short blob
        must never take over), so the car searches or stops instead of following a ghost."""
        new = self._line_points(res)
        length = max(res.z_span[1] - res.z_span[0], self._path_length(new))
        if self.path is None:
            return length >= self.MIN_FIRST_LOCK and not need_overlap
        pts0, _, ts0, _ = self.path
        age = res.ts - ts0
        if age > 0.6:
            return length >= self.MIN_FIRST_LOCK and not need_overlap
        old = np.array(self._to_current_frame(self._sample(pts0), *self._motion_between(ts0, res.ts)))
        old = _resample(old, 0.01)
        # compare the near part of the new line (20 .. 45 cm of path) with the old one, where they overlap
        new = np.array(self._sample(new))[3:]
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(new, axis=0).T))]
        probe = new[(s >= 0.05) & (s <= 0.35)]
        devs = []
        for q in probe:
            d = np.hypot(*(old - q).T)
            i = int(np.argmin(d))
            if 0 < i < len(old) - 1:        # its nearest old point is not an end: the two lines overlap here
                devs.append(float(d[i]))
        if len(devs) < 2:
            return not need_overlap         # no overlap with what we knew: cannot judge
        deviation = float(np.median(devs))
        if deviation <= (0.5 if need_overlap else 1.0) * (self.GATE_BASE + self.GATE_PER_S * max(age, 0.0)):
            return True
        if need_overlap:
            return False
        if self.lost_since is not None:     # already driving from memory: the memory is the weaker evidence now
            return self.rejects >= 2 and length >= self.MIN_FIRST_LOCK
        return self.rejects >= self.REJECTS_BEFORE_RELOCK and length >= self.MIN_RELOCK

    def _line_ends_here(self, res, cfg):
        """The line stops in the middle of the view, close ahead, while we are centred on a straight bit.

        Deliberately strict: a line that is merely hidden for a moment (glare, a bend leaving the view)
        must not stop the car, so a curved or off-centre line never counts as ending."""
        end_in_view = getattr(res, "end_in_view", None)
        if end_in_view is not None:
            # Traced tape: the detector knows whether the tape stops inside the picture (and has already jumped
            # the short holes). A tape that turns a corner or leaves the picture is not an end.
            if not end_in_view or self.t_junction <= 1.0:
                return False
            x_end, z_end = (float(v) for v in self._line_points(res)[-1])
            return z_end < float(cfg["end_of_line_cm"]) / 100.0 and abs(x_end) < 0.15
        z_end = res.z_span[1]
        x_end = float(np.polyval(res.coef, z_end))
        return (z_end < float(cfg["end_of_line_cm"]) / 100.0 and abs(x_end) < 0.10
                and abs(res.offset_m) < 0.08 and abs(res.curvature) < 1.0
                and abs(res.heading_deg) < 20 and self.t_junction > 1.0
                and not getattr(res, "turn_ahead", False))    # a corner (zigzag) is not the end

    def _search(self, cfg, now, dt):
        """Line out of view: keep turning towards where it was last seen, slowly, then give up."""
        if self.path is None and self.last_sign == 0 and not self.trail:
            # never saw a line: there is nothing to search towards, and driving blind is dangerous
            if now - self.lost_since > 0.5:
                return AutoOutput(0.0, 0.0, "lost", stop=True)
            return AutoOutput(0.0, 0.0, "search")
        if now - self.lost_since > float(cfg["lost_stop_s"]):
            return AutoOutput(0.0, 0.0, "lost", stop=True)
        if self.last_sign:
            self.target_steer = self.last_sign * max(abs(self.target_steer), 0.4)
        self.v_plan = min(self.v_plan or 0.0, float(cfg["min_drive"]) / 100.0 * float(cfg["car_speed_mps"]))
        return AutoOutput(self._slew(cfg, dt), float(cfg["min_drive"]), "search")

    def _slew(self, cfg, dt):
        step = float(cfg["steer_slew"]) * dt
        self.steer += clamp(self.target_steer - self.steer, -step, step)
        return self.steer

    def _follow(self, res, cfg, now, dt, nitro, memory_only=False):
        line, (z_lo, z_hi), ts, coef = self.path
        vmax = float(cfg["car_speed_mps"])
        # 1. where is the path now? The memory of what was seen (including what is now under the car, in the
        #    camera blind zone) moved by odometry, plus the latest detection extrapolated 15 cm towards the car
        #    where the memory has nothing yet.
        mem = [p for p in self._to_current_frame(self.trail, *self.pose) if p[1] > 0.03]
        det = self._to_current_frame(self._to_world(self._sample(line), self._pose_at(ts)), *self.pose)
        first = mem[0][1] if mem else 9.0
        ahead = mem if memory_only else [p for p in det if 0.03 < p[1] < first - 0.005] + mem
        seen_far = ahead[-1] if ahead else None
        if ahead and self.leaves_view:
            # The tape ran out of the picture (a sharp corner, a bend wider than the view): it goes on that way.
            # Aim along its last direction instead of at the last point seen, so the car keeps turning into the
            # corner until the next leg comes into view. Not used for the speed limit "visible".
            ahead = ahead + _extend(ahead, self.EXTEND)
        pts = ahead
        if memory_only and (len(ahead) < 2 or ahead[-1][1] < 0.12):
            return None                     # the memory is used up
        if not ahead:                       # we have already driven past everything we saw
            self.lost_since = now
            return self._search(cfg, now, dt)

        # 2. pure pursuit towards the look-ahead point. It grows with speed (smooth, tolerant of delay) but
        #    is cut short in tight curves: aiming a distance L ahead on a bend of curvature k makes the car
        #    cut the corner by about k L^2 / 2, so L is limited to keep that under `corner_tol_cm`.
        # curvature all along the detected line, as it lies in front of the car now
        geo = _curvature_profile(np.array([p for p in det if p[1] > 0.0] or det))
        near_k = geo[2][(geo[1] > 0) & (geo[1] <= 0.6)]
        kappa_path = float(np.abs(near_k).max()) if near_k.size else 0.0
        # the smoothed polyline underestimates a bend right at the start of the seen line: also ask the fitted
        # polynomial there (valid over the part of the line that heads away from the car)
        k_poly = self._max_path_curvature(coef, z_lo, min(z_hi, z_lo + 0.25)) if coef is not None else 0.0
        look = clamp(float(cfg["look_min_cm"]) / 100.0 + float(cfg["look_gain_s"]) * max(self.v_now, 0.0),
                     float(cfg["look_min_cm"]) / 100.0, float(cfg["look_max_cm"]) / 100.0)
        look_cut = math.sqrt(2.0 * float(cfg["corner_tol_cm"]) / 100.0 / max(kappa_path, 0.3))
        # With a steering servo the bend must be seen before the front axle reaches it, so aim further ahead.
        look = max(min(look, look_cut), self.MIN_LOOK_SERVO if self.shift else self.MIN_LOOK) + self.shift
        target = next((p for p in ahead if math.hypot(*p) >= look), ahead[-1])
        d2 = max(target[0] ** 2 + target[1] ** 2, 1e-4)
        # Pure pursuit only reacts to where the line IS, so it under-steers in a bend (it aims at a point that
        # is still nearly straight ahead). Adding part of the line's own curvature anticipates the bend.
        kappa_pp = 2.0 * target[0] / d2
        # (a steering servo cannot pivot like wheel-speed steering, so it needs a firmer pursuit to stay on a bend)
        pursuit = float(cfg["pursuit_gain"]) if cfg["steer_mode"] == "servo" else 1.0
        k15 = geo[2][(geo[1] > 0) & (geo[1] <= 0.15)]
        kappa = pursuit * kappa_pp + float(cfg["curv_ff"]) * (float(k15.mean()) if k15.size else 0.0)
        if abs(target[0]) > 0.02:
            self.last_sign = 1 if target[0] > 0 else -1

        # 3. speed plan
        cruise = vmax if nitro else float(cfg["auto_speed"]) / 100.0 * vmax
        v, limit = self._plan_speed(res, cfg, dt, nitro, memory_only, cruise, kappa, geo, ahead, seen_far, k_poly)
        v_pct = clamp(v / vmax * 100.0, float(cfg["min_drive"]), 100.0)

        # 4. curvature -> steering command (-1..1)
        if cfg["steer_mode"] == "servo":
            # bicycle model: tan(delta) = curvature x wheelbase; the command is delta as a fraction of full lock
            delta = math.atan(kappa * self._wheelbase(cfg))
            s_raw = clamp(delta / math.radians(float(cfg["steer_max_deg"])), -1.0, 1.0)
        else:
            # exact inverse of the wheel mix (drive.mix_differential)
            track = float(cfg["track_width_cm"]) / 100.0
            gain = float(cfg["turn_ratio"]) * v_pct + float(cfg["turn_floor"])
            s_raw = clamp(kappa * track * v_pct / (2.0 * max(gain, 1e-3)), -1.0, 1.0)
        a = float(cfg["steer_smooth"])
        alpha = 1.0 if a >= 1.0 else 1.0 - math.exp(-dt / max(0.1 * (1.0 - a) / a, 1e-3))
        self.target_steer += alpha * (s_raw - self.target_steer)
        steer = self._slew(cfg, dt)

        step = max(1, len(pts) // 12)
        plan = {"path": [[round(p[0], 3), round(p[1], 3)] for p in pts[::step]],
                "target": [round(target[0], 3), round(target[1], 3)], "look": round(look, 3),
                "kappa": round(kappa, 2), "v": round(v, 2), "limit": limit,
                "latency": round((now - ts) * 1000), "shift": round(self.shift, 3),
                "gaps": [list(g) for g in getattr(res, "gaps_m", [])] if res is not None and not memory_only else []}
        return AutoOutput(steer, v_pct, "memory" if memory_only else "follow", plan=plan)

    def _plan_speed(self, res, cfg, dt, nitro, memory_only, cruise, kappa, geo, ahead, seen_far, k_poly=0.0):
        """Speed (m/s) and what limits it.

        * Curves AHEAD: each point of the visible line at distance s with curvature k allows v_k = sqrt(a_lat / k);
          to be at v_k when it gets there, the car may go now at most sqrt(v_k^2 + 2 a_dec s). So it slows down
          before a bend instead of in it, and does not slow for a bend that is still far.
        * Visible line: never faster than what stops the car within the line it can see.
        * Unsure detection, car away from the line, junction, driving from memory: slower.
        * External limit (obstacle / distance sensor) from core.
        * Then smoothed: speeds up at `auto_accel` at most; slows down at up to 2 x `auto_decel`."""
        a_lat, a_dec = float(cfg["lat_accel"]), max(float(cfg["auto_decel"]), 0.05)
        s, k = geo[1], np.abs(geo[2])
        ok = s > 0
        cands = {"cruise": cruise}
        if not nitro:
            # the bend the car is entering now (within 20 cm of the front wheels): no time left to brake for it
            near = ok & (s <= max(self.shift, float(s[ok].min()) if ok.any() else 0.0) + 0.25)
            k_now = max(float(k[near].max()) if near.any() else 0.0, k_poly)
            cands["curve"] = math.sqrt(a_lat / max(abs(kappa), k_now, 1e-3))
            if ok.any():
                v_k = np.sqrt(a_lat / np.maximum(k[ok], 1e-3))
                cands["curve ahead"] = float(np.min(np.sqrt(v_k ** 2 + 2.0 * a_dec * s[ok])))
            far = seen_far if seen_far is not None else ahead[-1]
            if not self.leaves_view:        # a line that leaves the picture goes on: only a real end needs a stop
                cands["visible"] = math.sqrt(2.0 * self.BRAKE_DECEL * max(far[1] - self.shift - 0.08, 0.0))
            if self.v_limit is not None:
                cands[self.limit_reason or "obstacle"] = max(float(self.v_limit), 0.0)
        limit = min(cands, key=cands.get)
        v = cands[limit]
        factor, why = 1.0, ""
        if not nitro:
            conf = float(res.conf) if res is not None and not memory_only else 0.5
            if not math.isfinite(conf):     # (a detector glitch must not poison the smoothed factor for good)
                conf = 0.0
            lo = float(cfg["min_conf"])
            target_f = self.CONF_FLOOR + (1.0 - self.CONF_FLOOR) * clamp((conf - lo) / max(0.85 - lo, 1e-3), 0.0, 1.0)
            self.conf_f += 0.3 * (target_f - self.conf_f)
            off = abs(ahead[0][0]) if ahead else 0.0           # how far the line is beside the car, right here
            f_off = clamp(1.0 - (off - 0.04) / 0.20, 0.6, 1.0)
            for f, name in ((self.conf_f, "unsure line"), (f_off, "off the line"),
                            (0.6 if (not memory_only and res.junction_m is not None and res.junction_m < 0.5) else 1.0,
                             "junction"),
                            (self.MEMORY_FACTOR if memory_only else 1.0, "memory")):
                if f < 0.97 and f < factor:
                    why = name
                factor *= f
        if why and limit == "cruise":
            limit = why
        v *= factor
        # smoothing: gentle acceleration, firm but bounded braking (the curve plan already brakes early)
        up = max(float(cfg["auto_accel"]), 0.05) * dt
        down = 2.0 * a_dec * dt
        if self.v_plan is None:             # first plan after (re)starting: core's own ramp takes the car there
            self.v_plan = v
        hard = self.v_limit is not None and v <= float(self.v_limit) + 1e-6 and limit == (self.limit_reason or "obstacle")
        if hard:                            # an obstacle: no smoothing on the way down
            self.v_plan = min(self.v_plan + up, v)
        else:
            self.v_plan = clamp(v, self.v_plan - down, self.v_plan + up)
        if nitro:
            self.v_plan = v
        return self.v_plan, ("nitro" if nitro else limit)

    @staticmethod
    def _signed_curvature(coef, z):
        poly = np.poly1d(coef)
        return float(poly.deriv(2)(z) / (1.0 + poly.deriv(1)(z) ** 2) ** 1.5)

    @staticmethod
    def _max_path_curvature(coef, z0, z1):
        poly = np.poly1d(coef)
        d1, d2 = poly.deriv(), poly.deriv(2)
        zs = np.linspace(z0, max(z1, z0 + 1e-3), 8)
        return float(np.max(np.abs(d2(zs)) / (1.0 + d1(zs) ** 2) ** 1.5))


def _resample(pts, step):
    """Polyline -> points every `step` metres along it."""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return pts
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if s[-1] < step:
        return pts
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def _curvature_profile(pts, step=0.02, smooth=2, span=5):
    """(points, distance from the car along the line, signed curvature 1/m, + = bends right) of a polyline.

    The line is resampled every 2 cm and smoothed (the traced centre points jitter by a few mm), then the
    curvature is the circle through three points 10 cm apart, which keeps the noise around 0.3 /m."""
    P = _resample(pts, step)
    n = len(P)
    if n < 3:
        return P, np.zeros(n), np.zeros(n)
    if n > 2 * smooth:
        k = np.exp(-0.5 * (np.arange(-2 * smooth, 2 * smooth + 1) / smooth) ** 2)
        k /= k.sum()
        pad = np.pad(P, ((2 * smooth, 2 * smooth), (0, 0)), mode="edge")
        P = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(2)], 1)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    # distance from the car: along the line, counted from the point closest to the car
    i0 = int(np.argmin(np.hypot(*P.T)))
    s_car = s - s[i0] + float(np.hypot(*P[i0]))
    # (vectorised, Nov 2026 [C1]: same numbers as the former per-point loop, ~10x faster)
    h = min(span, (n - 1) // 2)
    i = np.arange(n)
    a, b = np.maximum(i - h, 0), np.minimum(i + h, n - 1)
    mid = np.where((a < i) & (i < b), i, (a + b) // 2)
    p0, p1, p2 = P[a], P[mid], P[b]
    u, v = p1 - p0, p2 - p1
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    den = np.hypot(u[:, 0], u[:, 1]) * np.hypot(v[:, 0], v[:, 1]) * np.hypot(*(p2 - p0).T)
    ok = (b - a >= 2) & (den > 1e-9)
    kap = np.where(ok, -2.0 * cross / np.where(ok, den, 1.0), 0.0)   # (X right, Z ahead): a right bend is clockwise
    return P, s_car, kap


def _extend(pts, length, step=0.05):
    """Points continuing a polyline straight on from its end, along its last ~8 cm."""
    end = np.asarray(pts[-1], np.float64)
    back = next((np.asarray(q, np.float64) for q in reversed(pts[:-1])
                 if math.hypot(q[0] - end[0], q[1] - end[1]) >= 0.08), None)
    if back is None:
        return []
    d = (end - back) / math.hypot(*(end - back))
    return [tuple(end + d * t) for t in np.arange(step, length + 1e-9, step)]

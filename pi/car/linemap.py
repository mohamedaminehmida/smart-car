"""Shared line map: where the tape is around the car, built from every detection (autopilot v3, Nov 2026, [C1]).

Why a map: the camera sees a small piece of floor (from ~19 cm to ~70 cm in front of the front axle), with holes,
reflections and frames where the tape is missed. A single detection is a weak, noisy witness; the line does not
move, so every detection of the same piece of tape is another measurement of the SAME thing. The map keeps them:

* Odometry. The car's motion is dead-reckoned from the wheel commands it really ran (as PathFollower always did).
  When the visual odometry ([A], `core.vodo`) measures the speed, the measurement is used instead (the commanded
  wheels are inflated during a start-up kick, and stalled wheels do not move the car), and the ratio measured /
  commanded is learned slowly, so the commands are corrected when the measurement drops out.
* Nodes. The line is an ordered polyline in the odometry ("world") frame, one node every 2 cm, near -> far. Each
  node has a confidence 0..1, the time it was last seen and how many times it was seen.
* Fusion, not replacement. A new detection is compared with the map. Where they overlap, each new point is pulled
  towards the map by the map's confidence (the map's sideways position is averaged with the measurement), and the
  node's confidence grows (1 - (1 - c_map)(1 - c_new)). Far points (less precise) and points in a jumped hole count
  less. What lies behind the detection (the blind zone under the car) is kept; what lies beyond its end is kept
  only if the tape leaves the picture there (it may simply be out of view).
* Outliers. A detection whose median distance to the map exceeds a gate (a few cm, growing with the time since the
  last accepted one) is rejected: a reflection that looks like a line lands somewhere else. After several rejections
  in a row a long line may take over (the map was wrong). The tail of an accepted detection that wanders away from
  the map (the tracer jumped onto a reflection at the far end) is cut off.
* Forgetting. Confidence decays slowly with time (`forget_s` of the safety profile); nodes far behind the car are
  dropped.
* Prediction. Beyond the last node, when the tape leaves the picture, the line is continued along its last
  direction and curvature (the curvature fading out, at most ~100 deg of turn): marked as predicted, it tells the
  pilots and the gaze controller ([C2]) where the line most likely goes.

Frames: the map works in the PILOT frame, like PathFollower: X right, Z ahead, origin at the point the car turns
about (the rear wheel with the steering servo, `shift` = wheelbase behind the camera; the camera itself with
wheel-speed steering, shift = 0). `expected_line()` converts back to the camera frame of the shared contract.
"""
import math
from collections import deque

import numpy as np

from .drive import vectored_yaw_gain

STEP = 0.02               # m between map nodes
BEHIND_KEEP = 0.30        # m behind the turning point: older nodes are dropped
MAX_NODES = 220
MIN_FIRST_LOCK = 0.18     # m of line needed to start a map (same as PathFollower)
MIN_RELOCK = 0.25         # m of line needed to replace a map that disagrees
MIN_STUB = 0.05           # m: a shorter piece is accepted only where the map already goes (corners)
C_NEW_MAX = 0.6           # confidence of a single, perfect observation
SPREAD_OK_DEG = 1.5       # [T2] head pose known to better than this when the frame was taken: a full witness
SPREAD_SKIP_DEG = 6.0     # [T2] ... worse than this: the frame is not fused into the map


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def resample(pts, step=STEP):
    """Polyline -> points every `step` metres along it (keeps the first and last point)."""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return pts.reshape(-1, 2)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if s[-1] < 1e-6:
        return pts[:1]
    t = np.arange(0.0, s[-1], step)
    # [T3] no near-zero last segment: arange(0, 0.10, 0.02) may end at 0.0999..., and the end point then appeared
    # twice. The map's merge took the line's end direction from its last two points (a zero vector): every
    # remembered node beyond a short detection was dropped - with the head turning into a 90 deg corner (0.15 s
    # servo lag) the corner vanished from the memory 22 cm before it and the turn was planned blind.
    t = np.r_[t[t < s[-1] - 0.2 * step], s[-1]]
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def arc(pts):
    pts = np.asarray(pts, np.float64)
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))] if len(pts) else np.zeros(0)


def tangents(P):
    """Unit tangent at each point of a polyline (central differences)."""
    n = len(P)
    if n < 2:
        return np.tile([0.0, 1.0], (n, 1))
    d = np.empty_like(P)
    d[1:-1] = P[2:] - P[:-2]
    d[0], d[-1] = P[1] - P[0], P[-1] - P[-2]
    norm = np.hypot(d[:, 0], d[:, 1])
    norm[norm < 1e-9] = 1.0
    return d / norm[:, None]


def _end_dirs(P, min_m=0.01):
    """[T3] Unit directions at the start and at the end of a polyline, from points at least `min_m` apart (a
    repeated point gives no direction). Straight ahead (+Z) when the polyline is too short."""
    P = np.asarray(P, np.float64).reshape(-1, 2)
    out = []
    for Q in (P, P[::-1]):
        d = np.hypot(*(Q - Q[0]).T) if len(Q) else np.zeros(0)
        k = np.nonzero(d >= min_m)[0]
        if not k.size:
            out.append(np.array([0.0, 1.0]))
            continue
        v = Q[k[0]] - Q[0]
        out.append(v / np.hypot(*v))
    return out[0], -out[1]


def to_world(P, pose):
    """Pilot-frame points (N, 2) at `pose` -> odometry frame."""
    px, pz, th = pose
    s, c = math.sin(th), math.cos(th)
    P = np.asarray(P, np.float64).reshape(-1, 2)
    return np.stack([px + P[:, 0] * c + P[:, 1] * s, pz - P[:, 0] * s + P[:, 1] * c], 1)


def to_frame(W, pose):
    """Odometry-frame points (N, 2) -> the pilot frame of the car at `pose`."""
    px, pz, th = pose
    s, c = math.sin(th), math.cos(th)
    W = np.asarray(W, np.float64).reshape(-1, 2)
    dx, dz = W[:, 0] - px, W[:, 1] - pz
    return np.stack([dx * c - dz * s, dx * s + dz * c], 1)


def line_points(res):
    """The measured line in the camera frame at capture time, ordered from the car outwards."""
    path = getattr(res, "path_m", None)
    if path is not None and len(path) >= 2:
        return np.asarray(path, np.float64)
    zs = np.linspace(res.z_span[0], res.z_span[1], 24)
    return np.stack([np.polyval(res.coef, zs), zs], 1)


def predict_from(P, length, step=STEP, max_turn_deg=100.0, fade_m=0.25):
    """Continue a polyline beyond its end: along its last direction, bending with its last curvature, the curvature
    fading out over `fade_m` (a bend seen starting goes on bending for a while, then most lines straighten).
    Returns the predicted points (without the end point itself)."""
    P = np.asarray(P, np.float64)
    if len(P) < 2 or length <= 0:
        return np.zeros((0, 2))
    s = arc(P)
    end = P[-1]
    # direction and curvature from the last ~16 cm (three points 8 cm apart)
    def at(back):
        return np.array([np.interp(s[-1] - back, s, P[:, 0]), np.interp(s[-1] - back, s, P[:, 1])])
    span = min(0.08, s[-1] / 2.0)
    if span < 0.02:
        return np.zeros((0, 2))
    p0, p1 = at(2 * span), at(span)
    u, v = p1 - p0, end - p1
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nv < 1e-6:
        return np.zeros((0, 2))
    head = math.atan2(v[0], v[1])                        # heading of the last piece, + = to the right
    kappa = 0.0
    if nu > 1e-6:
        cross = u[0] * v[1] - u[1] * v[0]
        chord = math.hypot(*(end - p0))
        kappa = clamp(-2.0 * cross / max(nu * nv * chord, 1e-9), -6.0, 6.0)   # + = bends right
    out, x, z, turned = [], float(end[0]), float(end[1]), 0.0
    max_turn = math.radians(max_turn_deg)
    for i in range(1, int(length / step) + 1):
        k = kappa * math.exp(-(i * step) / fade_m)
        dth = k * step
        if abs(turned + dth) > max_turn:
            dth = 0.0
        mid = head + dth / 2.0
        x += step * math.sin(mid)
        z += step * math.cos(mid)
        head += dth
        turned += dth
        out.append((x, z))
    return np.array(out).reshape(-1, 2)


class Odometry:
    """Dead reckoning of the turning point (rear wheel with a steering servo, camera with wheel-speed steering).

    Same model as PathFollower.observe (so the 'pursuit' model can share it), plus the visual-odometry correction."""

    def __init__(self):
        self.scale = 1.0        # learned: real speed / commanded speed (kept across autopilot restarts)
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=250)   # (t_end, dt, v m/s, omega rad/s) of what the wheels did
        self.pose = (0.0, 0.0, 0.0)
        self.poses = deque(maxlen=400)  # (time, x, z, heading) after each tick
        self.v_now = 0.0
        self.v_cmd = 0.0
        self.now = None
        self.distance = 0.0             # m driven since the reset
        self._meas = None               # (speed m/s, moving, ts) from the visual odometry

    def measured(self, speed_mps, moving=None, ts=None, now=None):
        """Measured speed of the car ([A] visual odometry). None = not available."""
        if speed_mps is None:
            self._meas = None
            return
        self._meas = (float(speed_mps), moving, ts if ts is not None else now)

    def _speed(self, v_cmd, now):
        m = self._meas
        if m is None or (m[2] is not None and now is not None and now - m[2] > 0.4):
            return v_cmd * self.scale
        v_meas, moving, _ = m
        if v_cmd > 0.05 and self.v_now >= 0.03 and v_meas < 0.5 * v_cmd * self.scale:
            # [T2] (round 5b, end-to-end simulator) a ROLLING car does not stop by itself while its wheels are
            # powered: static friction only holds a car at rest. On the glossy floor the camera's estimate matched
            # the still window reflections and said "0.005 m/s, standing still" for seconds while the car drove
            # at 0.15 m/s; the map then believed the car stood still, every remembered point and every corner plan
            # slid along with the car (a 120 deg corner was "40 % further" than it was). The commands win then.
            return v_cmd * self.scale
        if moving is False and v_meas < 0.03:
            return 0.0                  # the wheels are commanded but the car does not move (static friction)
        if v_cmd < -1e-6:               # [T] reversing (lost-line recovery): the camera measures a speed, not a sign
            return -abs(v_meas)
        if v_cmd > 0.05 and moving is not False:
            ratio = clamp(v_meas / v_cmd, 0.5, 1.5)
            self.scale += 0.03 * (ratio - self.scale)
        # the measurement wins: the commanded wheels are inflated during the start-up kick ([A] StartAssist)
        return v_meas

    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        if self.now is not None and now <= self.now:
            return                      # the same tick seen twice (several pilots share this odometry)
        self.now = now
        vmax = float(cfg["car_speed_mps"])
        self.v_cmd = (left_pct + right_pct) / 200.0 * vmax
        v = self._speed(self.v_cmd, now)
        self.v_now = v
        if cfg["steer_mode"] == "servo":
            wheelbase = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
            omega = v * math.tan(steer * math.radians(float(cfg["steer_max_deg"]))) / wheelbase
            if left_pct != right_pct:   # [T] wheels driven harder apart than the bend needs: the car turns tighter
                omega *= vectored_yaw_gain(left_pct, right_pct, steer, cfg)
        else:
            track = float(cfg["track_width_cm"]) / 100.0
            k = v / self.v_cmd if abs(self.v_cmd) > 1e-6 else self.scale    # same correction as the speed
            omega = (left_pct - right_pct) / 100.0 * vmax * k / track       # + = turning right
        self.hist.append((now, dt, v, omega))
        x, z, th = self.pose
        mid = th + omega * dt / 2.0
        self.pose = (x + v * dt * math.sin(mid), z + v * dt * math.cos(mid), th + omega * dt)
        self.poses.append((now,) + self.pose)
        self.distance += abs(v) * dt

    def pose_at(self, t):
        """Pose at time t (linear interpolation between ticks; the oldest / newest pose outside the history)."""
        prev, prev_t = None, None
        for te, x, z, th in self.poses:
            if te >= t:
                if prev_t is None:
                    return (x, z, th)
                f = (t - prev_t) / max(te - prev_t, 1e-6)
                return tuple(p + f * (q - p) for p, q in zip(prev, (x, z, th)))
            prev, prev_t = (x, z, th), te
        return self.pose if prev is None else prev


class LineMap:
    """The line around the car, fused from successive detections. See the module docstring."""

    def __init__(self, odometry=None):
        self.odo = odometry or Odometry()
        # [T] strict = the smart tracking layer (car/tracking.py) is in charge of every change of line: once a line
        # has been locked, a detection that disagrees with the map is never taken over by a simple count of
        # rejected frames; it becomes a hypothesis that must earn it with evidence (Tracking.adopt / graft).
        self.strict = False
        # [T2] pose_spread(ts) -> degrees: how uncertain the head's yaw / pitch was when the frame was taken (the
        # head moving while the servo + camera delay is only known to a few hundredths of a second); set by core
        self.pose_spread = None
        self.reset()

    # ---------------------------------------------------------------------------------------------- state
    def reset(self):
        self.odo.reset()
        self.P = np.zeros((0, 2))        # nodes, odometry frame, ordered near -> far along the line
        self.C = np.zeros(0)             # confidence when last seen
        self.T = np.zeros(0)             # time last seen
        self.N = np.zeros(0)             # how many detections saw it
        self.last = None                 # last accepted detection: dict(pts, z_span, ts, coef, end_in_view, ...)
        self.last_id = None
        self.t_seen = None               # time (vision ts) of the last accepted detection
        self.now_seen = None             # control-loop time when it was accepted
        self.rejects = 0
        self.status = "empty"
        self.end_frames = 0
        self.t_junction = 99.0
        self.shift = 0.0
        self.cam = None                  # (z_near, z_far, half fov rad, yaw rad) of the last frame
        self.clutter = 0.0
        self.tail_conf = 0.0             # confidence of remembered line beyond the end of the last detection
        self.tail_any = 0.0
        self._dist_ingest = 0.0          # odometry distance at the last accepted detection
        self.stats = {"accepted": 0, "rejected": 0, "stubs": 0, "relocks": 0, "trimmed": 0,
                      "head_moving": 0}
        self.locked_once = False         # [T] a line has been locked since the reset
        self.relax_until = -1e9          # [T2] until then a long detection may replace the memory (see relax())
        self.judged = None               # [T] details of the last verdict: dict(verdict, dev, trim, Dw, length)

    @property
    def now(self):
        return self.odo.now if self.odo.now is not None else 0.0

    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        self.odo.observe(now, dt, cfg, left_pct, right_pct, steer)

    def empty(self):
        return len(self.P) < 2

    def conf_now(self, now=None, forget_s=3.0):
        now = self.now if now is None else now
        return self.C * np.exp(-np.maximum(now - self.T, 0.0) / max(forget_s, 0.1))

    # ------------------------------------------------------------------------------------------- camera
    def _camera(self, cfg, res):
        """What part of the floor the camera saw (camera frame): from z_near to z_far, within the half field of view."""
        h = float(cfg["cam_height_cm"]) / 100.0
        pitch = float(getattr(res, "cam_pitch_deg", 0.0) or cfg["cam_pitch_deg"])
        hfov = math.radians(float(cfg["cam_hfov_deg"]))
        vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * 0.75)
        low = math.radians(pitch) + vfov / 2.0
        z_near = h / math.tan(low) if low < math.pi / 2 else 0.0
        z_far = float(cfg["view_far_cm"]) / 100.0
        yaw = math.radians(float(getattr(res, "cam_yaw_deg", 0.0) or 0.0))
        self.cam = (z_near, z_far, hfov / 2.0, yaw)

    def spread_deg(self, ts):
        """[T2] Pose uncertainty (deg) of a frame taken at ts (0 when unknown)."""
        f = self.pose_spread
        if f is None or ts is None:
            return 0.0
        try:
            v = float(f(ts))
        except Exception:                # a bad history must never stop the driving
            return 0.0
        return v if math.isfinite(v) else 0.0

    def visible(self, P):
        """Which pilot-frame points (current frame) the camera can see now (approximately: a floor trapezoid)."""
        P = np.asarray(P, np.float64).reshape(-1, 2)
        if self.cam is None:
            return np.zeros(len(P), bool)
        z_near, z_far, half, yaw = self.cam
        X, Z = P[:, 0], P[:, 1] - self.shift
        c, s = math.cos(yaw), math.sin(yaw)
        Xc, Zc = X * c - Z * s, X * s + Z * c
        return (Zc > z_near) & (Zc < z_far) & (np.abs(Xc) < Zc * math.tan(half))

    # ---------------------------------------------------------------------------------------------- ingest
    def ingest(self, res, cfg, prof, now):
        """Fuse a new detection into the map. Returns what happened: none (no new frame), missing (no usable line),
        accepted, stub, relock, rejected."""
        self.shift = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05) if cfg["steer_mode"] == "servo" else 0.0
        if res is None:
            return "none"
        if res.frame_id == self.last_id:
            return "none"
        self.last_id = res.frame_id
        self._camera(cfg, res)
        self.clutter = max(float(getattr(res, "clutter", 0.0) or 0.0), float(getattr(res, "glare_frac", 0.0) or 0.0))
        seen = bool(res.metric and res.found and (res.coef is not None or getattr(res, "path_m", None))
                    and math.isfinite(float(res.conf)) and res.conf >= prof.min_conf)
        if not seen:
            self.status = "missing"
            return self.status
        spread = self.spread_deg(res.ts)
        if spread > SPREAD_SKIP_DEG and not self.empty():
            # [T2] the head was turning fast when this frame was taken and the servo + camera delay is uncertain:
            # its points could be off by z x spread (5 cm at 40 cm for 7 deg). Not fused (the line memory keeps
            # the steadier frames); the next steady frame is a few tens of ms away.
            self.status = "missing"
            self.stats["head_moving"] += 1
            return self.status
        cam_pts = line_points(res)
        length = float(arc(cam_pts)[-1]) if len(cam_pts) >= 2 else 0.0
        length = max(length, float(res.z_span[1] - res.z_span[0]))
        good = length >= prof.min_line_m
        stub = not good and length >= MIN_STUB and not self.empty()
        if not good and not stub:
            self.status = "missing"
            return self.status

        pose = self.odo.pose_at(res.ts)
        D = resample(cam_pts + np.array([0.0, self.shift]))          # pilot frame at capture
        Dw = to_world(D, pose)
        # confidence of each new point: detection confidence, less far away, less inside a jumped hole
        s_d = arc(D)
        zc = D[:, 1] - self.shift
        c_new = C_NEW_MAX * clamp(float(res.conf), 0.2, 1.0) * (1.0 - 0.5 * np.clip((zc - 0.35) / 0.5, 0.0, 1.0))
        for a, b in (getattr(res, "gaps_m", None) or []):
            c_new = np.where((s_d >= a) & (s_d <= b), 0.5 * c_new, c_new)
        if spread > SPREAD_OK_DEG:
            c_new = c_new * (SPREAD_OK_DEG / spread)       # [T2] head moving: a less precise witness

        age = res.ts - self.t_seen if self.t_seen is not None else 99.0
        verdict, dev, trim = self._judge(Dw, length, stub, age, prof)
        self.judged = {"verdict": verdict, "dev": dev, "trim": trim, "Dw": Dw, "length": length,
                       "frame_id": res.frame_id}
        if verdict == "rejected":
            self.rejects += 1
            self.stats["rejected"] += 1
            self.status = "rejected"
            return self.status
        if trim is not None and trim >= 3:
            Dw, c_new, D = Dw[:trim], c_new[:trim], D[:trim]
            self.stats["trimmed"] += 1
        relock = verdict == "relock"
        end_in_view = getattr(res, "end_in_view", None)
        if end_in_view is None and self.cam is not None:
            # (polynomial detector: no tracing; a line that stops well before the far edge of the view ends there)
            end_in_view = True if float(cam_pts[:, 1].max()) < self.cam[1] - 0.10 else None
        self._merge(Dw, c_new, res, relock, end_in_view, now, prof, stub)
        self.rejects = 0
        self.t_seen, self.now_seen = res.ts, now
        self.last = {"pts": cam_pts, "z_span": tuple(res.z_span), "ts": res.ts, "coef": res.coef,
                     "end_in_view": getattr(res, "end_in_view", None), "conf": float(res.conf),
                     "junction": res.junction_m, "frame_id": res.frame_id, "stub": stub}
        if res.junction_m is not None:
            self.t_junction = 0.0
        self.end_frames = self.end_frames + 1 if self._line_ends_here(res, cam_pts, cfg, stub) else 0
        self._dist_ingest = self.odo.distance
        self.status = "stub" if stub else verdict
        self.stats["stubs" if stub else "relocks" if relock else "accepted"] += 1
        return self.status

    def _judge(self, Dw, length, stub, age, prof):
        """accepted / relock / rejected, the median deviation from the map, and where to cut a wandering tail."""
        if self.empty() or (age > 0.6 and not self.strict):
            ok = length >= MIN_FIRST_LOCK and not stub
            if self.strict and self.locked_once:
                ok = False               # [T] the memory has faded: a new line must earn it (hypotheses)
            return ("relock" if ok else "rejected"), None, None
        age = min(age, 0.25 if self.strict else 0.6)     # [T] strict: compared even after a long stop, and a stale
        #                                                  map does not open the gate wide (reflections near it)
        M = self.P
        d2 = ((Dw[:, None, :] - M[None, :, :]) ** 2).sum(-1)
        i = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(Dw)), i])
        # sideways distance to the map polyline (not to the nearest node)
        t = tangents(M)[i]
        lat = np.abs((Dw[:, 0] - M[i, 0]) * t[:, 1] - (Dw[:, 1] - M[i, 1]) * t[:, 0])
        interior = (i > 0) & (i < len(M) - 1)
        dev_pt = np.where(interior, lat, dist)
        s = arc(Dw)
        probe = interior & (s <= 0.45)
        gate = prof.gate_base + prof.gate_per_s * max(age, 0.0)
        if probe.sum() < 2:
            if stub:
                return "rejected", None, None
            if self.strict:
                # [T] no overlap with the map: accepted only where the map (or its prediction) leads to it
                ext = predict_from(M[-12:], 0.40)
                ref = np.vstack([M[-1:], ext]) if len(ext) else M[-1:]
                near = np.sqrt(((Dw[:8, None, :] - ref[None, :, :]) ** 2).sum(-1)).min()
                return ("accepted" if length >= MIN_FIRST_LOCK and near <= 0.12 else "rejected"), None, None
            return ("accepted" if length >= MIN_FIRST_LOCK or not self.recent(0.3) else "rejected"), None, None
        dev = float(np.median(dev_pt[probe]))
        if dev <= (0.5 if stub else 1.0) * gate:
            # a tail that leaves the map (tracer jumped onto a reflection): 3 points in a row off by more than the
            # gate; it is cut where it started to leave (where the deviation first exceeded a quarter of the gate)
            bad = interior & (dev_pt > max(gate, 0.05)) & (s > 0.10)
            trim = None
            for k in range(len(bad) - 2):
                if bad[k] and bad[k + 1] and bad[k + 2]:
                    trim = k
                    while trim > 0 and dev_pt[trim - 1] > max(0.25 * gate, 0.015):
                        trim -= 1
                    break
            return "accepted", dev, trim
        if stub or (self.strict and self.now >= self.relax_until):
            return "rejected", dev, None   # [T] strict: the hypothesis tracker decides when another line takes over
        if self.strict:
            # [T2] just after a manoeuvre driven on odometry (a sharp corner): the memory ahead was laid during the
            # rotation and is the weak witness; two long, steady detections that agree with each other replace it
            return ("relock" if self.rejects >= 1 and length >= MIN_FIRST_LOCK else "rejected"), dev, None
        if not self.recent(0.25):        # already driving from memory: the memory is the weaker evidence now
            ok = self.rejects >= 2 and length >= MIN_FIRST_LOCK
        else:
            ok = self.rejects >= prof.relock_rejects and length >= MIN_RELOCK
        return ("relock" if ok else "rejected"), dev, None

    def relax(self, seconds=1.5):
        """[T2] The memory ahead of the car is unreliable for a moment (it was laid while the car pivoted in a sharp
        corner, on dead reckoning): long detections that disagree with it may replace it until then."""
        self.relax_until = self.now + seconds

    def recent(self, within, now=None):
        now = self.now if now is None else now
        return self.now_seen is not None and now - self.now_seen <= within

    def _merge(self, Dw, c_new, res, relock, end_in_view, now, prof, stub=False):
        t_obs = now
        self.tail_conf = self.tail_any = 0.0
        self.locked_once = True
        if self.empty():
            self.P, self.C = Dw, c_new
            self.T, self.N = np.full(len(Dw), t_obs), np.ones(len(Dw))
            return
        M, Cm = self.P, self.conf_now(now, prof.forget_s)
        t0, t1 = _end_dirs(Dw)
        # map nodes behind the detection (the blind zone under the car): a prefix of the ordered map
        behind = ((M - Dw[0]) @ t0) < -0.002
        n_pre = int(np.argmin(behind)) if not behind.all() else len(M)
        if self.strict:
            # [T] by the ORDER of the route when the detection starts on it: beyond a corner sharper than 90 deg
            # (the head looks into the exit) the first leg is not "behind" the detection's own direction, and it
            # was dropped although the car is still on it
            j0 = int(np.argmin(((M - Dw[0]) ** 2).sum(1)))
            if math.hypot(*(M[j0] - Dw[0])) < 0.05:
                tm = tangents(M)[j0]
                n_pre = j0 if float((M[j0] - Dw[0]) @ tm) >= -0.002 else j0 + 1
        # (when the car is slow it moves a few mm per frame: thin the kept part to ~2 cm spacing)
        keep_pre = np.zeros(len(M), bool)
        last = Dw[0]
        for k in range(n_pre - 1, -1, -1):
            if math.hypot(M[k, 0] - last[0], M[k, 1] - last[1]) >= 0.015:
                keep_pre[k] = True
                last = M[k]
        pre = keep_pre
        if relock:
            # the old memory disagreed: keep the part behind only if it joins the new line
            keep = n_pre > 0 and math.hypot(*(M[n_pre - 1] - Dw[0])) < 0.06
            P_pre = M[pre] if keep else np.zeros((0, 2))
            self.P = np.vstack([P_pre, Dw])
            self.C = np.r_[Cm[pre] if keep else np.zeros(0), c_new]
            self.T = np.full(len(self.C), t_obs)      # kept nodes carry their decayed confidence from now on
            self.N = np.r_[self.N[pre] if keep else np.zeros(0), np.ones(len(Dw))]
            return
        # fuse: each new point moves towards the map polyline by the map's weight (only the sideways offset)
        segA, segB = M[:-1], M[1:]
        AB = segB - segA
        L2 = np.maximum((AB ** 2).sum(1), 1e-12)
        AP = Dw[:, None, :] - segA[None, :, :]
        u = np.clip((AP * AB[None]).sum(-1) / L2[None], 0.0, 1.0)
        proj = segA[None] + u[..., None] * AB[None]
        d2 = ((Dw[:, None, :] - proj) ** 2).sum(-1)
        j = d2.argmin(1)
        rows = np.arange(len(Dw))
        pj, uj, dj = proj[rows, j], u[rows, j], np.sqrt(d2[rows, j])
        cm = (1.0 - uj) * Cm[j] + uj * Cm[j + 1]
        nm = np.maximum(self.N[j], self.N[j + 1])
        inside = ~(((j == 0) & (uj <= 0.0)) | ((j == len(M) - 2) & (uj >= 1.0)))
        match = inside & (dj < max(prof.gate_base, 0.03))
        wm = 0.8 * cm * match
        F = Dw + (wm / np.maximum(wm + c_new, 1e-9))[:, None] * (pj - Dw)
        Cf = np.where(match, 1.0 - (1.0 - cm) * (1.0 - c_new), c_new)
        Nf = np.where(match, nm + 1, 1)
        # map nodes beyond the end of the detection. If the tape leaves the picture there, they are just out of view:
        # kept. If the detector says the tape ENDS in the picture, that contradicts them, but a confident memory of
        # tape beyond (seen from further away, several times) usually means a hole the detector could not jump from
        # a short piece: they are eroded (x0.6 per frame) instead of dropped, and the end of the line only counts
        # once they have faded (_line_ends_here).
        beyond = ((M - Dw[-1]) @ t1) > 0.01
        tail = np.zeros(len(M), bool)
        if beyond.any():
            k0 = len(M) - int(np.argmin(beyond[::-1])) if not beyond.all() else 0
            tail[k0:] = True
            # ... and only if they continue from the end of the detection (not another branch): close to it, or
            # straight ahead of it across a hole
            first = int(np.argmax(tail))
            d = M[first] - Dw[-1]
            along, lat = float(d @ t1), abs(float(d[0] * t1[1] - d[1] * t1[0]))
            if math.hypot(*d) > 0.08 and not (along <= 0.22 and lat <= 0.04):
                tail[:] = False
        Ct = Cm[tail]
        if end_in_view is True and tail.any():
            # (a short piece is weaker evidence: then the memory fades with the distance driven, over ~6 cm)
            Ct = Ct * (math.exp(-max(self.odo.distance - self._dist_ingest, 0.0) / 0.06) if stub else 0.6)
            idx = np.nonzero(tail)[0]
            tail[idx[Ct < 0.15]] = False
            Ct = Ct[Ct >= 0.15]
        # (only what lies clearly beyond counts: the last few cm of the previous, receding detection do not)
        clear = ((M[tail] - Dw[-1]) @ t1) > 0.04
        self.tail_conf = float(Ct[clear].max()) if clear.any() else 0.0
        self.tail_any = self.tail_conf
        self.P = np.vstack([M[pre], F, M[tail]])
        self.C = np.r_[Cm[pre], Cf, Ct]
        # kept nodes carry their decayed confidence, stamped now so that it is not decayed twice
        self.T = np.full(len(self.C), t_obs)
        self.N = np.r_[self.N[pre], Nf, self.N[tail]]

    # ------------------------------------------------------------------------- [T] hypotheses (car/tracking.py)
    def adopt(self, Dw, conf, now, prof, seen=1, ts=None):
        """A rival line has won: it replaces the map (the part behind the car is kept if it joins the new line)."""
        Dw = np.asarray(Dw, np.float64).reshape(-1, 2)
        if len(Dw) < 2:
            return False
        c = np.full(len(Dw), float(conf))
        self._merge(Dw, c, None, True, None, now, prof)
        self.N[-len(Dw):] = max(int(seen), 1)
        self._accepted_by_evidence(now, ts)
        return True

    def graft(self, Dw, conf, now, prof, seen=1, ts=None):
        """A branch has won over the map's own continuation: the map is cut where the branch leaves it and the
        branch is attached there (what lies before, under and behind the car, is kept)."""
        Dw = np.asarray(Dw, np.float64).reshape(-1, 2)
        if len(Dw) < 2 or self.empty():
            return self.adopt(Dw, conf, now, prof, seen, ts)
        k = int(np.argmin(((self.P - Dw[0]) ** 2).sum(1)))
        if math.hypot(*(self.P[k] - Dw[0])) > 0.10:
            return self.adopt(Dw, conf, now, prof, seen, ts)
        C = self.conf_now(now, prof.forget_s)
        n = len(Dw) - 1
        self.P = np.vstack([self.P[:k + 1], Dw[1:]])
        self.C = np.r_[C[:k + 1], np.full(n, float(conf))]
        self.T = np.full(len(self.C), now)
        self.N = np.r_[self.N[:k + 1], np.full(n, max(int(seen), 1))]
        self.tail_conf = self.tail_any = 0.0
        self._accepted_by_evidence(now, ts)
        return True

    def _accepted_by_evidence(self, now, ts=None):
        self.rejects = 0
        self.now_seen = now
        self.t_seen = now if ts is None else ts
        self._dist_ingest = self.odo.distance
        self.end_frames = 0
        self.status = "relock"
        self.stats["relocks"] += 1
        if self.last is not None:
            self.last = dict(self.last, end_in_view=None)

    def erode_unseen(self, Dw, factor=0.7, max_seen=1, gate=0.04):
        """[T] Remembered nodes the camera is looking at but does NOT see lose confidence quickly when they were
        only seen once (a tail accepted from one frame: a reflection, a tracer slip). `Dw`: the detection just
        accepted (odometry frame). Nodes seen again keep to the normal, slow forgetting; so do nodes near the edge
        of the picture (the detector may miss them there). Returns how many nodes were eroded."""
        if self.empty() or len(Dw) < 2 or self.cam is None:
            return 0
        Pc = to_frame(self.P, self.odo.pose)
        z_near, z_far, half, yaw = self.cam
        X, Z = Pc[:, 0], Pc[:, 1] - self.shift
        c, s = math.cos(yaw), math.sin(yaw)
        Xc, Zc = X * c - Z * s, X * s + Z * c
        vis = (Zc > z_near + 0.04) & (Zc < z_far - 0.10) & (np.abs(Xc) < 0.7 * Zc * math.tan(half)) \
            & (self.N <= max_seen)
        if not vis.any():
            return 0
        idx = np.nonzero(vis)[0]
        d = np.sqrt(((self.P[idx][:, None, :] - Dw[None, :, :]) ** 2).sum(-1)).min(1)
        # only between the car and the far end of what was detected (beyond, the detector may simply not reach)
        far = float(np.hypot(*(to_frame(Dw, self.odo.pose)).T).max())
        hit = idx[(d > gate) & (np.hypot(Pc[idx, 0], Pc[idx, 1]) < far)]
        self.C[hit] *= factor
        return int(len(hit))

    def prune(self, now, prof):
        """Forget what is far behind the car, and what has faded."""
        if self.empty():
            return
        Pc = to_frame(self.P, self.odo.pose)
        C = self.conf_now(now, prof.forget_s)
        behind = Pc[:, 1] < -BEHIND_KEEP
        n_drop = int(np.argmin(behind)) if not behind.all() else len(self.P)
        faded = C < 0.03
        keep = np.ones(len(self.P), bool)
        keep[:n_drop] = False
        keep &= ~faded
        if len(self.P) - n_drop > MAX_NODES:
            keep[: len(self.P) - MAX_NODES] = False
        if not keep.all():
            self.P, self.C, self.T, self.N = self.P[keep], self.C[keep], self.T[keep], self.N[keep]

    def tick(self, dt):
        self.t_junction += dt

    # ------------------------------------------------------------------------------------------ queries
    def ahead(self, now, prof, predict=True):
        """The line as it lies around the car NOW, in the pilot frame: dict(P (n,2), conf (n,), pred (n,) bool,
        n_seen, leaves_view). Points behind the turning point (more than 5 cm) are left out."""
        if self.empty():
            return None
        P = to_frame(self.P, self.odo.pose)
        C = self.conf_now(now, prof.forget_s)
        keep = P[:, 1] > -0.05
        if keep.sum() < 2:
            return None
        k0 = int(np.argmax(keep))
        P, C = P[k0:], C[k0:]
        leaves = self.last is None or self.last.get("end_in_view") is not True
        pred = np.zeros(len(P), bool)
        if predict and leaves and prof.predict_m > 0:
            ext = predict_from(P, prof.predict_m)
            if len(ext):
                c_end = float(C[-1]) if len(C) else 0.3
                c_ext = c_end * 0.5 * np.exp(-arc(np.vstack([P[-1:], ext]))[1:] / max(prof.predict_m, 0.05))
                P, C = np.vstack([P, ext]), np.r_[C, c_ext]
                pred = np.r_[pred, np.ones(len(ext), bool)]
        return {"P": P, "conf": C, "pred": pred, "n_seen": int((~pred).sum()), "leaves_view": leaves}

    def expected_line(self, now=None, predict_m=0.30, forget_s=3.0):
        """Shared contract: [(X, Z)] the line believed to lie ahead, in the CURRENT camera frame (memory + current
        detection + prediction)."""
        now = self.now if now is None else now

        class _P:                       # the minimum of a safety profile that ahead() needs
            pass
        p = _P()
        p.predict_m, p.forget_s = predict_m, forget_s
        a = self.ahead(now, p)
        if a is None:
            return []
        P = a["P"]
        P = P[P[:, 1] > self.shift - 0.05] if self.shift else P
        return [(round(float(x), 4), round(float(z) - self.shift, 4)) for x, z in P]

    def confidence(self, now=None, forget_s=3.0):
        """0..1: how sure the map is about the line right now (just ahead of the car, freshly seen)."""
        now = self.now if now is None else now
        if self.empty():
            return 0.0
        P = to_frame(self.P, self.odo.pose)
        C = self.conf_now(now, forget_s)
        near = (P[:, 1] > self.shift - 0.05) & (P[:, 1] < self.shift + 0.6)
        if not near.any():
            return 0.0
        c = float(np.clip(C[near].mean() / C_NEW_MAX, 0.0, 1.0))
        since = now - self.now_seen if self.now_seen is not None else 99.0
        fresh = 1.0 if since < 0.15 else math.exp(-(since - 0.15) / 0.6)
        return round(c * fresh * (0.6 if self.rejects >= 2 else 1.0), 3)

    # ------------------------------------------------------------------------------------- end of the line
    END_HEAD_YAW_DEG = 15.0    # [T2] an end seen with the head turned further than this is not believed
    END_SIDE_MARGIN_M = 0.06   # [T2] ... nor one closer than this to the side edges of the picture

    def _end_well_inside(self, x_end, z_end):
        """[T2] (round 5b, end-to-end simulator) Is the end of a traced tape (camera frame) far enough from the
        picture's sides to be the tape's real end? With the head turned into a bend the tape crosses the picture
        and leaves it by its SIDE; the tracer then often stops a little before the edge (a crease, the vignetting)
        and called that an end: false "end of the line" after corners and zigzags. A real end is believed when the
        head looks roughly along the car (the line view) and the end lies inside the picture by at least two tape
        widths."""
        if self.cam is None:
            return True
        _, _, half, yaw = self.cam
        if abs(math.degrees(yaw)) > self.END_HEAD_YAW_DEG:
            return False
        c, s = math.cos(yaw), math.sin(yaw)
        xc, zc = x_end * c - z_end * s, x_end * s + z_end * c
        if zc <= 0.02:
            return False
        w = zc * math.tan(half)
        return abs(xc) <= w - min(self.END_SIDE_MARGIN_M, 0.35 * w)

    def _line_ends_here(self, res, pts, cfg, stub=False):
        """Same rule as PathFollower._line_ends_here: the tape stops inside the picture, close ahead, centred."""
        end_in_view = getattr(res, "end_in_view", None)
        if self.tail_conf >= 0.3 or (stub and self.tail_any >= 0.15):
            return False                 # the map confidently remembers the line going on beyond: a hole, not the end
        if end_in_view is not None:
            if not end_in_view or self.t_junction <= 1.0:
                return False
            x_end, z_end = (float(v) for v in pts[-1])
            if not self._end_well_inside(x_end, z_end):
                return False
            return z_end < float(cfg["end_of_line_cm"]) / 100.0 and abs(x_end) < 0.15
        z_end = res.z_span[1]
        x_end = float(np.polyval(res.coef, z_end))
        return (z_end < float(cfg["end_of_line_cm"]) / 100.0 and abs(x_end) < 0.10
                and abs(res.offset_m) < 0.08 and abs(res.curvature) < 1.0
                and abs(res.heading_deg) < 20 and self.t_junction > 1.0
                and not getattr(res, "turn_ahead", False))

"""Line-following models (autopilot v3, November 2026, [C1]).

Several ways to follow the same line, so the team can compare them on the track (and in the simulator,
`tools/bench_models.py`) and pick one per situation with the Param `auto_model`. They all:

* implement the pilot interface of CONTRACTS_NOV2026.md: reset / observe / update -> AutoOutput, `v_limit`,
  `limit_reason`, `expected_line()`, `confidence()`, and a `plan` dict with the usual keys (+ model, safety, conf,
  expected);
* share ONE line map (car/linemap.py): memory of the line under and behind the car, fusion of repeated detections,
  rejection of reflections, prediction of where the line goes beyond what was seen. Switching model while driving
  keeps it, so the new model starts with everything the old one knew;
* read the safety / speed knob `auto_safety` through `safety_profile()` (car/safety.py).

The models
  pursuit     the original PathFollower (pure pursuit + speed plan, car/controller.py), unchanged at 50 % safety.
  stanley     front-axle cross-track + heading error (Stanley, Stanford's DARPA car), with curvature feed-forward
              and a short preview to cover the servo / camera delay; slows down when it is off the line.
  predictive  light sampling MPC: ~100 two-piece steering profiles x 3 speeds are simulated over ~0.8 s with the
              bicycle model (servo slew included), scored against the map (sideways error, heading, staying on the
              seen / predicted line, keeping it in the camera view, smoothness, sideways acceleration, progress), and
              the best one is driven. Re-planned on every new frame and at least every 2 ticks.
  cautious    slow and strict: higher safety (at least 80 %), and "stop and look" when unsure (detections rejected,
              confidence low, lots of glare): it stops, waits for 3 confident detections that agree with the map,
              then drives on. For very bad lighting.
  hybrid      predictive steering, with the map-based pure pursuit taking over smoothly when the plan is poor (too
              little line ahead, or no candidate stays on the line). The default (see the README benchmark).
"""
import math
import time

import numpy as np

from .controller import AutoOutput, PathFollower, _curvature_profile, clamp
from .linemap import LineMap, arc, tangents, to_frame
from .safety import CfgView, safety_profile
from .tracking import attach

MODEL_NAMES = ("atlas", "hybrid", "predictive", "stanley", "pursuit", "cautious")
CLASSIC_MODELS = tuple(n for n in MODEL_NAMES if n != "atlas")   # atlas has its own engine: tests/test_atlas.py
DEFAULT_MODEL = "hybrid"


def wheelbase(cfg):
    return max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)


def kappa_to_steer(kappa, cfg, v_pct):
    """Curvature (1/m, + = right) -> steering command -1..1 (exact inverse of the bicycle model / the wheel mix)."""
    if cfg["steer_mode"] == "servo":
        return clamp(math.atan(kappa * wheelbase(cfg)) / math.radians(float(cfg["steer_max_deg"])), -1.0, 1.0)
    track = float(cfg["track_width_cm"]) / 100.0
    gain = float(cfg["turn_ratio"]) * v_pct + float(cfg["turn_floor"])
    return clamp(kappa * track * v_pct / (2.0 * max(gain, 1e-3)), -1.0, 1.0)


def steer_to_kappa(steer, cfg, v_pct):
    """Steering command -> curvature the car drives (vectorised over numpy arrays)."""
    if cfg["steer_mode"] == "servo":
        return np.tan(np.asarray(steer) * math.radians(float(cfg["steer_max_deg"]))) / wheelbase(cfg)
    track = float(cfg["track_width_cm"]) / 100.0
    v_pct = np.maximum(np.asarray(v_pct, np.float64), 1.0)
    gain = float(cfg["turn_ratio"]) * v_pct + float(cfg["turn_floor"])
    return 2.0 * np.asarray(steer) * gain / (track * v_pct)


def project(P, q):
    """Nearest point of polyline P to point q: (index of the segment, fraction along it, point, distance)."""
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    u = np.clip(((q - A) * AB).sum(1) / L2, 0.0, 1.0)
    proj = A + u[:, None] * AB
    d = np.hypot(*(proj - q).T)
    j = int(np.argmin(d))
    return j, float(u[j]), proj[j], float(d[j])


# =====================================================================================================================
class MapPilot:
    """What every map-based model shares: the map, lost / end handling, the speed plan, the steering output."""
    name = "base"
    MIN_LOOK = 0.10
    MIN_LOOK_SERVO = 0.20
    FRESH_S = 0.15          # no accepted detection for longer than this: driving from memory

    def __init__(self, linemap=None):
        self.map = linemap if linemap is not None else LineMap()
        self.tracking = attach(self.map)     # [T] hypotheses, lost-line recovery, sharp corners (car/tracking.py)
        self.track_cap = None
        self.v_limit = None
        self.limit_reason = ""
        self._reset_own()

    v_now = property(lambda self: self.map.odo.v_now)    # (the gaze controller reads the speed here)

    # -- life cycle ---------------------------------------------------------------------------------------------
    def _reset_own(self):
        self.steer = 0.0
        self.target_steer = 0.0
        self.v_plan = None
        self.lost_since = None
        self.last_sign = 0
        self.prof = None
        self.conf_f = 1.0
        self.shift = 0.0
        self.cpu_ms = 0.0
        self.conf_last = 0.0
        self.status = ""

    def reset(self):
        """Autopilot engaged: forget everything (the shared map too)."""
        self.map.reset()
        self.tracking.reset()
        self._reset_own()

    def activate(self, prev, now=None):
        """Take over from another model while driving: keep the map, the steering and the speed (no jolt)."""
        self._reset_own()
        if prev is not None:
            self.steer = float(getattr(prev, "steer", 0.0))
            self.target_steer = float(getattr(prev, "target_steer", self.steer))
            self.v_plan = getattr(prev, "v_plan", None)
            self.last_sign = getattr(prev, "last_sign", 0)
            self.v_limit = getattr(prev, "v_limit", None)
            self.limit_reason = getattr(prev, "limit_reason", "")

    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        self.map.observe(now, dt, cfg, left_pct, right_pct, steer)

    def expected_line(self):
        p = self.prof
        return self.map.expected_line(None, p.predict_m if p else 0.30, p.forget_s if p else 3.0)

    def confidence(self):
        return self.map.confidence(None, self.prof.forget_s if self.prof else 3.0)

    def profile(self, cfg):
        return safety_profile(cfg)

    # -- one tick -----------------------------------------------------------------------------------------------
    def update(self, res, cfg, now, dt, nitro=False):
        t0 = time.perf_counter()
        prof = self.prof = self.profile(cfg)
        trk = self.tracking
        res = trk.pre(self, res, cfg, prof, now, dt)             # [T] which candidate of the frame goes to the map
        self.status = trk.after_ingest(self, self.map.ingest(res, cfg, prof, now), cfg, prof, now)
        self.map.tick(dt)
        self.map.prune(now, prof)
        self.shift = self.map.shift
        self.track_cap = trk.speed_cap(res, cfg, prof)
        out = self._step(res, cfg, prof, now, dt, nitro)
        out = trk.post(self, out, res, cfg, prof, now, dt)       # [T] recovery, sharp corners, smooth guide mode
        self.conf_last = self.confidence()
        self.cpu_ms = 0.9 * self.cpu_ms + 0.1 * (time.perf_counter() - t0) * 1000.0
        if out.plan:
            out.plan["cpu_ms"] = round(self.cpu_ms, 2)
        return out

    def _step(self, res, cfg, prof, now, dt, nitro):
        m = self.map
        if m.end_frames >= 5:
            return AutoOutput(0.0, 0.0, "end", stop=True)
        if m.now_seen is None:
            # never accepted a line: nothing to follow, and driving blind is dangerous
            self.lost_since = self.lost_since if self.lost_since is not None else now
            if now - self.lost_since > 0.5:
                return AutoOutput(0.0, 0.0, "lost", stop=True)
            return AutoOutput(0.0, 0.0, "search")
        since = now - m.now_seen
        memory = since > self.FRESH_S
        if since > prof.memory_s:
            return AutoOutput(0.0, 0.0, "lost", stop=True)
        ref = m.ahead(now, prof)
        if ref is None or ref["P"][:, 1].max() < self.shift + (0.12 if memory else 0.03):
            return self._search(cfg, prof, now, dt)          # the memory is used up
        self.lost_since = None
        return self._control(ref, res, cfg, prof, now, dt, nitro, memory)

    def _control(self, ref, res, cfg, prof, now, dt, nitro, memory):
        raise NotImplementedError

    def _search(self, cfg, prof, now, dt, creep=True):
        """Line out of view and memory used up: turn slowly towards where it was last seen (until memory_s)."""
        if self.last_sign:
            self.target_steer = self.last_sign * max(abs(self.target_steer), 0.4)
        v_pct = float(cfg["min_drive"]) if creep else 0.0
        self.v_plan = min(self.v_plan or 0.0, v_pct / 100.0 * float(cfg["car_speed_mps"]))
        return AutoOutput(self._slew(cfg, dt), v_pct, "search")

    # -- shared pieces ------------------------------------------------------------------------------------------
    def _slew(self, cfg, dt):
        step = float(cfg["steer_slew"]) * dt
        self.steer += clamp(self.target_steer - self.steer, -step, step)
        return self.steer

    def _steer_out(self, s_raw, cfg, dt, smooth=True):
        if smooth:
            a = float(cfg["steer_smooth"])
            alpha = 1.0 if a >= 1.0 else 1.0 - math.exp(-dt / max(0.1 * (1.0 - a) / a, 1e-3))
            self.target_steer += alpha * (s_raw - self.target_steer)
        else:
            self.target_steer = s_raw
        return self._slew(cfg, dt)

    @staticmethod
    def _geometry(ref):
        """Curvature profile of the reference ahead: (points, distance along it from the car, signed curvature)."""
        P = ref["P"]
        P = P[P[:, 1] > 0.0] if (P[:, 1] > 0.0).sum() >= 2 else P
        return _curvature_profile(P)

    def _pursuit_kappa(self, ref, geo, cfg, prof, v):
        """Pure pursuit on the map (same geometry as PathFollower): (curvature, target, look-ahead)."""
        P = ref["P"]
        ahead = P[P[:, 1] > 0.03]
        if len(ahead) == 0:
            ahead = P
        near_k = geo[2][(geo[1] > 0) & (geo[1] <= 0.6)]
        kappa_path = float(np.abs(near_k).max()) if near_k.size else 0.0
        look = clamp(float(cfg["look_min_cm"]) / 100.0 + prof.look_gain * max(v, 0.0),
                     float(cfg["look_min_cm"]) / 100.0, float(cfg["look_max_cm"]) / 100.0)
        look_cut = math.sqrt(2.0 * prof.corner_tol_cm / 100.0 / max(kappa_path, 0.3))
        look = max(min(look, look_cut), self.MIN_LOOK_SERVO if self.shift else self.MIN_LOOK) + self.shift
        d = np.hypot(ahead[:, 0], ahead[:, 1])
        far = np.nonzero(d >= look)[0]
        target = ahead[far[0]] if far.size else ahead[-1]
        d2 = max(float(target[0] ** 2 + target[1] ** 2), 1e-4)
        pursuit = float(cfg["pursuit_gain"]) if cfg["steer_mode"] == "servo" else 1.0
        k15 = geo[2][(geo[1] > 0) & (geo[1] <= 0.15)]
        kappa = pursuit * 2.0 * float(target[0]) / d2 + float(cfg["curv_ff"]) * (float(k15.mean()) if k15.size else 0.0)
        return kappa, (float(target[0]), float(target[1])), look

    def _plan_speed(self, ref, geo, res, cfg, prof, dt, nitro, memory, kappa, extra=(1.0, "")):
        """Speed (m/s) and what limits it - the PathFollower plan, with the safety profile's values:
        bends ahead (brake before them), the known line (stop within it if it ends), obstacles; slower when unsure,
        off the line, near a junction, on memory; then smoothed (accel up, 2 x decel down)."""
        vmax = float(cfg["car_speed_mps"])
        cruise = vmax if nitro else prof.cruise_mps
        cands = {"cruise": cruise}
        s, k = geo[1], np.abs(geo[2])
        ok = s > 0
        if not nitro:
            near = ok & (s <= max(self.shift, float(s[ok].min()) if ok.any() else 0.0) + 0.25)
            k_now = float(k[near].max()) if near.any() else 0.0
            cands["curve"] = math.sqrt(prof.lat_accel / max(abs(kappa), k_now, 1e-3))
            if ok.any():
                v_k = np.sqrt(prof.lat_accel / np.maximum(k[ok], 1e-3))
                cands["curve ahead"] = float(np.min(np.sqrt(v_k ** 2 + 2.0 * prof.decel * s[ok])))
            P, pred = ref["P"], ref["pred"]
            if not ref["leaves_view"]:
                seen = P[~pred]
                far_z = float(seen[:, 1].max()) if len(seen) else 0.0
                cands["visible"] = math.sqrt(2.0 * prof.brake * max(far_z - self.shift - 0.08, 0.0))
            else:
                known = float(arc(P)[-1]) - max(self.shift - max(float(P[0, 1]), 0.0), 0.0)
                cands["known line"] = math.sqrt(2.0 * prof.brake * max(known - 0.05, 0.0)) + 0.05
            if self.v_limit is not None:
                cands[self.limit_reason or "obstacle"] = max(float(self.v_limit), 0.0)
            if self.track_cap is not None:          # [T] blurred picture, undecided hypotheses, sharp corner, rejoin
                cands[self.track_cap[1]] = max(float(self.track_cap[0]), 0.0)
        limit = min(cands, key=cands.get)
        v = cands[limit]
        factor, why = 1.0, ""
        if not nitro:
            conf = float(res.conf) if (res is not None and not memory and res.found) else 0.5
            if not math.isfinite(conf):     # (a detector glitch must not poison the smoothed factor for good)
                conf = 0.0
            lo = prof.min_conf
            target_f = prof.unsure_floor + (1.0 - prof.unsure_floor) * clamp((conf - lo) / max(0.85 - lo, 1e-3), 0, 1)
            self.conf_f += 0.3 * (target_f - self.conf_f)
            off = self._offset_here(ref)
            f_off = clamp(1.0 - (off - 0.04) / 0.20, 0.6, 1.0)
            junction = self.map.last is not None and self.map.last.get("junction") is not None \
                and self.map.last["junction"] < 0.5 and not memory
            for f, name in ((self.conf_f, "unsure line"), (f_off, "off the line"),
                            (0.6 if junction else 1.0, "junction"),
                            (prof.memory_factor if memory else 1.0, "memory"), extra):
                if f < 0.97 and f < factor:
                    why = name
                factor *= f
        if why and limit == "cruise":
            limit = why
        v *= factor
        up, down = prof.accel * dt, 2.0 * prof.decel * dt
        if self.v_plan is None:
            self.v_plan = v
        hard = self.v_limit is not None and v <= float(self.v_limit) + 1e-6 and limit == (self.limit_reason or "obstacle")
        if hard:
            self.v_plan = min(self.v_plan + up, v)
        else:
            self.v_plan = clamp(v, self.v_plan - down, self.v_plan + up)
        if nitro:
            self.v_plan = v
        return self.v_plan, ("nitro" if nitro else limit)

    def _offset_here(self, ref):
        """How far the line is beside the car's front axle (m)."""
        P = ref["P"]
        if len(P) < 2:
            return 0.0
        front = np.array([0.0, self.shift])
        j, _, q, _ = project(P, front)
        t = P[j + 1] - P[j]
        t = t / max(math.hypot(*t), 1e-9)
        return abs(float((front[0] - q[0]) * t[1] - (front[1] - q[1]) * t[0]))   # sideways, end piece extended

    def _plan(self, ref, target, look, kappa, v, limit, now, res, memory, cfg, prof, **extra):
        P = ref["P"]
        seen = P[~ref["pred"]]
        step = max(1, len(seen) // 12)
        ts = self.map.last["ts"] if self.map.last else now
        plan = {"path": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in seen[::step]],
                "target": [round(target[0], 3), round(target[1], 3)], "look": round(look, 3),
                "kappa": round(kappa, 2), "v": round(v, 2), "limit": limit,
                "latency": round((now - ts) * 1000), "shift": round(self.shift, 3),
                "gaps": [list(g) for g in getattr(res, "gaps_m", [])] if res is not None and not memory else [],
                "model": self.name, "safety": prof.summary(), "conf": self.confidence(),
                "map": {"n": int(len(self.map.P)), "status": self.status, "rejected": self.map.stats["rejected"]}}
        pred = P[ref["pred"]]
        if len(pred):
            plan["predicted"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in pred[::max(1, len(pred) // 6)]]
        plan.update(extra)
        return plan


# =====================================================================================================================
class PursuitModel(PathFollower):
    """The original path follower (pure pursuit + speed plan), driven through the safety knob, sharing the map's
    odometry (so switching to it while driving is seamless). At 50 % safety it behaves exactly like PathFollower."""
    name = "pursuit"

    def __init__(self, linemap=None):
        self.map = linemap if linemap is not None else LineMap()
        self.tracking = attach(self.map)     # [T] shared with the other models of the same map
        self.prof = None
        self.status = ""
        self.cpu_ms = 0.0
        self.conf_last = 0.0
        super().__init__()

    # the dead-reckoning state lives in the shared odometry (assignments by PathFollower.reset are ignored)
    hist = property(lambda self: self.map.odo.hist, lambda self, v: None)
    poses = property(lambda self: self.map.odo.poses, lambda self, v: None)
    pose = property(lambda self: self.map.odo.pose, lambda self, v: None)
    v_now = property(lambda self: self.map.odo.v_now, lambda self, v: None)

    def reset(self):
        PathFollower.reset(self)
        self.map.reset()
        self.tracking.reset()

    def activate(self, prev, now=None):
        PathFollower.reset(self)                 # own following state only: the map and odometry are kept
        m = self.map
        if prev is not None:
            self.steer = float(getattr(prev, "steer", 0.0))
            self.target_steer = float(getattr(prev, "target_steer", self.steer))
            self.v_plan = getattr(prev, "v_plan", None)
            self.last_sign = getattr(prev, "last_sign", 0)
            self.v_limit = getattr(prev, "v_limit", None)
            self.limit_reason = getattr(prev, "limit_reason", "")
        if not m.empty():
            self.trail = [(float(x), float(z)) for x, z in m.P]
        if m.last is not None:
            self.path = (m.last["pts"], m.last["z_span"], m.last["ts"], m.last["coef"])
            self.leaves_view = m.last.get("end_in_view") is False
            self.last_id = m.last_id
            if now is not None and m.now_seen is not None and now - m.now_seen > 0.15:
                self.lost_since = m.now_seen

    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        self.map.observe(now, dt, cfg, left_pct, right_pct, steer)

    def expected_line(self):
        p = self.prof
        return self.map.expected_line(None, p.predict_m if p else 0.30, p.forget_s if p else 3.0)

    def confidence(self):
        return self.map.confidence(None, self.prof.forget_s if self.prof else 3.0)

    def update(self, res, cfg, now, dt, nitro=False):
        t0 = time.perf_counter()
        prof = self.prof = safety_profile(cfg)
        # the knob's values for the constants PathFollower keeps as class attributes
        self.GATE_BASE, self.GATE_PER_S = prof.gate_base, prof.gate_per_s
        self.REJECTS_BEFORE_RELOCK, self.BRAKE_DECEL = prof.relock_rejects, prof.brake
        self.CONF_FLOOR, self.MEMORY_FACTOR = prof.unsure_floor, prof.memory_factor
        trk = self.tracking
        res = trk.pre(self, res, cfg, prof, now, dt)             # [T] which candidate of the frame is the line
        self.status = trk.after_ingest(self, self.map.ingest(res, cfg, prof, now), cfg, prof, now)   # the shared map
        self.map.tick(dt)
        self.map.prune(now, prof)
        cap, ext = trk.speed_cap(res, cfg, prof), (self.v_limit, self.limit_reason)
        if cap is not None and (self.v_limit is None or cap[0] < float(self.v_limit)):
            self.v_limit, self.limit_reason = cap           # [T] this layer's limit, like an obstacle's (this tick only)
        out = PathFollower.update(self, res, CfgView(cfg, prof), now, dt, nitro)
        self.v_limit, self.limit_reason = ext
        out = trk.post(self, out, res, cfg, prof, now, dt)       # [T] recovery, sharp corners, smooth guide mode
        self.conf_last = self.confidence()
        self.cpu_ms = 0.9 * self.cpu_ms + 0.1 * (time.perf_counter() - t0) * 1000.0
        if out.plan:
            out.plan.update({"model": self.name, "safety": prof.summary(), "conf": self.confidence(),
                             "cpu_ms": round(self.cpu_ms, 2),
                             "map": {"n": int(len(self.map.P)), "status": self.status,
                                     "rejected": self.map.stats["rejected"]}})
        return out


# =====================================================================================================================
class StanleyModel(MapPilot):
    """Stanley controller on the map: steer = heading error + atan(k * cross-track / (v + v0)) + curvature feed-forward.

    The cross-track error is measured at the FRONT axle (where the camera is and where the tape must stay), on the
    map: the front axle is in the camera's blind zone, so it is the memory of the line that tells where it is.
    A short preview (where the front axle will be after the servo / camera delay) replaces the derivative term."""
    name = "stanley"
    K_E = 2.5            # 1/s, cross-track gain
    V_SOFT = 0.25        # m/s, softening at low speed
    PREVIEW_S = 0.20     # s of travel the heading and curvature are read ahead
    FF = 1.0             # curvature feed-forward

    def _control(self, ref, res, cfg, prof, now, dt, nitro, memory):
        P = ref["P"]
        geo = self._geometry(ref)
        v = max(self.map.odo.v_now, 0.0)
        L = self.shift if self.shift else 0.10           # wheel-speed steering: a virtual front point 10 cm ahead
        front = np.array([0.0, L])
        j, u, q, _ = project(P, front)
        t = tangents(P)
        tj = (1.0 - u) * t[j] + u * t[j + 1]
        e = float((front - q) @ np.array([tj[1], -tj[0]]))          # + = front axle right of the line
        s_all = arc(P)
        s_q = s_all[j] + u * (s_all[j + 1] - s_all[j])
        s_prev = s_q + max(v, 0.08) * self.PREVIEW_S
        i_prev = int(np.clip(np.searchsorted(s_all, s_prev), 0, len(P) - 1))
        head = math.atan2(t[i_prev, 0], t[i_prev, 1])               # line heading ahead (+ = right)
        # curvature of the line around the preview point
        k_geo = 0.0
        if len(geo[1]) >= 3:
            sel = (geo[1] >= s_prev - 0.05 - (s_q - geo[1][0] if len(geo[1]) else 0)) & (geo[1] <= s_prev + 0.10)
            k_geo = float(np.median(geo[2][sel])) if sel.any() else 0.0
        delta = head + math.atan2(-self.K_E * e, v + self.V_SOFT) + self.FF * math.atan(k_geo * L)
        dmax = math.radians(float(cfg["steer_max_deg"])) if cfg["steer_mode"] == "servo" else math.radians(60)
        delta = clamp(delta, -dmax, dmax)
        kappa = math.tan(delta) / (wheelbase(cfg) if cfg["steer_mode"] == "servo" else L)
        if abs(e) > 0.02:
            self.last_sign = -1 if e > 0 else 1
        f_err = clamp(1.0 - 2.5 * max(abs(e) - 0.02, 0.0) - 0.4 * max(abs(head) - 0.15, 0.0), 0.5, 1.0)
        v_plan, limit = self._plan_speed(ref, geo, res, cfg, prof, dt, nitro, memory, kappa, (f_err, "tracking error"))
        vmax = float(cfg["car_speed_mps"])
        v_pct = clamp(v_plan / vmax * 100.0, float(cfg["min_drive"]), 100.0)
        steer = self._steer_out(kappa_to_steer(kappa, cfg, v_pct), cfg, dt)
        target = (float(q[0]), float(q[1]))
        plan = self._plan(ref, target, L, kappa, v_plan, limit, now, res, memory, cfg, prof,
                          xtrack_cm=round(e * 100, 1), head_deg=round(math.degrees(head), 1))
        return AutoOutput(steer, v_pct, "memory" if memory else "follow", plan=plan)


# =====================================================================================================================
class PredictiveModel(MapPilot):
    """Sampling model-predictive control on the map (see the module docstring).

    Candidates: the steering target u1 for the first half of the horizon and u2 for the second half, each in 9 values
    from full left to full right plus the current command (100 profiles), at the speed plan's limit; then the 3 best
    profiles again at 0.8 and 0.6 x that speed (speed and steering chosen jointly, 106 rollouts). Each one is rolled out with the bicycle model (wheel-speed model in differential mode) and the servo
    rate limit, starting from the steering really applied. Cost, per candidate:
      * sideways distance of the front axle to the line (weighted by the map's confidence; predicted line counts half),
      * heading difference with the line,
      * running past the end of the known line (seen + predicted),
      * losing the line from the camera's view at the end of the horizon,
      * steering changes (smoothness), sideways acceleration above the profile's limit,
      * minus a small reward for speed (progress).
    numpy-vectorised (the cost on every other step, against <= 36 reference points); re-planned on every new camera
    frame (and at least every REPLAN_S without one, or when the speed limit drops), otherwise the last plan is kept.
    [T3] It used to re-plan every other 50 Hz tick: ~90 % of the control tick's CPU (3.4 ms mean / 6.1 ms p95 on the
    dev machine, ~3x that on the Pi: over the 20 ms budget at p95), for plans that only change when the camera
    brings news (6-15 frames per second); between frames the steering still slews and the speed limit applies."""
    name = "predictive"
    HORIZON_S = 0.8
    HORIZON_M = 0.40     # ... but at least this much travel (slow car: a bend needs planning over its length)
    N_STEPS = 16
    VIEW_M = 0.15        # the point at the bottom of the camera view (beyond the front axle) is also scored ...
    W_POINTS = (0.6, 1.0, 1.0)   # ... weights of the rear wheel, the front axle and that view point
    REPLAN_S = 0.12      # [T3] re-plan at least this often without a new frame (was every other tick)
    N_U = 9
    SPEEDS = (1.0, 0.8, 0.6)
    E0 = 0.03            # m: sideways error scale
    H0 = 0.30            # rad: heading error scale
    W_HEAD = 0.25
    W_SMOOTH = 0.6
    W_END = 30.0
    W_VIS = 2.0
    W_LAT = 4.0
    W_SPEED = 1.0
    MAX_REF = 36         # reference points used (decimated, the sideways error uses the tangent)

    def _reset_own(self):
        super()._reset_own()
        self.best = None          # (u1, u2, v, cost, mean error)
        self.ticks = 0
        self.last_frame = None
        self.plan_t, self.plan_vcap = -1e9, None

    def _control(self, ref, res, cfg, prof, now, dt, nitro, memory):
        geo = self._geometry(ref)
        v_cap, limit = self._plan_speed(ref, geo, res, cfg, prof, dt, nitro, memory,
                                        float(steer_to_kappa(self.steer, cfg, max(self.map.odo.v_now, 0.05)
                                                             / float(cfg["car_speed_mps"]) * 100.0)))
        fid = self.map.last_id
        self.ticks += 1
        dropped = self.plan_vcap is not None and v_cap < 0.8 * self.plan_vcap
        if self.best is None or fid != self.last_frame or now - self.plan_t >= self.REPLAN_S or dropped:
            self.best = self._optimise(ref, cfg, prof, v_cap, nitro)
            self.ticks, self.last_frame, self.plan_t, self.plan_vcap = 0, fid, now, v_cap
        u1, u2, v, cost, err = self.best
        vmax = float(cfg["car_speed_mps"])
        v = min(v, v_cap) if not nitro else v_cap
        v_pct = clamp(v / vmax * 100.0, float(cfg["min_drive"]), 100.0)
        steer = self._steer_out(u1, cfg, dt, smooth=False)
        kappa = float(steer_to_kappa(u1, cfg, v_pct))
        if abs(u1) > 0.05:
            self.last_sign = 1 if u1 > 0 else -1
        target, look = self._target_on_arc(ref, kappa, max(v, 0.1) * self.HORIZON_S / 2 + self.shift)
        plan = self._plan(ref, target, look, kappa, v, limit if v >= v_cap - 1e-6 else "best plan", now, res, memory,
                          cfg, prof, mpc={"u1": round(u1, 2), "u2": round(u2, 2), "cost": round(cost, 2),
                                          "err_cm": round(err * 100, 1)})
        return AutoOutput(steer, v_pct, "memory" if memory else "follow", plan=plan)

    def _target_on_arc(self, ref, kappa, dist):
        """A point on the reference about `dist` away (for the UI's look-ahead drawing)."""
        P = ref["P"]
        d = np.hypot(P[:, 0], P[:, 1])
        i = np.nonzero(d >= dist)[0]
        q = P[i[0]] if i.size else P[-1]
        return (float(q[0]), float(q[1])), float(dist)

    def _optimise(self, ref, cfg, prof, v_cap, nitro):
        """Two stages: the steering profiles at the planned speed, then the speeds for the 3 best profiles."""
        P, conf, pred = ref["P"], ref["conf"], ref["pred"]
        keep = P[:, 1] > -0.02
        P, conf, pred = P[keep], conf[keep], pred[keep]
        if len(P) > self.MAX_REF:
            idx = np.unique(np.linspace(0, len(P) - 1, self.MAX_REF).astype(int))
            P, conf, pred = P[idx], conf[idx], pred[idx]
        T = tangents(P)
        r = {"P": P, "T": T, "theta": np.arctan2(T[:, 0], T[:, 1]),
             "w": np.clip(conf / 0.5, 0.25, 1.0) * np.where(pred, 0.5, 1.0), "S": P[~pred]}
        grid = np.linspace(-1.0, 1.0, self.N_U)
        us = np.unique(np.r_[grid, round(self.steer, 3)])
        U1, U2 = (g.ravel() for g in np.meshgrid(us, us, indexing="ij"))
        v0 = max(v_cap, 0.02)
        J, err = self._score(r, cfg, prof, U1, U2, np.full(len(U1), v0), v_cap)
        if nitro or len(self.SPEEDS) < 2:
            b = int(np.argmin(J))
            return float(U1[b]), float(U2[b]), v0, float(J[b]), float(err[b])
        top = np.argsort(J)[:3]
        f = np.array(self.SPEEDS[1:])
        U1b, U2b = np.repeat(U1[top], len(f)), np.repeat(U2[top], len(f))
        Vb = np.tile(np.maximum(v_cap * f, 0.02), len(top))
        Jb, errb = self._score(r, cfg, prof, U1b, U2b, Vb, v_cap)
        U1a, U2a = np.r_[U1[top], U1b], np.r_[U2[top], U2b]
        Va, Ja, erra = np.r_[np.full(len(top), v0), Vb], np.r_[J[top], Jb], np.r_[err[top], errb]
        b = int(np.argmin(Ja))
        return float(U1a[b]), float(U2a[b]), float(Va[b]), float(Ja[b]), float(erra[b])

    def _score(self, r, cfg, prof, U1, U2, V, v_cap):
        """Roll the candidates out and score them against the reference r. Returns (cost, rms sideways error)."""
        P, T = r["P"], r["T"]
        M = len(P)
        servo = cfg["steer_mode"] == "servo"
        vmax = float(cfg["car_speed_mps"])
        L = wheelbase(cfg)
        Lf = self.shift if self.shift else 0.10
        C = len(V)
        n = self.N_STEPS
        h = max(self.HORIZON_S, self.HORIZON_M / max(float(np.max(V)), 0.05)) / n
        slew = float(cfg["steer_slew"]) * h
        dmax = math.radians(float(cfg["steer_max_deg"]))
        v_pct = np.clip(V / vmax * 100.0, float(cfg["min_drive"]), 100.0)
        x, z, th = np.zeros(C), np.zeros(C), np.zeros(C)
        d = np.full(C, float(self.steer))
        ev = list(range(1, n, 2))                   # the cost is evaluated on every other step
        offs = (-Lf if self.shift else -0.0, 0.0, self.VIEW_M) if self.shift else (0.0, self.VIEW_M)
        wts = self.W_POINTS if self.shift else self.W_POINTS[1:]
        F = np.empty((C, len(ev), len(offs), 2))
        TH = np.empty((C, len(ev)))
        KAP = np.empty((C, n))
        e = 0
        for k in range(n):
            u = U1 if k < n // 2 else U2
            d = d + np.clip(u - d, -slew, slew)
            kap = np.tan(d * dmax) / L if servo else steer_to_kappa(d, cfg, v_pct)
            om = V * kap
            mid = th + om * h / 2.0
            x = x + V * h * np.sin(mid)
            z = z + V * h * np.cos(mid)
            th = th + om * h
            KAP[:, k] = kap
            if k in ev:
                sn, cs = np.sin(th), np.cos(th)
                for q, off in enumerate(offs):          # rear wheel, front axle, bottom of the camera view
                    F[:, e, q, 0] = x + (Lf + off) * sn
                    F[:, e, q, 1] = z + (Lf + off) * cs
                TH[:, e] = th
                e += 1
        m = len(ev)
        nq = len(offs)
        Fp = F.reshape(-1, 2)
        d2 = (Fp[:, 0:1] - P[None, :, 0]) ** 2 + (Fp[:, 1:2] - P[None, :, 1]) ** 2
        i = d2.argmin(1)
        dx, dz = Fp[:, 0] - P[i, 0], Fp[:, 1] - P[i, 1]
        lat_all = (dx * T[i, 1] - dz * T[i, 0]).reshape(C, m, nq)   # sideways offset from the line
        along = dx * T[i, 0] + dz * T[i, 1]
        past_end = np.where(i == M - 1, np.maximum(along, 0.0), 0.0).reshape(C, m, nq)
        iq = i.reshape(C, m, nq)
        before = np.where(iq[..., -1:] == 0, np.maximum(-along.reshape(C, m, nq)[..., -1:], 0.0), 0.0)
        ifr = iq[:, :, 1 if self.shift else 0]                       # front axle
        lat = lat_all[:, :, 1 if self.shift else 0]
        dth = (TH - r["theta"][ifr] + math.pi) % (2 * math.pi) - math.pi
        wk = np.linspace(0.5, 1.0, m)[None, :, None]
        wr = r["w"][iq]
        wq = np.asarray(wts)[None, None, :]
        J = (wk * wr * wq * (lat_all / self.E0) ** 2).sum(2).mean(1) / float(np.sum(wts))
        J += self.W_HEAD * (wk[..., 0] * wr[:, :, 1 if self.shift else 0] * (dth / self.H0) ** 2).mean(1)
        J += 2.0 * self.W_END * ((past_end[:, :, :2] ** 2).sum((1, 2)) + (before ** 2).sum((1, 2)))
        cur = float(self.steer)
        J += self.W_SMOOTH * ((U1 - cur) ** 2 + 0.5 * (U2 - U1) ** 2)
        a_lat = V[:, None] ** 2 * np.abs(KAP)
        J += self.W_LAT * (np.maximum(a_lat - prof.lat_accel, 0.0) ** 2).mean(1)
        J -= self.W_SPEED * V / max(v_cap, 1e-3)
        # keep the line in the camera's view: at the end of the horizon, is any SEEN line point in the field of view?
        S = r["S"]
        if self.map.cam is not None and len(S) >= 2:
            z_near, z_far, half, _ = self.map.cam
            S = S[:: max(1, len(S) // 12)]
            ce, se = np.cos(th), np.sin(th)
            dxe = S[None, :, 0] - x[:, None]
            dze = S[None, :, 1] - z[:, None]
            Xe = dxe * ce[:, None] - dze * se[:, None]
            Ze = dxe * se[:, None] + dze * ce[:, None] - self.shift
            vis = (Ze > z_near) & (Ze < z_far + 0.3) & (np.abs(Xe) < Ze * math.tan(half) + 0.03)
            ahead_any = (Ze > z_near).any(1)
            J += self.W_VIS * (~vis.any(1) & ahead_any)
        return J, np.sqrt((lat ** 2).mean(1))


# =====================================================================================================================
class HybridModel(PredictiveModel):
    """Predictive steering where it is best (straights, S-bends, holes, glare: smooth and precise), and the map-based
    pure pursuit where IT is best: a tight bend or a sharp corner ahead (radius under ~40 cm), where the tape quickly
    leaves the camera's view and aiming from the rear wheel along the line's extension keeps it in sight. Pursuit also
    takes over when the plan is poor (too little line ahead, or no candidate stays near the line). The weight of the
    pursuit moves at most 4 per second, so the hand-over is never a jolt."""
    name = "hybrid"
    POOR_ERR = 0.05      # m: rms sideways error of the best plan above which pursuit takes over
    MIN_AHEAD = 0.15     # m of line needed beyond the front axle to trust the plan
    K_TIGHT = 2.5        # 1/m: a bend tighter than this (radius 40 cm) within ...
    TIGHT_WITHIN = 0.45  # ... this distance beyond the front axle is driven by pursuit
    SEEN_AHEAD = 0.25    # m: a line leaving the view with less than this seen ahead of the front axle: pursuit
    # the plan only has to be good on smooth lines (tight bends are pursuit's job): a shorter, front-axle-heavy
    # horizon is more precise there (S-bend rms error 1.0 cm instead of 2.5 cm in the simulator)
    HORIZON_M = 0.20
    W_POINTS = (0.2, 1.0, 0.3)

    def _reset_own(self):
        super()._reset_own()
        self.w_pp = 0.0

    def _control(self, ref, res, cfg, prof, now, dt, nitro, memory):
        out = PredictiveModel._control(self, ref, res, cfg, prof, now, dt, nitro, memory)
        u1, u2, v, cost, err = self.best
        P = ref["P"]
        ahead = float(P[:, 1].max()) - self.shift
        geo = self._geometry(ref)
        near = (geo[1] > 0) & (geo[1] <= self.shift + self.TIGHT_WITHIN)
        tight = bool(near.any() and float(np.abs(geo[2][near]).max()) > self.K_TIGHT)
        seen = P[~ref["pred"]]
        leaving = ref["leaves_view"] and (len(seen) == 0 or float(seen[:, 1].max()) - self.shift < self.SEEN_AHEAD)
        poor = ahead < self.MIN_AHEAD or err > self.POOR_ERR or tight or leaving
        goal = 1.0 if poor else 0.0
        self.w_pp += clamp(goal - self.w_pp, -4.0 * dt, 4.0 * dt)
        if self.w_pp > 1e-3:
            kappa_pp, target, look = self._pursuit_kappa(ref, geo, cfg, prof, max(self.map.odo.v_now, 0.0))
            s_pp = kappa_to_steer(kappa_pp, cfg, out.speed)
            s = (1.0 - self.w_pp) * u1 + self.w_pp * s_pp
            # undo the step PredictiveModel already took, then take the blended one
            self.steer = self._prev_steer
            out.steer = self._steer_out(s, cfg, dt, smooth=False)
            out.plan["target"] = [round(target[0], 3), round(target[1], 3)]
            out.plan["look"] = round(look, 3)
            out.plan["kappa"] = round(float(steer_to_kappa(s, cfg, out.speed)), 2)
        out.plan["pursuit_w"] = round(self.w_pp, 2)
        return out

    def _steer_out(self, s_raw, cfg, dt, smooth=True):
        self._prev_steer = self.steer
        return MapPilot._steer_out(self, s_raw, cfg, dt, smooth)


# =====================================================================================================================
class CautiousModel(MapPilot):
    """Slow, strict, and "stop and look" when unsure. For very bad lighting (glare everywhere, a worn tape).

    * It drives at the safety profile of max(auto_safety, 80 %): slow, strict detection gate, short memory.
    * Steering: pure pursuit on the map (the simplest, most predictable geometry).
    * Unsure = detections rejected or missing for a moment while the line should be in view, the map's confidence
      below `look_conf`, or a lot of glare. Then it STOPS (steering held) and looks: it drives on only after 3
      confident detections in a row that agree with the map. If none comes within `memory_s` + 2 s: line lost.
    * A line that leaves the picture in a bend, or a hole in the tape the map has already seen across, is not
      "unsure": the car creeps on along the remembered (and predicted) line, up to 30 cm, until the tape is seen again;
      it stops and looks if it is not."""
    name = "cautious"
    MIN_SAFETY = 80.0
    UNSURE_S = 0.15
    CREEP_M = 0.30
    NEED_GOOD = 3

    def _reset_own(self):
        super()._reset_own()
        self.looking = False
        self.look_since = None
        self.good = 0
        self.unsure_since = None
        self.creep_from = None
        self.looks = 0

    def profile(self, cfg):
        return safety_profile(cfg, max(float(cfg["auto_safety"]), self.MIN_SAFETY))

    def _step(self, res, cfg, prof, now, dt, nitro):
        m = self.map
        if self.looking:
            if m.end_frames >= 5:
                return AutoOutput(0.0, 0.0, "end", stop=True)
            confident = (self.status in ("accepted", "stub") and res is not None
                         and res.conf >= prof.min_conf + 0.1)
            if self.status != "none":
                self.good = self.good + 1 if confident else 0
            if self.good >= self.NEED_GOOD:
                self.looking, self.unsure_since, self.creep_from = False, None, None
            elif now - self.look_since > prof.memory_s + 2.0:
                return AutoOutput(0.0, 0.0, "lost", stop=True)
            else:
                self.v_plan = 0.0
                plan = {"model": self.name, "safety": prof.summary(), "conf": self.confidence(),
                        "limit": "stop and look", "looking": round(now - self.look_since, 1)}
                return AutoOutput(self.steer, 0.0, "look", plan=plan)
        if m.now_seen is not None and now - m.now_seen > prof.memory_s and not self.looking:
            return self._start_look(now, prof)
        return MapPilot._step(self, res, cfg, prof, now, dt, nitro)

    def _start_look(self, now, prof):
        self.looking, self.look_since, self.good = True, now, 0
        self.looks += 1
        self.v_plan = 0.0
        return AutoOutput(self.steer, 0.0, "look", plan={"model": self.name, "safety": prof.summary(),
                                                           "conf": self.confidence(), "limit": "stop and look"})

    def _search(self, cfg, prof, now, dt, creep=False):
        # never search blindly: stop and look instead
        return self._start_look(now, prof)

    def _control(self, ref, res, cfg, prof, now, dt, nitro, memory):
        m = self.map
        conf = self.confidence()
        # the line is momentarily not seen, but the map knows where it goes: it leaves the picture in a bend, or a
        # confident remembered line lies ahead of the front axle (a hole in the tape, seen across from further away)
        P, C = ref["P"], ref["conf"]
        ahead = (~ref["pred"]) & (P[:, 1] > self.shift + 0.02) & (C >= 0.12)
        known_ahead = float(arc(P[ahead])[-1]) if ahead.sum() >= 2 else 0.0
        bends_out = memory and (ref["leaves_view"] or known_ahead >= 0.15) \
            and m.status in ("missing", "none", "stub", "accepted")
        bad = (self.status == "rejected" or m.rejects >= 1 or m.clutter > 0.3
               or (memory and not bends_out) or conf < prof.look_conf)
        if bends_out and not (self.status == "rejected" or m.rejects >= 1):
            if self.creep_from is None:
                self.creep_from = m.odo.distance
            if m.odo.distance - self.creep_from > self.CREEP_M:
                return self._start_look(now, prof)
            bad = False
        elif not memory:
            self.creep_from = None
        if bad:
            self.unsure_since = self.unsure_since if self.unsure_since is not None else now
            if now - self.unsure_since > self.UNSURE_S:
                return self._start_look(now, prof)
        else:
            self.unsure_since = None
        geo = self._geometry(ref)
        kappa, target, look = self._pursuit_kappa(ref, geo, cfg, prof, max(m.odo.v_now, 0.0))
        if abs(target[0]) > 0.02:
            self.last_sign = 1 if target[0] > 0 else -1
        v, limit = self._plan_speed(ref, geo, res, cfg, prof, dt, nitro, memory, kappa)
        vmax = float(cfg["car_speed_mps"])
        v_pct = clamp(v / vmax * 100.0, float(cfg["min_drive"]), 100.0)
        steer = self._steer_out(kappa_to_steer(kappa, cfg, v_pct), cfg, dt)
        plan = self._plan(ref, target, look, kappa, v, limit, now, res, memory, cfg, prof, looks=self.looks)
        return AutoOutput(steer, v_pct, "memory" if memory else "follow", plan=plan)


from .atlas.pilot import AtlasPilot  # noqa: E402  (the December 2026 model: its own vision, map and head control)

MODELS = {"pursuit": PursuitModel, "stanley": StanleyModel, "predictive": PredictiveModel,
          "cautious": CautiousModel, "hybrid": HybridModel, "atlas": AtlasPilot}


# =====================================================================================================================
class ModelBank:
    """All the models, sharing one line map; `select(cfg)` returns the one chosen by `auto_model`.

    core keeps `self.pilot = bank.select(...)` (so the obstacle code and observe() talk to the active model).
    Switching while driving: the new model takes the steering, the planned speed, the obstacle limit and the map
    from the old one (`activate`). The bank also implements the pilot interface itself (it forwards to the active
    model), which is handy in the simulator and the tests."""

    def __init__(self, default=DEFAULT_MODEL):
        self.map = LineMap()
        self.tracking = attach(self.map)     # [T] one tracking layer for all the models
        self.models = {name: cls(self.map) for name, cls in MODELS.items()}
        self.name = default if default in self.models else DEFAULT_MODEL
        self.active = self.models[self.name]
        self.switches = 0

    def select(self, cfg, now=None, vodo=None):
        """The model to drive with now (switches if the Param changed). `vodo`: [A]'s visual odometry, if any."""
        if vodo is not None:
            try:
                if hasattr(vodo, "speed_at") and now is not None:
                    speed, moving = vodo.speed_at(now), vodo.moving_at(now)
                else:
                    speed, moving = getattr(vodo, "speed_mps", None), getattr(vodo, "moving", None)
                self.map.odo.measured(speed, moving, now, now)
            except Exception:       # the visual odometry must never stop the autopilot
                self.map.odo.measured(None)
        try:
            name = cfg["auto_model"]
        except KeyError:
            name = self.name
        if name in self.models and name != self.name:
            new = self.models[name]
            new.activate(self.active, now)
            self.active, self.name = new, name
            self.switches += 1
        return self.active

    def owns(self, pilot):
        return any(pilot is m for m in self.models.values())

    def describe(self, cfg):
        """For the UI (state snapshot): chosen model, safety knob and the cruise speed it gives, line confidence."""
        try:
            prof = safety_profile(cfg)
            chosen = cfg["auto_model"]
        except KeyError:
            return {}
        return {"model": chosen, "active": self.name, "models": list(MODEL_NAMES), "safety": round(prof.pct),
                "cruise": round(prof.cruise_pct, 1), "v": round(prof.cruise_mps, 2),
                "conf": round(float(getattr(self.active, "conf_last", 0.0)), 2),   # (computed on the control thread)
                # [T] speed mode: the mode, whether the user's own speed overrides it, the recommended guide pace
                "mode": prof.mode, "override": bool(prof.override), "modes": ["guide", "normal", "race"],
                "guide_v": round(float(cfg["guide_speed_mps"]), 2), "vmax": round(float(cfg["car_speed_mps"]), 2),
                "override_v": round(float(cfg["speed_override_mps"]), 2)}

    # -- the pilot interface, forwarded ----------------------------------------------------------------------
    def reset(self):
        self.active.reset()

    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        self.active.observe(now, dt, cfg, left_pct, right_pct, steer)

    def update(self, res, cfg, now, dt, nitro=False):
        return self.select(cfg, now).update(res, cfg, now, dt, nitro)

    def expected_line(self):
        return self.active.expected_line()

    def confidence(self):
        return self.active.confidence()

    @property
    def v_limit(self):
        return self.active.v_limit

    @v_limit.setter
    def v_limit(self, v):
        self.active.v_limit = v

    @property
    def limit_reason(self):
        return self.active.limit_reason

    @limit_reason.setter
    def limit_reason(self, v):
        self.active.limit_reason = v

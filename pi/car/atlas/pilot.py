"""ATLAS pilot: steering and speed from the map's path (control thread, 50 Hz).

Three numbers set by the user, nothing else:
    Safety (auto_safety, 0..100 %)       how careful: 0 = trusts the map, late braking; 100 = slow in bends, stops
                                         early, needs a well-seen line
    Top speed (atlas_max_speed, %)       never faster than this
    Slowest speed (atlas_min_speed, %)   the motors stall below it: when the plan asks for less, the car stops for a
                                         moment, looks, and goes on ("stop and look")

Steering: pure pursuit on the path of the map (the path lives on the floor, so the delay of the camera is already
taken care of: every frame was put on the map where the car WAS when it was taken; only the actuators' delay is
predicted). Aim point further at speed, closer in tight bends.

Speed (m/s), the smallest of:
    top speed;
    bends ahead:        v <= sqrt(a_lat / curvature), braking in time for them (a_dec); a bend near the car's
                        tightest turn: the slowest speed;
    what is known:      the car must be able to stop within the line it has really SEEN (predicted pieces count for
                        little): v <= sqrt(2 a_brake (known length - margin));
    how sure:           low confidence of the path, the car far off the line: slower;
    the head is away:   (a glance up) only as far as the well-known line reaches.

States: look (engaged, no line yet, or lost: stopped, the head sweeps) -> follow -> end (the line ends: stop)
        / search (backing up a little after a fruitless look) / lost (give up: autopilot off).
"""
import math
import time

import numpy as np

from ..controller import AutoOutput


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _lerp(s, a, b):
    return a + (b - a) * s


class _HeadShim:
    """What core expects from `pilot.tracking` (events to show; ATLAS drives the head itself: see core)."""

    def __init__(self):
        self.head_request = None
        self._events = []

    def reset(self):
        self.head_request = None
        self._events = []

    def pop_events(self):
        ev, self._events = self._events, []
        return ev

    def event(self, kind, text, level="info", sfx=None):
        self._events.append((kind, text, level, sfx))

    def log_row(self, vector=0.0):
        return {}

    def snapshot(self, now=None):
        return {}


class AtlasPilot:
    name = "atlas"
    LOOK_S = 5.0              # head sweep without finding the line, before backing up
    REVERSE_M = 0.18
    ACT_DELAY_S = 0.08        # steering servo + motors

    def __init__(self, linemap=None):
        from ..linemap import LineMap
        self.map = linemap if linemap is not None else LineMap()
        self.engine = None                 # AtlasEngine, set by core
        self.tracking = _HeadShim()
        self.v_limit = None
        self.limit_reason = ""
        self._reset_own()

    v_now = property(lambda self: self.map.odo.v_now)

    def _reset_own(self):
        self.steer = 0.0
        self.target_steer = 0.0
        self.v_plan = 0.0
        self.last_sign = 0
        self.conf_last = 0.0
        self.state = "look"
        self.look_since = None
        self._lost_told = False
        self.rev_from = None
        self.retries = 0
        self.followed = False
        self.end_since = None
        self.end_at = None
        self.end_last = None
        self.end_hits = 0
        self.end_sure = False
        self.glance_t = None
        self.cpu_ms = 0.0
        self.head_target = None
        self.status = ""
        self.stopped_since = None
        self._ahead = None

    # -- life cycle ---------------------------------------------------------------------------------------------
    def reset(self):
        """Autopilot engaged: start from a clean map."""
        self.map.reset()
        self.tracking.reset()
        self._reset_own()
        if self.engine is not None:
            self.engine.request_reset()

    def activate(self, prev, now=None):
        self._reset_own()
        if prev is not None:
            self.steer = float(getattr(prev, "steer", 0.0))
            self.v_plan = getattr(prev, "v_plan", 0.0) or 0.0
            self.v_limit = getattr(prev, "v_limit", None)
            self.limit_reason = getattr(prev, "limit_reason", "")

    def observe(self, now, dt, cfg, left_pct, right_pct, steer=0.0):
        self.map.observe(now, dt, cfg, left_pct, right_pct, steer)

    def expected_line(self):
        a = self._ahead
        return None if a is None else a.copy()

    def confidence(self):
        return self.conf_last

    # -- helpers ------------------------------------------------------------------------------------------------
    @staticmethod
    def knobs(cfg):
        s = _clamp(float(cfg["auto_safety"]) / 100.0, 0.0, 1.0)
        return {
            "s": s,
            "a_lat": _lerp(s, 1.10, 0.30),          # m/s2 sideways in bends
            "a_dec": _lerp(s, 1.00, 0.40),          # planned braking for a bend
            "a_brake": _lerp(s, 1.60, 0.60),        # braking to stop within the known line
            "a_acc": _lerp(s, 0.90, 0.30),
            "margin": _lerp(s, 0.04, 0.14),         # m kept in reserve when stopping within the known line
            "pred_credit": _lerp(s, 0.80, 0.15),    # how much a predicted (never seen) metre counts
            "conf_min": _lerp(s, 0.18, 0.45),
            "unsure": _lerp(s, 0.85, 0.45),         # speed factor at the lowest accepted confidence
            "off_m": _lerp(s, 0.10, 0.05),          # sideways error at which the speed is halved
        }

    def _speeds(self, cfg):
        """(v_max, v_min, m/s per percent) from the user's percentages."""
        per_pct = max(float(cfg["car_speed_mps"]), 0.05) * float(getattr(self.map.odo, "scale", 1.0)) / 100.0
        lo = max(float(cfg["atlas_min_speed"]), float(cfg["min_drive"]))
        hi = max(float(cfg["atlas_max_speed"]), lo)
        return hi * per_pct, lo * per_pct, per_pct

    def _out(self, state, v_pct, plan=None, stop=False):
        self.state = state
        return AutoOutput(self.steer, v_pct, state, stop=stop, plan=plan or {"limit": self.status, "model": "atlas"})

    # -- one tick -----------------------------------------------------------------------------------------------
    def update(self, res, cfg, now, dt, nitro=False):
        t0 = time.perf_counter()
        try:
            return self._update(cfg, now, dt)
        finally:
            self.cpu_ms = (time.perf_counter() - t0) * 1e3

    def _update(self, cfg, now, dt):
        eng = self.engine
        odo = self.map.odo
        snap = eng.snap if eng is not None else None
        v_max, v_min, per_pct = self._speeds(cfg)
        k = self.knobs(cfg)
        if eng is not None:
            eng.v_now = abs(odo.v_now)
            eng.d_plan = _clamp(0.35 + v_max * 0.6 + v_max * v_max / (2 * k["a_brake"]) + 0.2, 0.6, 1.4)
        path = None
        if snap is not None and snap.epoch == eng.epoch and now - snap.ts < 0.7:
            path = snap.path
        self.head_target = snap.head if (snap is not None and cfg["atlas_head"]) else None
        if path is None or len(path) < 3:
            return self._no_line(cfg, now, dt, v_min, per_pct, snap)
        # ---- the path in the pilot frame, where the car will be when the actuators answer
        x, z, th = eng.map_pose()
        v = odo.v_now
        tau = self.ACT_DELAY_S
        om = odo.hist[-1][3] if len(odo.hist) else 0.0
        thp = th + om * tau
        xp, zp = x + v * tau * math.sin(th + om * tau / 2), z + v * tau * math.cos(th + om * tau / 2)
        sn, cs = math.sin(thp), math.cos(thp)
        dx, dz = path.pts[:, 0] - xp, path.pts[:, 1] - zp
        P = np.stack([dx * cs - dz * sn, dx * sn + dz * cs], 1)
        shift = snap.shift
        d = np.hypot(P[:, 0], P[:, 1] - shift * 0.5)           # closest to the middle of the car
        ic = int(np.argmin(d))
        e_lat = float(P[ic, 0])
        s_rel = path.s - path.s[ic]
        ahead = np.arange(ic, len(P))
        if len(ahead) < 2 or s_rel[-1] < 0.06:
            return self._no_line(cfg, now, dt, v_min, per_pct, snap, ran_out=True, end=path.end)
        self._ahead = np.stack([P[ic:, 0], P[ic:, 1] - shift], 1)
        kind = path.kind[ic:]
        conf = path.conf[ic:]
        sa = s_rel[ic:]
        # ---- how much line is known
        pred = np.flatnonzero(kind == 2)
        seen_len = float(sa[pred[0] - 1]) if len(pred) and pred[0] > 0 else (float(sa[-1]) if not len(pred) else 0.0)
        # predicted metres count partly, and only up to the first predicted point already seen as floor
        pred_ok = float(sa[-1]) - seen_len
        if len(pred):
            zero = np.flatnonzero(conf[pred] <= 0.0)
            if len(zero):
                pred_ok = max(float(sa[pred[zero[0]]]) - seen_len - 0.03, 0.0)
        known = seen_len + k["pred_credit"] * pred_ok
        near = sa <= 0.30
        c_near = float(np.mean(conf[near])) if near.any() else float(conf[0])
        self.conf_last = c_near
        # ---- the end of the line: latched. The map's end flickers (the end point moves by a few cm while near
        # views erase the smear of far ones, a frame says "check" or "open"), so an end, once seen, stays until the
        # line is seen to go on beyond it (8 cm) or it was not confirmed for 0.8 s.
        seen_i = np.flatnonzero(path.kind < 2)
        ep = path.pts[seen_i[-1]] if len(seen_i) else path.pts[-1]
        if path.end == "end":
            if self.end_at is None or math.hypot(ep[0] - self.end_at[0], ep[1] - self.end_at[1]) > 0.08:
                self.end_at, self.end_since, self.end_hits = (float(ep[0]), float(ep[1])), now, 0
            self.end_last = now
            self.end_hits += 1
        elif self.end_at is not None:
            j = int(np.argmin(np.hypot(path.pts[:, 0] - self.end_at[0], path.pts[:, 1] - self.end_at[1])))
            goes_on = len(seen_i) and seen_i[-1] > j and path.s[seen_i[-1]] - path.s[j] > 0.08
            if goes_on or now - self.end_last > 0.8:
                self.end_at = None
        sure_end = self.end_at is not None and now - self.end_since >= 0.4 and self.end_hits >= 3
        self.end_sure = sure_end
        end_left = None
        if self.end_at is not None:
            ex, ez = self.end_at[0] - xp, self.end_at[1] - zp
            end_left = ex * sn + ez * cs - shift                   # metres from the nose to the end, along the car
        if sure_end and end_left < 0.10:
            self.status = "end of the line"
            self.steer += _clamp(0.0 - self.steer, -3.0 * dt, 3.0 * dt)
            self.v_plan = 0.0
            return self._out("end", 0.0, stop=abs(v) < 0.03 or end_left < 0.04)
        # ---- curvature of the path ahead
        kap = self._curvature(P[ic:], sa)
        # ---- steering: pure pursuit from the rear axle
        k_near = float(np.max(np.abs(kap[sa <= 0.35]))) if (sa <= 0.35).any() else 0.0
        look = _clamp(0.24 + 0.55 * abs(v), 0.24, 0.60)
        if k_near > 1e-3:
            look = max(0.22, min(look, 1.1 / k_near))
        dist = np.hypot(P[ic:, 0], P[ic:, 1])
        far = np.flatnonzero(dist >= look)
        j = int(far[0]) if len(far) else len(dist) - 1
        tx, tz = float(P[ic + j, 0]), float(P[ic + j, 1])
        l2 = tx * tx + tz * tz
        kappa = 2.0 * tx / max(l2, 1e-4)
        if tz < 0.02:                                   # the aim point is beside / behind the axle: full lock to it
            kappa = math.copysign(8.0, tx)
        from ..pilots import kappa_to_steer
        v_pct_now = max(abs(self.v_plan) / per_pct, float(cfg["min_drive"]))
        s_raw = kappa_to_steer(kappa, cfg, v_pct_now)
        slew = max(float(cfg["steer_slew"]), 2.0)
        self.target_steer = s_raw
        self.steer += _clamp(s_raw - self.steer, -slew * dt, slew * dt)
        if abs(self.steer) > 0.15:
            self.last_sign = 1 if self.steer > 0 else -1
        # ---- speed
        limit, v_t = "top speed", v_max
        allowed = np.sqrt(k["a_lat"] / np.maximum(np.abs(kap), 1e-3) + 0.0)
        # a bend near or beyond the car's own tightest turn (35 deg lock, 17 cm wheelbase: ~24 cm radius) is only
        # taken at the slowest speed: the steering is at its stop, every centimetre of overshoot stays
        k_car = math.tan(math.radians(float(cfg["steer_max_deg"]))) / max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
        allowed = np.where(np.abs(kap) > 0.8 * k_car, np.minimum(allowed, v_min), allowed)
        allowed = np.sqrt(allowed ** 2 + 2.0 * k["a_dec"] * np.maximum(sa - 0.05, 0.0))
        v_bend = float(np.min(allowed))
        if v_bend < v_t:
            v_t, limit = v_bend, "bend ahead"
        margin = k["margin"]
        if pred_ok <= 0.0 and not sure_end:
            margin += 0.06            # the line seems to end there, not confirmed yet: stop a little earlier, look
        v_known = math.sqrt(2.0 * k["a_brake"] * max(known - margin, 0.0))
        if v_known < v_t:
            v_t, limit = v_known, ("end of the line ahead" if self.end_at is not None else "short view of the line")
        f_conf = _clamp((c_near - k["conf_min"]) / max(0.75 - k["conf_min"], 0.05), 0.0, 1.0)
        f = (k["unsure"] + (1 - k["unsure"]) * f_conf) / (1.0 + (abs(e_lat) / k["off_m"]) ** 2)
        if f < 0.92 and v_max * f < v_t:
            v_t, limit = v_max * f, ("off the line" if abs(e_lat) > k["off_m"] * 0.7 else "unsure of the line")
        if eng.head.glancing:
            v_g = max((seen_len - 0.10) / 0.9, 0.0)
            if v_g < v_t:
                v_t, limit = v_g, "camera looking up"
        if self.v_limit is not None and self.v_limit < v_t:
            v_t, limit = max(float(self.v_limit), 0.0), self.limit_reason or "obstacle"
        stop_look = False
        if v_t < v_min:
            # slower than the motors can go: creep at the slowest speed while enough line is known, else stop & look
            if known > margin + 0.06 and c_near >= k["conf_min"] and (self.v_limit is None or self.v_limit > 0.01):
                v_t = v_min
            else:
                v_t, stop_look = 0.0, True
                limit += " (stop and look)"
        vp = self.v_plan
        vp += _clamp(v_t - vp, -max(k["a_brake"], 1.0) * dt, k["a_acc"] * dt)
        if v_t >= v_min:
            vp = max(vp, v_min)
        self.v_plan = vp if not stop_look else 0.0
        self.status = limit
        self.followed = True
        self.look_since = None
        self.rev_from = None
        # ---- a look up now and then
        period = float(cfg["atlas_look_up_s"])
        if period > 0 and cfg["atlas_head"]:
            if self.glance_t is None:
                self.glance_t = now
            if now - self.glance_t >= period and seen_len > 0.35:
                eng.head.glance(0.0, 2.0, 0.45, "obstacles / signs", now)
                self.glance_t = now
        if stop_look:
            if self.stopped_since is None:
                self.stopped_since = now
            if now - self.stopped_since > 8.0:
                self.status = "the line ahead stays unknown"
                return self._out("lost", 0.0, stop=True)
        else:
            self.stopped_since = None
        plan = {"path": [[round(float(a), 3), round(float(b), 3)] for a, b in P[ic::2][:40]],
                "target": [round(tx, 3), round(tz, 3)], "look": round(look, 2), "kappa": round(kappa, 2),
                "v": round(self.v_plan, 3), "limit": limit, "latency": int(1000 * max(now - snap.ts, 0.0)),
                "shift": round(shift, 3), "model": "atlas", "conf": round(c_near, 2), "gaps": 0,
                "known_cm": round(known * 100), "seen_cm": round(seen_len * 100), "off_cm": round(e_lat * 100, 1),
                "head": snap.head_reason, "end": path.end,
                "predicted": [[round(float(a), 3), round(float(b), 3)] for a, b in P[ic:][kind == 2][::2][:8]]}
        return self._out("follow", self.v_plan / per_pct, plan)

    @staticmethod
    def _curvature(P, s):
        """Signed curvature (1/m, + = right) along the path points P (pilot frame), smoothed over ~12 cm."""
        n = len(P)
        if n < 4:
            return np.zeros(n)
        d = np.diff(P, axis=0)
        ang = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        k = 2 if n < 8 else 4
        a = np.concatenate([np.full(k, ang[0]), ang, np.full(k, ang[-1])])
        kern = np.ones(2 * k + 1) / (2 * k + 1)
        ang_s = np.convolve(a, kern, "valid")
        ds = np.maximum(np.diff(s), 1e-3)
        kap = np.zeros(n)
        kap[1:-1] = np.diff(ang_s) / ds[1:] if n > 2 else 0.0
        kap[0], kap[-1] = kap[1], kap[-2]
        return np.clip(kap, -8.0, 8.0)

    # -- no line ------------------------------------------------------------------------------------------------
    def _no_line(self, cfg, now, dt, v_min, per_pct, snap, ran_out=False, end=None):
        odo = self.map.odo
        self._ahead = None
        self.conf_last = 0.0
        self.v_plan = 0.0
        if ran_out and self.end_sure and self.end_at is not None:
            self.status = "end of the line"
            return self._out("end", 0.0, stop=True)
        if self.look_since is None:
            self.look_since = now
            self._lost_told = False
        waited = now - self.look_since
        # the known line ran out at the car (its end, or a piece not seen yet): stopped, the head looks there; only
        # when that does not settle it within LOOK_S is the line "lost". No line at all: lost at once.
        if self.followed and not self._lost_told and (not ran_out or waited >= self.LOOK_S):
            self._lost_told = True
            self.tracking.event("lost", "ATLAS: no line on the map here. Stopping and looking around.", "warn", None)
        if self.rev_from is not None:                      # backing up a little, straight, watching
            done = abs(odo.distance - self.rev_from)
            if done < self.REVERSE_M:
                self.status = "lost line: backing up %.0f cm" % (done * 100)
                self.steer += _clamp(0.0 - self.steer, -4.0 * dt, 4.0 * dt)
                return self._out("search", -max(float(cfg["atlas_min_speed"]), float(cfg["min_drive"])))
            self.rev_from = None
            self.look_since = now
            self.retries += 1
            waited = 0.0
        if waited < self.LOOK_S:
            self.status = "looking for the line" if self.followed else "looking at the floor before starting"
            return self._out("look", 0.0)
        if self.followed and self.retries < 2 and abs(odo.v_now) < 0.02:
            self.rev_from = odo.distance
            self.tracking.event("recover", "ATLAS: backing up %.0f cm to find the line again." % (self.REVERSE_M * 100),
                                "warn", "reverse_beep")
            return self._out("search", 0.0)
        if waited < self.LOOK_S + 1.0:
            return self._out("look", 0.0)
        self.status = "line lost"
        return self._out("lost", 0.0, stop=True)

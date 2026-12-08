"""Where should the camera look? (ATLAS step 4: the autopilot owns the head.)

The camera sees little (60 deg wide, 9 cm above the floor), so WHERE it looks decides what the car knows. The map
(memory.py) remembers what was seen, so the head does not have to stare at one place: it can look where the map
needs it most. Every frame the planner scores a handful of candidate views and keeps the best ("next best view"):

    score(view) = sum over points of the path ahead of  need(point) x quality(view, point)   -  cost of moving

  * need(point) = how important the point is (the next 40 cm steer the car; further ahead sets the speed)
                  x how stale it is: metres driven since that piece of floor was last seen, compared with how soon
                  the car will be there. Predicted points (never seen) are the most "stale".
  * quality     = is the point inside the picture for that view, and how precisely (near floor = precise).
  * moving the head costs: frames taken while it moves are blurred and their pose is uncertain.

What comes out of it, without any special case: on a straight the camera looks far, then drops near again when the
near floor has not been checked for a few centimetres; into a bend it turns towards where the line goes; after a
hole it looks at the hole. When there is no line at all it sweeps left / right, near then far.

Other parts of the car can borrow the head for a moment with `glance()` (look up for obstacles or signs): the
planner grants it when the line ahead is known well enough, and the pilot limits the speed meanwhile.
"""
import math

import numpy as np

from ..camera_pose import camera_at, pose_to_servo, servo_to_pose
from .vision import PH, PW

SWEEP = ((0, 34), (-38, 34), (38, 34), (-70, 26), (70, 26), (0, 16), (-38, 20), (38, 20))   # (yaw, pitch) deg
AIM_S = (0.12, 0.25, 0.40, 0.60, 0.85, 1.15)      # candidate aim points: metres along the path from the car


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class HeadPlanner:
    DWELL_S = 0.30            # after a move, stay at least this long
    SETTLE_S = 0.22           # frames within this time after a commanded move count less

    def __init__(self):
        self.reset()

    def reset(self):
        self.target = None            # (pan, tilt) servo degrees
        self.reason = ""
        self.moved_t = -1e9
        self.sweep_i = 0
        self.sweep_t = -1e9
        self._glance = None           # dict(yaw, pitch, until, reason, asked)
        self.glancing = False
        self.last_scores = []

    # ------------------------------------------------------------------ borrowing the head
    def glance(self, yaw_deg, pitch_deg, hold_s, reason, now):
        """Ask for the head (camera angles, + = right / down) for hold_s seconds. Granted in plan()."""
        self._glance = {"yaw": float(yaw_deg), "pitch": float(pitch_deg), "hold": float(hold_s),
                        "reason": str(reason), "asked": now, "until": None}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def limits(cfg):
        return (float(cfg["cam_pan_min"]), float(cfg["cam_pan_max"]), float(cfg["cam_tilt_min"]),
                float(cfg["cam_tilt_max"]))

    def _servo(self, cfg, yaw, pitch):
        pan, tilt = pose_to_servo(cfg, yaw, pitch)
        p0, p1, t0, t1 = self.limits(cfg)
        return _clamp(pan, p0, p1), _clamp(tilt, t0, t1)

    def _set(self, target, reason, now):
        if self.target is None or abs(target[0] - self.target[0]) > 1.0 or abs(target[1] - self.target[1]) > 1.0:
            self.moved_t = now
        self.target, self.reason = (float(target[0]), float(target[1])), reason
        return self.target

    def settling(self, now):
        return now - self.moved_t < self.SETTLE_S

    # ------------------------------------------------------------------ the plan
    def plan(self, now, cfg, cur, P_cam=None, s=None, need=None, safe_len=0.0, v=0.0):
        """cur: current (pan, tilt). P_cam (N, 2): path points ahead in the camera frame (X right, Z ahead), s (N,)
        their distance along the path from the car, need (N,) their weights. safe_len: metres of path ahead that
        are known well (for granting a glance). Returns (pan, tilt), or None when there is nothing to change."""
        g = self._glance
        if g is not None:
            if g["until"] is None:
                need_len = 0.10 + v * (g["hold"] + 0.5)
                if now - g["asked"] > 4.0:
                    self._glance = g = None                       # never became safe: dropped
                elif safe_len >= need_len:
                    g["until"] = now + g["hold"] + 0.25
            if g is not None and g["until"] is not None:
                if now < g["until"]:
                    self.glancing = True
                    return self._set(self._servo(cfg, g["yaw"], g["pitch"]), "glance: " + g["reason"], now)
                self._glance = None
        self.glancing = False
        if P_cam is None or len(P_cam) < 2:
            return self._sweep(now, cfg)
        self.sweep_t = -1e9
        if self.target is not None and now - self.moved_t < self.DWELL_S:
            return self.target
        h = float(cfg["cam_height_cm"]) / 100.0
        cands = []
        if self.target is not None:
            cands.append((self.target, "stay"))
        elif cur is not None:
            cands.append(((float(cur[0]), float(cur[1])), "stay"))
        aims = []
        for a in AIM_S:
            if a > s[-1] + 0.05:
                break
            aims.append((int(np.argmin(np.abs(s - a))), "look %.0f cm ahead" % (a * 100)))
        # and the points that need a look most (a corner's far side, the sides of an end), wherever they are
        for i in np.argsort(-need)[:3]:
            if need[i] > 1.2 and all(math.hypot(*(P_cam[i] - P_cam[j])) > 0.08 for j, _ in aims):
                aims.append((int(i), "look at %.0f cm (unseen)" % (s[i] * 100)))
        for i, why in aims:
            X, Z = float(P_cam[i, 0]), float(P_cam[i, 1])
            d = math.hypot(X, Z)
            if Z < -0.05 and d < 0.10:
                continue
            yaw = math.degrees(math.atan2(X, max(Z, 0.02)))
            pitch = math.degrees(math.atan2(h, max(d, 0.05)))
            pitch = _clamp(pitch + 6.0, 10.0, 50.0)       # aim a little below the point: the nearer floor matters more
            cands.append((self._servo(cfg, _clamp(yaw, -80.0, 80.0), pitch), why))
        best, best_u, scores = None, -1e9, []
        base = self.target if self.target is not None else cur
        tot = float(need.sum()) + 1e-9
        for (pan, tilt), why in cands:
            cam = camera_at(cfg, pan, tilt, PW, PH)
            uv = cam.ground_to_pixel(P_cam[:, 0], P_cam[:, 1])
            depth = cam.ground_depth(P_cam[:, 0], P_cam[:, 1])
            d = np.hypot(P_cam[:, 0] - cam.lens_x_m, P_cam[:, 1] - cam.lens_z_m)
            inside = (depth > 0.03) & (uv[:, 0] > 10) & (uv[:, 0] < PW - 10) & (uv[:, 1] > max(4.0, cam.horizon_v() + 6)) \
                & (uv[:, 1] < PH - 3)
            q = np.sqrt(np.minimum(1.0, (0.45 / np.maximum(d, 1e-3)) ** 2))
            u = float((need * q * inside).sum()) / tot
            if base is not None and why != "stay":
                move = math.hypot(pan - base[0], tilt - base[1])
                u -= 0.04 + 0.10 * min(move / 30.0, 2.0)
            scores.append((round(u, 3), why))
            if u > best_u:
                best, best_u, best_why = (pan, tilt), u, why
        self.last_scores = scores
        if best is None:
            return self.target
        return self._set(best, best_why if best_why != "stay" else self.reason, now)

    def _sweep(self, now, cfg):
        if now - self.sweep_t > 0.55:
            if self.sweep_t > -1e8:
                self.sweep_i = (self.sweep_i + 1) % len(SWEEP)
            else:
                self.sweep_i = 0
            self.sweep_t = now
        yaw, pitch = SWEEP[self.sweep_i]
        return self._set(self._servo(cfg, yaw, pitch), "searching the line (view %d/%d)" % (self.sweep_i + 1, len(SWEEP)),
                         now)


def path_needs(kind, mem, P_world_ahead, s, odo_s, now, d_plan):
    """Weights of the path points ahead for the head planner (see the module docstring). kind: their kinds
    (0 seen, 1 hole, 2 predicted / to inspect), aligned with P_world_ahead."""
    C = mem.to_cell(P_world_ahead)
    age_m = odo_s - mem.sample(mem.seen_s, C)
    age_t = now - mem.sample(mem.seen_t, C)
    allowed = 0.05 + 0.6 * s
    stale = np.clip(age_m / allowed, 0.0, 1.5) + np.clip(age_t / 4.0, 0.0, 0.6)
    kind = np.asarray(kind)
    stale = np.where(kind == 2, 1.8, np.where(kind == 1, np.maximum(stale, 1.2), stale))
    imp = np.where(s < 0.40, 1.0, np.clip(1.0 - 0.6 * (s - 0.40) / max(d_plan - 0.40, 0.2), 0.25, 1.0))
    imp = np.where(s > d_plan, 0.1, imp)
    return imp * (0.2 + np.minimum(stale, 2.0))

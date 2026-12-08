"""ATLAS engine: runs in the vision thread, once per camera frame.

    frame --vision--> tape likeness --memory--> floor map --path--> the line --gaze--> where to look next

The result (`AtlasSnap`) is what the pilot (pilot.py, control thread, 50 Hz) steers on, and what the console shows.
"""
import math
import threading
import time

import cv2
import numpy as np

from ..camera_pose import servo_to_pose
from .gaze import HeadPlanner, path_needs
from .memory import LineMemory
from .path import PathTracer
from .vision import PH, PW, TapeVision

import os as _os
_DEBUG = bool(_os.environ.get("ATLAS_DEBUG"))
CAM_DELAY_S = 0.05        # a frame is published about this long after it was taken


def pose_at(odo, t):
    """odo.pose_at(t), safe to call from another thread than the one that feeds the odometry."""
    for _ in range(3):
        try:
            poses = list(odo.poses)
            break
        except RuntimeError:            # the deque grew while it was copied
            continue
    else:
        return odo.pose
    if not poses:
        return odo.pose
    if t >= poses[-1][0]:
        return poses[-1][1:]
    prev = None
    for row in reversed(poses):
        if row[0] <= t:
            if prev is None:
                return row[1:]
            f = (t - row[0]) / max(prev[0] - row[0], 1e-6)
            return tuple(a + f * (b - a) for a, b in zip(row[1:], prev[1:]))
        prev = row
    return poses[0][1:]


def _odo_rows(odo):
    for _ in range(3):
        try:
            return list(odo.poses)
        except RuntimeError:            # the deque grew while it was copied
            continue
    return []


def _step(gp, a, b, k_s, k_w):
    """Gained pose after the odometry went from pose a to pose b: the increment, expressed in the car frame at a,
    scaled (distance x k_s, turn x k_w) and applied to the gained pose gp."""
    sa, ca = math.sin(a[2]), math.cos(a[2])
    dx, dz = b[0] - a[0], b[1] - a[1]
    lx, lz = dx * ca - dz * sa, dx * sa + dz * ca             # right, forward in the car frame at a
    dth = (b[2] - a[2]) * k_w
    mid = gp[2] + 0.5 * dth
    sm, cm = math.sin(mid), math.cos(mid)
    lx, lz = lx * k_s, lz * k_s
    return (gp[0] + lx * cm + lz * sm, gp[1] - lx * sm + lz * cm, gp[2] + dth)


class GainedOdometry:
    """The odometry with two learned gains (distance k_s, turn k_w): the wheel-command odometry of this car
    reads consistently low or high (no encoders; on the simulator it under-reads the distance by ~15 % and the turn
    by up to 30 %), and a map built on a biased odometry smears: every corner is placed a little further at every
    frame, a bend is mapped too straight. The registration (AtlasEngine._register) measures the error; the gains
    absorb its consistent part, so the registration only has to correct the noise.

    Integrated from the odometry's pose history (odo.poses), increment by increment, in the vision thread;
    `now(odo)` extrapolates to the odometry's latest pose for the control thread."""

    def __init__(self):
        self.k_s = 1.0
        self.k_w = 1.0
        self.reset()

    def reset(self):
        self.t = None              # time of the last odometry row integrated
        self.op = None             # that row's odometry pose
        self.gp = (0.0, 0.0, 0.0)  # the gained pose then

    def advance(self, odo, t):
        """Gained pose at time t (integrates the rows up to t, interpolates the rest)."""
        rows = _odo_rows(odo)
        if not rows:
            return self.gp
        if self.t is None:
            self.t, self.op, self.gp = rows[0][0], tuple(rows[0][1:]), tuple(rows[0][1:])
        for r in rows:
            if r[0] <= self.t:
                continue
            if r[0] > t:
                break
            b = tuple(r[1:])
            self.gp = _step(self.gp, self.op, b, self.k_s, self.k_w)
            self.t, self.op = r[0], b
        # the rest up to t: interpolate towards the next row
        nxt = None
        for r in rows:
            if r[0] > self.t:
                nxt = r
                break
        if nxt is None or t <= self.t:
            return self.gp
        f = min(1.0, (t - self.t) / max(nxt[0] - self.t, 1e-6))
        b = tuple(p + f * (q - p) for p, q in zip(self.op, nxt[1:]))
        return _step(self.gp, self.op, b, self.k_s, self.k_w)

    def now(self, odo):
        """Gained pose at the odometry's latest pose (no state change: safe from the control thread)."""
        op, gp = self.op, self.gp
        if op is None:
            return odo.pose
        return _step(gp, op, odo.pose, self.k_s, self.k_w)


def apply_corr(corr, pose):
    """Odometry pose -> map pose (the odometry drifts; the map registration corrects it, see AtlasEngine._register)."""
    cx, cz, cth = corr
    s, c = math.sin(cth), math.cos(cth)
    return (cx + pose[0] * c + pose[1] * s, cz - pose[0] * s + pose[1] * c, pose[2] + cth)


class AtlasSnap:
    """One processed frame: everything the pilot and the views need (never modified afterwards)."""
    __slots__ = ("ts", "t_done", "pose", "odo_s", "path", "info", "head", "head_reason", "shift", "epoch",
                 "ahead_cam", "ms", "quality", "tape_m")

    def __init__(self):
        self.path = None
        self.info = {}
        self.head = None
        self.head_reason = ""
        self.ahead_cam = None
        self.ms = {}
        self.quality = 1.0


class AtlasEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.vision = TapeVision()
        self.mem = LineMemory()
        self.tracer = PathTracer(self.mem)
        self.head = HeadPlanner()
        self.odo = None               # the shared Odometry (set by core)
        self.servo_hist = None        # core's ServoHistory (to know when the head was moving)
        self.servo_now = None         # callable -> (pan, tilt) commanded now
        self.snap = None
        self.epoch = 0
        self._reset = threading.Event()
        self._last_odo_s = None
        self.p_last = None            # last tape likeness (for the 'mask' view)
        self.width_m = None           # tape width measured on the map (None = not yet)
        self.search = False           # the pilot says: no line, sweep the head
        self.v_now = 0.0
        self.d_plan = 0.8
        self.look_up_due = None
        self.corr = (0.0, 0.0, 0.0)   # map pose = apply_corr(corr, odometry pose)
        self.reg = {"n": 0, "applied": 0, "last": None}
        self._reg_last = None         # (odometer, head yaw, head pitch) at the last registration
        self.dr = GainedOdometry()    # odometry x learned gains (distance, turn): what the map is built on
        self._gain_acc = [0.0, 0.0, 0.0, 0.0]   # registration: [sum turn corr, sum |turn|, sum along corr, sum dist]
        self._gain_ref = None         # (gained pose, odometer) at the previous registration attempt

    def request_reset(self):
        """Forget the map (the autopilot was engaged, the car was moved by hand...). Done before the next frame."""
        self._reset.set()

    def _do_reset(self):
        self.mem.reset()
        self.tracer.reset()
        self.head.reset()
        self.snap = None
        self.epoch += 1
        self.corr = (0.0, 0.0, 0.0)
        self._reg_last = None
        self.dr.reset()               # (the learned gains are kept: the car is the same)
        self._gain_ref = None
        self._gain_acc = [0.0, 0.0, 0.0, 0.0]
        self._reset.clear()

    # ------------------------------------------------------------------ one frame
    def process(self, frame, ts, cam_full, floor_limit_v=None, now=None):
        cfg = self.cfg
        t0 = time.perf_counter()
        now = ts if now is None else now
        if self._reset.is_set():
            self._do_reset()
        odo = self.odo
        snap = AtlasSnap()
        snap.ts, snap.epoch = ts, self.epoch
        shift = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05) if cfg["steer_mode"] == "servo" else 0.0
        snap.shift = shift
        if odo is not None:
            s_odo = float(odo.distance)
            if self._last_odo_s is not None and s_odo < self._last_odo_s - 1e-6:
                self._do_reset()                      # the odometry was reset: old cells mean nothing now
                snap.epoch = self.epoch
            self._last_odo_s = s_odo
            pose = self.dr.advance(odo, ts - CAM_DELAY_S)
        else:
            pose, s_odo = (0.0, 0.0, 0.0), 0.0
        pose_odo = pose
        pose = apply_corr(self.corr, pose_odo)
        # 1. tape likeness
        p, info = self.vision.process(frame)
        self.p_last = p
        t1 = time.perf_counter()
        # 2. the map
        cam = cam_full.for_size(PW, PH)
        quality = 1.0
        if self.head.settling(now) or self._head_moving(ts):
            quality *= 0.25                           # head on the move: pose uncertain, picture blurred
        if info["sharp"] < 0.25:
            quality *= 0.5                            # motion blur / nothing sharp in view
        if info["burnt"] > 0.45:
            quality *= 0.3                            # mostly burnt-out picture (auto-exposure swing, lamp)
        snap.quality = quality
        v_top = cam.horizon_v() + 5.0
        if floor_limit_v is not None:
            v_top = max(v_top, float(floor_limit_v) * PH / max(cam_full.height, 1) + 2.0)
        mem = self.mem
        # registration only when something moved since the last frame it ran on (a still car and head have
        # nothing to correct, and any "correction" then is a slide of the map along the tape: real session 153145)
        moved = self._reg_last is None or abs(s_odo - self._reg_last[0]) > 0.003 or \
            abs(cam.yaw_deg - self._reg_last[1]) > 0.5 or abs(cam.pitch_deg - self._reg_last[2]) > 0.5
        if quality >= 0.5 and moved:
            pose = self._register(p, cam, pose, pose_odo, v_top, shift)
            self._reg_last = (s_odo, cam.yaw_deg, cam.pitch_deg)
        snap.pose, snap.odo_s = pose, s_odo
        mem.recenter(pose)
        mem.fade(now, s_odo, dist_m=1.2)
        mem.integrate(p, cam, pose, now, quality=quality, v_top=v_top, shift=shift, s=s_odo,
                      tape_m=max(float(cfg["tape_width_cm"]) / 100.0, 0.015))
        t2 = time.perf_counter()
        # 3. the line
        tape_m = self.width_m or max(float(cfg["tape_width_cm"]) / 100.0, 0.02)
        snap.tape_m = tape_m
        if self.width_m is None and self.tracer.prev is None:
            path, tape_m = self._cold_widths(pose, now, tape_m, shift)
            snap.tape_m = tape_m
        else:
            path = self.tracer.trace(pose, now, tape_m=tape_m, reach_m=0.50, ref_ahead_m=shift)
        snap.path = path
        if path is not None and path.strength > 0.15 and snap.quality >= 0.9:
            w = self.tracer.measure_width(path)       # the tape's real width, learned from the map itself
            if w is not None and 0.012 <= w <= 0.09:
                self.width_m = w if self.width_m is None else 0.9 * self.width_m + 0.1 * w
        t3 = time.perf_counter()
        # 4. the head
        self._plan_head(snap, path, pose, s_odo, now, shift)
        t4 = time.perf_counter()
        info["quality"] = round(quality, 2)
        snap.info = info
        snap.ms = {"vision": (t1 - t0) * 1e3, "map": (t2 - t1) * 1e3, "path": (t3 - t2) * 1e3, "head": (t4 - t3) * 1e3}
        snap.t_done = now
        self.snap = snap
        return snap

    COLD_WIDTHS_M = (0.025, 0.04, 0.055)

    def _cold_widths(self, pose, now, tape_m, shift):
        """No line yet and no width learned: the setting may be wrong (real car: 3 cm set, a ~5 cm tape on the
        map), and a ridge filter of the wrong width rides the tape's edge or finds nothing. Trace with the setting
        and a few typical widths, keep the best path (length seen x strength)."""
        best, best_sc, best_w = None, -1.0, tape_m
        widths = [tape_m] + [w for w in self.COLD_WIDTHS_M if abs(w - tape_m) > 0.006]
        for w in widths:
            self.tracer.reset()
            path = self.tracer.trace(pose, now, tape_m=w, reach_m=0.50, ref_ahead_m=shift)
            if path is None:
                continue
            sc = path.seen_len * (0.5 + path.strength)
            if sc > best_sc * 1.15:                     # (the setting wins ties)
                best, best_sc, best_w, best_R = path, sc, w, self.tracer.R
        if best is None:
            self.tracer.reset()
            return None, tape_m
        self.tracer.prev, self.tracer.R = best, best_R
        return best, best_w

    def map_pose(self):
        """Where the car is NOW on the map (odometry x learned gains + the registration correction). For the pilot."""
        return apply_corr(self.corr, self.dr.now(self.odo))

    _REG_SCALE = np.array([1.0, 1.0, 1.0 / 0.3])
    _REG_SCALE_OUTER = np.outer(_REG_SCALE, _REG_SCALE)
    REG_MAX_M = 0.03            # largest correction per frame (m, rad)
    REG_MAX_RAD = math.radians(2.0)

    def _register(self, p, cam, pose, pose_odo, v_top, shift):
        """Scan matching: the odometry (wheel commands, no encoders) drifts. Before a frame is added to the map,
        the tape it shows is matched to the LINE already on the map, and the pose is corrected (at most 3 cm and
        2 deg per frame). Point-to-line ICP (iterative closest point, Gauss-Newton on 3 unknowns x, z, heading):
        every observed tape pixel (projected to the floor) is paired with the nearest segment of the previous
        path's seen part; its error is its distance ACROSS that segment. So:
          * along a straight tape a shift along it changes no error: no information, no correction (the aperture
            problem solves itself). A bend, a corner or two tapes in view make it measurable.
          * pixels further than 5 cm from the line are outliers and ignored: a window's reflection looks like tape
            to the vision and travels WITH the car (matched to the map's evidence instead of the line, the
            earlier grid-search registration slid the car back by 1 m over a 3 m straight in the simulator);
          * pixels paired with the path's very first / last point (beyond its ends) are ignored: the end of the
            known path is not the end of the tape;
          * tape pixels at the picture's borders are ignored (the border cuts the band);
          * a car and head that did not move have nothing to correct: no registration then (process(); real
            session 153145 slid 15 cm while standing still).
        The consistent part of the corrections becomes odometry gains (_learn_gains, GainedOdometry)."""
        mem = self.mem
        prev = self.tracer.prev
        if mem.frames < 5 or prev is None or len(prev) < 4:
            return pose
        L = prev.pts[prev.kind == 0]
        if len(L) < 4:
            return pose
        near = np.hypot(L[:, 0] - pose[0], L[:, 1] - pose[1]) < 1.3
        if near.sum() < 4:
            return pose
        i_n = np.flatnonzero(near)
        L = L[i_n[0]:i_n[-1] + 1]
        v0 = int(max(0, math.ceil(v_top)))
        sub = p[v0::3, ::3].copy()
        sub[:, :2] = sub[:, -2:] = 0.0                              # a band cut by the picture's border has no real
        sub[-2:] = 0.0                                              # end there: those pixels say nothing along it
        vv, uu = np.nonzero(sub > 0.6)
        if len(vv) < 25:
            return pose
        if len(vv) > 300:
            k = np.linspace(0, len(vv) - 1, 300).astype(int)
            vv, uu = vv[k], uu[k]
        X, Z = cam.pixel_to_ground(uu * 3.0 + 0.5, vv * 3.0 + v0 + 0.5)
        ok = np.isfinite(X) & np.isfinite(Z)
        d = np.hypot(X - cam.lens_x_m, Z - cam.lens_z_m)
        ok &= d < 0.9
        if ok.sum() < 25:
            return pose
        O = np.stack([X[ok], Z[ok] + shift], 1)                    # car (pilot) frame
        w0 = np.minimum(1.0, (0.45 / np.maximum(d[ok], 1e-3)) ** 2)
        A = L[:-1]
        D = L[1:] - A
        seg_len2 = np.maximum((D ** 2).sum(1), 1e-9)
        Nrm = np.stack([-D[:, 1], D[:, 0]], 1) / np.sqrt(seg_len2)[:, None]
        q = np.array(pose, float)
        info = None
        res0 = None
        for _ in range(3):
            sn, cs = math.sin(q[2]), math.cos(q[2])
            W = np.stack([q[0] + O[:, 0] * cs + O[:, 1] * sn, q[1] - O[:, 0] * sn + O[:, 1] * cs], 1)
            rel = W[:, None, :] - A[None, :, :]                     # (N, M, 2)
            t = np.clip((rel * D[None]).sum(2) / seg_len2[None], 0.0, 1.0)
            foot = A[None] + t[..., None] * D[None]
            d2 = ((W[:, None, :] - foot) ** 2).sum(2)
            j = np.argmin(d2, 1)
            tj = t[np.arange(len(W)), j]
            inner = ~(((j == 0) & (tj <= 0.0)) | ((j == len(A) - 1) & (tj >= 1.0)))
            n = Nrm[j]
            r = ((W - A[j]) * n).sum(1)
            ar = np.abs(r)
            use = inner & (ar < 0.05)
            if use.sum() < 20:
                return pose
            w = w0 * use * np.minimum(1.0, 0.015 / np.maximum(ar, 1e-6))     # Huber: 1.5 cm
            if res0 is None:
                res0 = float((w0 * use * ar).sum() / (w0 * use).sum())
            dWth = np.stack([-O[:, 0] * sn + O[:, 1] * cs, -O[:, 0] * cs - O[:, 1] * sn], 1)
            J = np.stack([n[:, 0], n[:, 1], (n * dWth).sum(1)], 1)
            H = (J * w[:, None]).T @ J
            g = (J * w[:, None]).T @ r
            # solve only in the directions the observation really measures (truncated eigen-decomposition, the
            # turn scaled by a 0.3 m lever): a weakly measured direction (sliding along a straight or along an
            # arc) is not moved at all rather than pushed by the small imperfections of the mapped line
            Hn = H * self._REG_SCALE_OUTER
            gn = g * self._REG_SCALE
            ev_, U_ = np.linalg.eigh(Hn)
            keep = ev_ > 0.03 * ev_[-1]
            delta = -(U_[:, keep] @ ((U_[:, keep].T @ gn) / ev_[keep])) * self._REG_SCALE
            q = q + delta
            info = H
            if abs(delta[0]) + abs(delta[1]) < 2e-4 and abs(delta[2]) < 2e-4:
                break
        self.reg["n"] += 1
        # how far it went, in the car's frame, bounded per frame
        dx, dz, dth = q[0] - pose[0], q[1] - pose[1], q[2] - pose[2]
        s0, c0 = math.sin(pose[2]), math.cos(pose[2])
        lat, fwd = dx * c0 - dz * s0, dx * s0 + dz * c0
        m = math.hypot(lat, fwd)
        if m > self.REG_MAX_M:
            lat, fwd = lat * self.REG_MAX_M / m, fwd * self.REG_MAX_M / m
        dth = max(-self.REG_MAX_RAD, min(self.REG_MAX_RAD, dth))
        # is the shift along the car measurable (a bend / corner in view), or a straight band?
        Ht = info[:2, :2]
        ev = np.linalg.eigvalsh(Ht)
        along_ok = ev[0] > 0.12 * ev[1]
        self._learn_gains(pose_odo, dth, fwd if along_ok else 0.0, along_ok)
        if abs(lat) + abs(fwd) < 0.002 and abs(dth) < math.radians(0.15):
            return pose
        best = (pose[0] + lat * c0 + fwd * s0, pose[1] - lat * s0 + fwd * c0, pose[2] + dth)
        cth = best[2] - pose_odo[2]
        s_, c_ = math.sin(cth), math.cos(cth)
        self.corr = (best[0] - (pose_odo[0] * c_ + pose_odo[1] * s_), best[1] - (-pose_odo[0] * s_ + pose_odo[1] * c_), cth)
        self.reg["applied"] += 1
        self.reg["last"] = (round(lat * 100, 1), round(fwd * 100, 1), round(math.degrees(dth), 2), bool(along_ok),
                            round(res0 * 100, 2))
        if _DEBUG:
            print("reg: lat %.1f fwd %.1f cm, %.2f deg, along_ok %s, res0 %.2f cm, n %d" % (
                lat * 100, fwd * 100, math.degrees(dth), along_ok, res0 * 100, len(O)))
        return best

    def _learn_gains(self, pose_odo, dth, dfwd, along_ok):
        """The consistent part of the registration's corrections becomes odometry gains (GainedOdometry): the
        turn correction per radian turned (in the direction of the turn) and the forward correction per metre
        driven (only measurable when the observed tape is not a straight band). Every attempt counts, the ones
        that changed nothing too (else the gains would only ever grow)."""
        s_now = self._last_odo_s or 0.0
        ref = self._gain_ref
        self._gain_ref = (pose_odo, s_now)
        if ref is None:
            return
        acc = self._gain_acc
        dturn = pose_odo[2] - ref[0][2]
        if abs(dturn) > 0.008:
            acc[0] += dth * (1.0 if dturn > 0 else -1.0)
            acc[1] += abs(dturn)
        acc[3] += abs(s_now - ref[1])            # distance since the forward drift was last measurable
        if along_ok:
            acc[2] += dfwd
            if acc[3] > 0.6:
                self.dr.k_s = min(1.5, max(0.7, self.dr.k_s * (1.0 + 0.6 * acc[2] / acc[3])))
                acc[2] = acc[3] = 0.0
        if acc[1] > 0.5:
            self.dr.k_w = min(1.6, max(0.7, self.dr.k_w * (1.0 + 0.6 * acc[0] / acc[1])))
            acc[0] = acc[1] = 0.0

    def _head_moving(self, ts):
        h = self.servo_hist
        if h is None:
            return False
        try:
            lag = float(self.cfg["cam_servo_lag_s"])
            a, b = h.at(ts - 0.06, lag), h.at(ts + 0.02, lag)
        except Exception:
            return False
        if a is None or b is None:
            return False
        return abs(a[0] - b[0]) > 1.5 or abs(a[1] - b[1]) > 1.5

    def _plan_head(self, snap, path, pose, s_odo, now, shift):
        cfg = self.cfg
        cur = None
        if self.servo_now is not None:
            try:
                cur = self.servo_now()
            except Exception:
                cur = None
        P_cam = s = need = None
        safe_len = 0.0
        if path is not None and len(path) >= 3:
            i0 = self.car_index(path, pose, shift)
            W = path.pts[i0:]
            s = path.s[i0:] - path.s[i0]
            kind = path.kind[i0:]
            keep = s <= max(self.d_plan, 0.6) + 0.3
            W, s, kind = W[keep], s[keep], kind[keep]
            pred = np.flatnonzero(kind == 2)
            safe_len = float(s[pred[0] - 1]) if len(pred) and pred[0] > 0 else (float(s[-1]) if not len(pred) else 0.0)
            if path.inspect is not None and len(W):
                # the line seems to end here: the sides of its end must be seen before it is called an end
                Q = np.asarray(path.inspect)
                end_s = float(path.s[-1] - path.s[i0]) if path.kind[-1] < 2 else safe_len
                W = np.vstack([W, Q])
                s = np.concatenate([s, end_s + np.hypot(*(Q - path.pts[np.flatnonzero(path.kind < 2)[-1]]).T)])
                kind = np.concatenate([kind, np.full(len(Q), 2, np.int8)])
            if len(W) >= 2:
                th = pose[2]
                sn, cs = math.sin(th), math.cos(th)
                dx, dz = W[:, 0] - pose[0], W[:, 1] - pose[1]
                P_cam = np.stack([dx * cs - dz * sn, dx * sn + dz * cs - shift], 1)
                need = path_needs(kind, self.mem, W, s, s_odo, now, self.d_plan)
                snap.ahead_cam = P_cam
        if self.search and P_cam is None:
            pass
        head = self.head.plan(now, cfg, cur, P_cam, s, need, safe_len=safe_len, v=self.v_now)
        snap.head, snap.head_reason = head, self.head.reason

    @staticmethod
    def car_index(path, pose, shift):
        """Index of the path point closest to the car's nose (the camera-frame origin)."""
        nx = pose[0] + shift * math.sin(pose[2])
        nz = pose[1] + shift * math.cos(pose[2])
        d2 = (path.pts[:, 0] - nx) ** 2 + (path.pts[:, 1] - nz) ** 2
        return int(np.argmin(d2))

"""Smart tracking and driving: one layer shared by every following model ([T], round 4, 18 November 2026).

The team asked for four things after the first real tests; they all live here, between the detector and the model
that steers, so every model (car/pilots.py) gets them without knowing:

1. ROUTE MEMORY WITH HYPOTHESES (`Hypotheses`). "When the line suddenly changes direction it may be a reflection, or
   it may really be the path." The line map (car/linemap.py) is the route memory. A detection that disagrees with it
   is no longer just rejected (and taken over after 4 rejections in a row): it becomes a RIVAL hypothesis that
   competes with the map's own continuation. Each rival keeps a score that gathers evidence over the frames:
     * does it stay put on the FLOOR while the car moves (a real line does; a reflection rides along with the car)?
     * is it seen again, frame after frame (persistence), and how confident is the detector;
     * what the perception says about it ([P]: moves like the ground, lies above the floor limit, starts at the top
       of the picture, has the tape's width, p_tape);
     * geometry: does it leave the route at a plausible angle;
   and the map's continuation keeps its own strength (how confidently and how often it was seen), which drops when
   the camera looks at it and does not see it. Meanwhile the car SLOWS DOWN and asks the head to LOOK at the rival.
   When the rival clearly wins it is grafted onto the map (a branch) or replaces it (another line); when it loses it
   is dropped. [P]'s `alternatives` take part: if the detector's first choice disagrees with the map but one of its
   alternatives continues the route, the alternative is followed and the first choice becomes the rival.
2. LOST-LINE RECOVERY (`Recovery`), safe for a person guided by the car: never creep blind. With a memory of the
   line turning to one side: stop smoothly, look there with the head, steer there, reverse a few cm at most (after
   a beep, once, `recover_reverse_cm`), then creep on a planned arc towards the remembered line (at most
   `recover_arc_cm`), rejoin slowly. Without memory: stop, scan left and right, wait with an alert
   and drive on only when the line is seen again where the route says.
3. SHARP TURNS (`Corner`): when the map shows a corner tighter than the car can turn, creep, look into the exit, and
   start a full-lock turn at the place that keeps the front axle closest to the tape (an arc of the smallest
   reachable radius fitted on the map, from the car's real pose), with extra rear-wheel torque vectoring
   (car/drive.py `vector_torque`). The fitted entry is still driven to on memory when the line slips under the
   camera's near edge just before it; the turn ends when the car points along the exit, or early if the front axle
   gets inside the line (a long bend the car can drive).
4. SPEED MODES: `drive_profile` guide / normal / race comes through `safety_profile()` (car/safety.py); this layer
   adds what depends on the moment: the jerk limit of the guide mode, slower when the picture is blurred ([P]'s
   `blur`), while a hypothesis is undecided, around a sharp corner and when rejoining the line.

Interfaces
  * every model calls `tracking.pre(...)` before the map ingests a frame and `tracking.post(...)` on its output;
  * `tracking.head_request` -> `core.head_request` = {"yaw_deg", "pitch_deg" | None, "reason", "until", "priority"}
    (the gaze controller of [G] obeys it; `apply_head_request` is the fallback when it does not);
  * `tracking.pop_events()` -> [(kind, text, level, sound)] for the console, the buzzer and the session log;
  * `plan["track"]` / `snapshot()`: state for the UI and the logs (mode, top speed, recovery phase, hypotheses).
If [P]'s fields are missing (`alternatives`, `evidence`, `blur`), everything works on geometry and persistence alone.
"""
import math
import time
from dataclasses import replace

import numpy as np

from .camera_pose import pose_to_servo, servo_to_pose
from .controller import AutoOutput, _curvature_profile, _resample, clamp
from .drive import vector_torque, vectored_yaw_gain
from .linemap import (C_NEW_MAX, MIN_FIRST_LOCK, SPREAD_SKIP_DEG, arc, line_points, predict_from, resample, tangents,
                      to_frame, to_world)

PRIO_AMBIGUOUS, PRIO_CORNER, PRIO_RECOVER = 1, 2, 3


def poly_dist(Q, P):
    """Distance of each point of Q to the polyline P, and whether its foot falls INSIDE the polyline (not on an
    end point: a point beyond the end of P is not evidence about P)."""
    Q = np.asarray(Q, np.float64).reshape(-1, 2)
    P = np.asarray(P, np.float64).reshape(-1, 2)
    if len(P) < 2 or len(Q) == 0:
        return np.full(len(Q), np.inf), np.zeros(len(Q), bool)
    A, AB = P[:-1], P[1:] - P[:-1]
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    u = ((Q[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None]
    uc = np.clip(u, 0.0, 1.0)
    d = np.sqrt(((Q[:, None, :] - (A[None] + uc[..., None] * AB[None])) ** 2).sum(-1))
    j = d.argmin(1)
    rows = np.arange(len(Q))
    uj = u[rows, j]
    inside = ~(((j == 0) & (uj < 0.0)) | ((j == len(P) - 2) & (uj > 1.0)))
    return d[rows, j], inside


def _ground_motion(ev):
    """[P]'s "moves like the ground" 0..1, only when [P] says the measurement can be trusted (`gm_trusted`; it is
    mostly silent on blurred pictures). None = no opinion."""
    gm = ev.get("ground_motion")
    if gm is None or ev.get("gm_trusted", True) is False:
        return None
    return float(gm)


def _robust_dist(Q, P):
    """Median distance of Q to P over the points whose foot is inside P (inf when fewer than 3)."""
    d, inside = poly_dist(Q, P)
    return float(np.median(d[inside])) if inside.sum() >= 3 else float("inf")


# =====================================================================================================================
class Hyp:
    """A rival to the map's continuation: a branch leaving the route, or another line altogether."""
    __slots__ = ("id", "kind", "Pw", "ref_Pw", "ref_Pc", "ref_pose", "score", "n", "rides", "fixed", "born", "last",
                 "s0", "pen", "h0_seen", "src", "conf", "why", "length", "strong")

    def as_dict(self):
        return {"id": self.id, "kind": self.kind, "score": round(self.score, 2), "map": round(self.s0 - self.pen, 2),
                "n": self.n, "fixed": self.fixed, "rides": self.rides, "len_cm": round(self.length * 100),
                "src": self.src, "why": self.why}


class Hypotheses:
    """Competing explanations of what the camera sees (see the module docstring, point 1)."""
    MAX_HYPS = 3
    ASSOC = 0.05           # m: a candidate within this of a hypothesis (floor frame or car frame) is the same thing
    BASELINE = 0.015       # m the car must have moved (as seen at the candidate) to tell "on the floor" from "rides"
    TELL = 0.012           # m: difference between the two frames' distances needed to tell them apart
    COMMIT = 1.5           # the rival must beat the map's strength by this much ...
    MIN_FRAMES = 3         # ... after at least this many sightings ...
    H0_QUIET_S = 0.12      # ... while the map's own continuation has not been seen for this long
    DROP = -2.5
    FORGET_S = 1.2
    SCORE_MIN, SCORE_MAX = -4.0, 6.0
    MIN_BRANCH = 0.08      # m of tail leaving the map that makes a branch hypothesis
    MIN_ADOPT = 0.18       # m of line needed to replace the map (as the first lock)

    def __init__(self, linemap):
        self.map = linemap
        self.reset()

    def reset(self):
        self.hyps = []
        self.last_id = None
        self._ids = 0
        self.ambiguity = 0.0        # 0..1: how close a rival is to taking over (slows the car, turns the head)
        self.aim = None             # world point to look at while undecided
        self.note = ""
        self.used = "chosen"        # which candidate of the last frame went to the map
        self.stats = {"swapped": 0, "committed": 0, "dropped": 0, "tracked": 0, "flipped": 0}
        self._cands = []
        self._ts = None
        self.events = []

    # -- candidates -----------------------------------------------------------------------------------------------
    def _candidate(self, path, conf, ev, src, pose, shift):
        pts = np.asarray(path, np.float64).reshape(-1, 2)
        if len(pts) < 2 or not np.isfinite(pts).all():
            return None
        D = resample(pts + np.array([0.0, shift]))
        length = float(arc(D)[-1]) if len(D) >= 2 else 0.0
        if length < 0.06:
            return None
        return {"D": D, "Dw": to_world(D, pose), "conf": float(conf), "ev": ev or {}, "src": src, "length": length,
                "raw": pts, "rel": ("apart", None, None)}

    def _candidates(self, res, prof, shift):
        pose = self.map.odo.pose_at(res.ts)
        out = []
        usable = bool(res.metric and res.found and (res.coef is not None or getattr(res, "path_m", None))
                      and math.isfinite(float(res.conf)) and res.conf >= prof.min_conf)
        if usable:
            c = self._candidate(line_points(res), res.conf, getattr(res, "evidence", None), "chosen", pose, shift)
            if c is not None:
                out.append(c)
        for k, alt in enumerate((getattr(res, "alternatives", None) or [])[:3]):
            try:
                p = alt.get("p_tape")
                ev = dict(alt.get("evidence") or {})
                if p is not None:
                    ev["p_tape"] = p
                why = str(alt.get("why", "")).lower()
                # what the detector says in words counts as evidence too (real footage: window light "starts at
                # the top of the picture", furniture streaks are "weak")
                if "top" in why:
                    ev.setdefault("top_start", True)
                if "floor" in why and ("above" in why or "not" in why):
                    ev.setdefault("above_floor_edge", True)
                conf = float(p) if p is not None else (0.4 if "weak" in why else 0.6)
                c = self._candidate(alt.get("path_m"), conf, ev, f"alt{k + 1}", pose, shift)
            except (AttributeError, TypeError, ValueError):
                c = None                               # a malformed alternative must never stop the autopilot
            if c is not None:
                c["why"] = str(alt.get("why", ""))[:40]
                out.append(c)
        return out, pose

    def _relation(self, Dw, gate):
        """How a candidate (odometry frame) relates to the map: ("on", dev, None) it follows the route;
        ("branch", dev, k) it follows it up to point k, then leaves; ("off", dev, None) it lies elsewhere;
        ("apart", None, None) it does not overlap the map (beyond its end, or far away)."""
        M = self.map.P
        d2 = ((Dw[:, None, :] - M[None, :, :]) ** 2).sum(-1)
        i = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(Dw)), i])
        t = tangents(M)[i]
        lat = np.abs((Dw[:, 0] - M[i, 0]) * t[:, 1] - (Dw[:, 1] - M[i, 1]) * t[:, 0])
        interior = (i > 0) & (i < len(M) - 1)
        dev_pt = np.where(interior, lat, dist)
        s = arc(Dw)
        probe = interior & (s <= 0.45)
        if probe.sum() < 2:
            return ("apart", None, None)
        dev = float(np.median(dev_pt[probe]))
        if dev > gate:
            return ("off", dev, None)
        bad = interior & (dev_pt > max(gate, 0.05)) & (s > 0.10)
        for k in range(len(bad) - 2):
            if bad[k] and bad[k + 1] and bad[k + 2]:
                trim = k
                while trim > 0 and dev_pt[trim - 1] > max(0.25 * gate, 0.015):
                    trim -= 1
                return ("branch", dev, trim)
        return ("on", dev, None)

    # -- before the map ingests the frame ---------------------------------------------------------------------------
    def pre(self, res, cfg, prof, now):
        """Choose which candidate of this frame goes to the map (the detector's choice, or one of its alternatives
        when that one continues the route and the choice does not). Returns the TrackResult to ingest."""
        m = self.map
        self._cands, self._ts = [], None
        if res is None or res.frame_id < 0 or res.frame_id == self.last_id:
            return res
        self.last_id = res.frame_id
        self.used, self.note = "chosen", ""
        if m.spread_deg(res.ts) > SPREAD_SKIP_DEG:
            self.note = "head moving: frame not used"     # [T2] (see linemap.SPREAD_SKIP_DEG)
            return res
        shift = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05) if cfg["steer_mode"] == "servo" else 0.0
        cands, pose = self._candidates(res, prof, shift)
        self._cands, self._ts, self._pose = cands, res.ts, pose
        if not cands:
            return res
        chosen = cands[0] if cands[0]["src"] == "chosen" else None
        if m.empty():
            return res
        age = clamp(res.ts - m.t_seen, 0.0, 0.25) if m.t_seen is not None else 0.25
        gate = prof.gate_base + prof.gate_per_s * age
        out = res
        for c in cands:
            if self._backwards(c["Dw"]):
                # the tracer started from the FAR end of a piece of the route (the head turned towards a leg that
                # runs across the picture): same line, read the other way. Merged as it is, the map folds back on
                # itself (a zigzag of the same leg) and the corner planner sees nonsense.
                for k in ("D", "Dw", "raw"):
                    c[k] = c[k][::-1].copy()
                if c is chosen:
                    out = replace(res, path_m=[(float(x), float(z)) for x, z in c["raw"]], end_in_view=False)
                    self.stats["flipped"] += 1
            c["rel"] = self._relation(c["Dw"], gate)
        # what the perception says about its own choice scales its confidence (a doubtful line builds a weak memory)
        # (only where the route memory does not already vouch for it)
        rel = chosen["rel"][0] if chosen is not None else None
        if chosen is not None and rel != "on":
            f = self._evidence_factor(chosen["ev"])
            if f < 0.999:
                out = replace(out, conf=float(res.conf) * f)
                self.note = f"evidence x{f:.2f}"
        if rel in ("on", "branch"):
            # a SUDDEN change of direction beyond the end of the route memory (nothing there to contradict it):
            # the part after the kink is not taken on trust, it becomes a branch hypothesis that needs evidence
            k = self._kink_beyond(chosen["Dw"]) if rel == "on" else None
            if k is not None:
                chosen["pretrim"] = k
                pts = chosen["D"][:k] - np.array([0.0, shift])
                self.note = "sudden turn ahead: waiting for evidence"
                return replace(out, path_m=[(float(x), float(z)) for x, z in pts], end_in_view=False,
                               z_span=(float(pts[0, 1]), float(pts[:, 1].max())))
            return out
        # the choice lies off the route (or does not touch it): does an alternative continue the route? Without a
        # choice at all (the detector saw no tape) an alternative takes the line's place only if the perception
        # itself rates it as tape: a weak streak that happens to lie where the route goes is still a streak
        good = [c for c in cands if c is not chosen and c["rel"][0] in (("on",) if rel == "apart" else ("on", "branch"))
                and self._evidence_factor(c["ev"]) >= 0.999
                and (chosen is not None or float(c["ev"].get("p_tape") or 0.0) >= 0.5)]
        if not good:
            return out
        best = min(good, key=lambda c: (c["rel"][0] != "on", c["rel"][1]))
        self.used = best["src"]
        self.stats["swapped"] += 1
        self.note = f"{best['src']} continues the route"
        return self._as_result(res, best)

    def _backwards(self, Dw, near=0.04):
        """Does a detection (odometry frame) run along the route memory AGAINST its order?"""
        M = self.map.P
        if len(M) < 4 or len(Dw) < 4:
            return False
        d2 = ((Dw[:, None, :] - M[None, :, :]) ** 2).sum(-1)
        i = d2.argmin(1)
        on = np.sqrt(d2[np.arange(len(Dw)), i]) < near
        if on.sum() < 4:
            return False
        idx = i[on]
        steps = np.diff(idx)
        return bool(idx[-1] - idx[0] <= -3 and (steps < 0).sum() >= 2 * max((steps > 0).sum(), 1))

    KINK_DEG = 30.0        # direction change over 6 cm that counts as "sudden" (a 20 cm radius bend makes 17 deg)

    def _kink_beyond(self, Dw):
        """Index of the first point of a detection (odometry frame) where it turns suddenly BEYOND the end of the
        map, or None. At least 8 cm of line must come before it (what the car is following is never cut)."""
        M = self.map.P
        if len(M) < 4 or len(Dw) < 9:
            return None
        tm = M[-1] - M[-4]
        if float((Dw[-1] - M[-1]) @ tm) <= 0.0:            # the detection ends within the map: nothing new
            return None
        d = Dw[3:] - Dw[:-3]                               # chords over 6 cm
        h = np.arctan2(d[:, 0], d[:, 1])
        turn = np.abs((h[3:] - h[:-3] + math.pi) % (2 * math.pi) - math.pi)      # turn[j]: around point j + 3
        for j in np.nonzero(turn > math.radians(self.KINK_DEG))[0]:
            k = int(j) + 3
            if k < 4 or len(Dw) - k < 4:
                continue
            # (a turn the map already knows - a corner accepted earlier - is not news)
            if float(np.mean(poly_dist(Dw[k + 2:k + 8], M)[0] > 0.03)) > 0.5:
                return k
            return None
        return None

    @staticmethod
    def _evidence_factor(ev):
        f = 1.0
        if ev.get("above_floor_edge"):
            f *= 0.4
        if ev.get("top_start"):
            f *= 0.8
        gm = _ground_motion(ev)
        if gm is not None and gm < 0.3:
            f *= 0.7
        if ev.get("width_ok") is False:
            f *= 0.7
        return f

    @staticmethod
    def _as_result(res, cand):
        """A TrackResult that carries an alternative as the line (never an 'end of line': it is not the tracer's)."""
        pts = cand["raw"]
        n = min(len(pts), 8)
        try:
            coef = tuple(np.polyfit(pts[:n, 1], pts[:n, 0], 1)) if np.ptp(pts[:n, 1]) > 0.02 else (0.0, float(pts[0, 0]))
        except (np.linalg.LinAlgError, ValueError):
            coef = (0.0, float(pts[0, 0]))
        return replace(res, found=True, path_m=[(float(x), float(z)) for x, z in pts], coef=coef,
                       z_span=(float(pts[0, 1]), float(pts[:, 1].max())), conf=min(float(cand["conf"]), 0.8),
                       end_in_view=False, gaps_m=[], junction_m=None, reason="alternative line (route memory)")

    # -- after the map's verdict ------------------------------------------------------------------------------------
    def after(self, status, cfg, prof, now):
        """Update the rival hypotheses with what the map did not take, and decide. Returns True when a rival was
        committed to the map this frame."""
        m = self.map
        cands, ts = self._cands, self._ts
        if ts is None:
            self._decay(now)
            return False
        self._cands, self._ts = [], None
        pose = self._pose
        rivals, accepted = [], None
        for c in cands:
            kind = c["rel"][0]
            used = c["src"] == self.used
            if used:
                if status in ("accepted", "stub", "relock"):
                    trim = (m.judged or {}).get("trim")
                    pre = c.get("pretrim")
                    if pre is not None:                  # (the kink beyond the map: cut before the map saw it)
                        trim = pre if trim is None or trim < 3 else min(trim, pre)
                    accepted = c["Dw"][:trim] if trim is not None and trim >= 3 else c["Dw"]
                    if trim is not None and trim >= 3:
                        rivals.append(self._tail(c, max(trim - 1, 0), "branch"))
                elif status == "rejected":
                    rivals.append(self._tail(c, 0, "line"))
            elif kind == "branch":
                rivals.append(self._tail(c, c["rel"][2], "branch"))
            elif kind in ("off", "apart"):
                rivals.append(self._tail(c, 0, "line"))
        rivals = [r for r in rivals if r is not None]
        if accepted is not None and len(accepted) >= 2:
            m.erode_unseen(accepted)
        seen_ids = set()
        for r in rivals:
            h = self._associate(r, pose, now)
            if h is not None:
                seen_ids.add(h.id)
        # the map's side of each contest, and rivals not seen this frame
        Pc_map = to_frame(m.P, m.odo.pose) if not m.empty() else np.zeros((0, 2))
        C = m.conf_now(now, prof.forget_s) if not m.empty() else np.zeros(0)
        for h in list(self.hyps):
            self._map_side(h, accepted, status, Pc_map, C, now)
            if h.id not in seen_ids:
                vis = m.visible(to_frame(h.Pw, m.odo.pose)).any() if m.cam is not None else False
                h.score = max(h.score - (0.5 if vis else 0.1), self.SCORE_MIN)
            if h.score <= self.DROP or now - h.last > self.FORGET_S:
                self.hyps.remove(h)
                self.stats["dropped"] += 1
        return self._decide(prof, now, ts)

    def _decay(self, now):
        for h in list(self.hyps):
            if now - h.last > self.FORGET_S:
                self.hyps.remove(h)
                self.stats["dropped"] += 1
        if not self.hyps:
            self.ambiguity, self.aim = 0.0, None

    def _tail(self, c, k, kind):
        k = int(k or 0)
        D, Dw = c["D"][k:], c["Dw"][k:]
        if len(D) < 3:
            return None
        length = float(arc(D)[-1])
        if length < (self.MIN_BRANCH if kind == "branch" else 0.10):
            return None
        # (a branch keeps one point of the route as its anchor: the graft starts there)
        return {"D": D, "Dw": Dw, "kind": kind, "conf": c["conf"], "ev": c["ev"], "src": c["src"], "length": length,
                "why": c.get("why", "")}

    def _associate(self, r, pose, now):
        best, best_d = None, self.ASSOC
        info = None
        for h in self.hyps:
            dw = _robust_dist(r["Dw"][::2], h.ref_Pw)
            dc = _robust_dist(r["D"][::2], h.ref_Pc)
            d = min(dw, dc)
            if d < best_d:
                best, best_d, info = h, d, (dw, dc)
        if best is None:
            return self._new(r, pose, now)
        h = best
        dw, dc = info
        # how far something lying on the floor has moved in the car's frame since the reference sighting
        moved = float(np.abs(to_frame(h.ref_Pw, pose) - h.ref_Pc).max()) if len(h.ref_Pw) else 0.0
        gain = 0.25 + 0.4 * (r["conf"] - 0.6)
        verdict = "seen"
        if moved >= self.BASELINE and abs(dw - dc) >= self.TELL:
            if dw < dc:
                gain += 0.3 * clamp(moved / 0.02, 0.5, 1.5)
                h.fixed += 1
                verdict = "on the floor"
            else:
                gain = -1.0
                h.rides += 1
                verdict = "rides with the car"
            h.ref_Pw, h.ref_Pc, h.ref_pose = r["Dw"], r["D"], pose
        elif moved >= 4 * self.BASELINE:
            h.ref_Pw, h.ref_Pc, h.ref_pose = r["Dw"], r["D"], pose      # cannot tell (a line along the motion)
        gain += self._evidence_gain(r["ev"])
        if gain > 0 and float(r["ev"].get("blur") or 0.0) > 0.6:
            gain *= 0.5
        h.score = clamp(h.score + gain, self.SCORE_MIN, self.SCORE_MAX)
        h.strong = h.strong or self._strong(r["ev"])
        h.n += 1
        h.last, h.Pw, h.conf, h.src, h.length = now, r["Dw"], r["conf"], r["src"], r["length"]
        h.why = verdict
        if h.kind == "line" and r["kind"] == "branch":
            h.kind = "branch"
        return h

    @staticmethod
    def _evidence_gain(ev):
        g = 0.0
        gm = _ground_motion(ev)
        if gm is not None:
            g += 1.2 * (float(gm) - 0.5)
        if ev.get("above_floor_edge"):
            g -= 1.5
        if ev.get("top_start"):
            g -= 0.5
        w = ev.get("width_ok")
        if w is False:
            g -= 0.8
        elif w is True:
            g += 0.15
        p = ev.get("p_tape")
        if p is not None:
            g += 1.0 * (float(p) - 0.5)
        return g

    @staticmethod
    def _strong(ev):
        """The perception itself says this is tape lying on the floor."""
        gm, p = _ground_motion(ev), ev.get("p_tape")
        return bool((gm is not None and gm >= 0.7) or (p is not None and p >= 0.8)) and not ev.get("above_floor_edge")

    def _new(self, r, pose, now):
        if len(self.hyps) >= self.MAX_HYPS:
            worst = min(self.hyps, key=lambda h: h.score)
            if worst.score > 0.0:
                return None
            self.hyps.remove(worst)
        h = Hyp()
        self._ids += 1
        h.id, h.kind = self._ids, r["kind"]
        h.Pw = h.ref_Pw = r["Dw"]
        h.ref_Pc, h.ref_pose = r["D"], pose
        h.score = 0.2 + 0.4 * (r["conf"] - 0.6) + self._evidence_gain(r["ev"])
        # geometry: a branch that doubles back (more than ~110 deg from the route) is not how a tape path turns
        if r["kind"] == "branch" and not self.map.empty() and len(r["Dw"]) >= 4:
            M = self.map.P
            k = int(np.argmin(((M - r["Dw"][0]) ** 2).sum(1)))
            tm = tangents(M)[k]
            tb = r["Dw"][min(len(r["Dw"]) - 1, 5)] - r["Dw"][0]
            nb = math.hypot(*tb)
            if nb > 1e-6 and float(tm @ tb) / nb < math.cos(math.radians(110)):
                h.score -= 0.8
        h.n, h.rides, h.fixed, h.born, h.last = 1, 0, 0, now, now
        h.strong = self._strong(r["ev"])
        h.s0, h.pen, h.h0_seen = 0.0, 0.0, now
        h.src, h.conf, h.why, h.length = r["src"], r["conf"], "new", r["length"]
        self.hyps.append(h)
        self.stats["tracked"] += 1
        return h

    def _map_side(self, h, accepted, status, Pc_map, C, now):
        """Strength of the map's own continuation against rival h: how confidently / how often the contested part
        was seen; `pen` grows when the camera looks at it and does not see it, shrinks when it is seen."""
        m = self.map
        if len(Pc_map) < 2:
            h.s0 = 0.0
            return
        if h.kind == "branch":
            k = int(np.argmin(((m.P - h.Pw[0]) ** 2).sum(1)))
            sel = np.arange(k + 2, min(k + 2 + 15, len(m.P)))            # the 30 cm of route beyond the fork
        else:
            ahead = np.nonzero(Pc_map[:, 1] > m.shift)[0]
            sel = ahead[:30]
        if len(sel) == 0:
            h.s0 = 0.0
            supported = False
        else:
            c = float(C[sel].mean())
            n = float(m.N[sel].mean())
            h.s0 = 2.5 * min(c, 1.0) * (0.5 + 0.5 * clamp((n - 1.0) / 3.0, 0.0, 1.0))
            supported = False
            if accepted is not None and len(accepted) >= 2 and status in ("accepted", "stub", "relock"):
                d = np.sqrt(((m.P[sel][:, None, :] - accepted[None, :, :]) ** 2).sum(-1)).min(1)
                supported = int((d < 0.03).sum()) >= 3
            if supported:
                # the route is being seen where the memory says: the rival cannot be ahead of it
                h.pen = max(h.pen - 0.5, -1.0)
                h.h0_seen = now
                h.score = min(h.score, h.s0 - h.pen - 1.0)
            elif m.visible(Pc_map[sel]).sum() >= 3:
                h.pen = min(h.pen + 0.35, 4.0)

    def _decide(self, prof, now, ts):
        m = self.map
        self.ambiguity, self.aim = 0.0, None
        winner = None
        for h in self.hyps:
            lead = h.score - (h.s0 - h.pen)
            need = self.MIN_BRANCH if h.kind == "branch" else self.MIN_ADOPT
            quiet = now - h.h0_seen > self.H0_QUIET_S or h.s0 <= 0.0
            # a standing car cannot tell a reflection from a line by its motion: against a confident memory the
            # rival needs to have been seen staying on the floor while the car moved (or the perception's word)
            proven = h.fixed >= 1 or h.s0 <= 0.3 or h.strong
            if (lead >= self.COMMIT and h.n >= self.MIN_FRAMES and h.length >= need and quiet and proven
                    and h.rides <= h.fixed and now - h.last < 0.2):
                if winner is None or lead > winner[0]:
                    winner = (lead, h)
            if h.n >= 2 and h.score > 0.0 and now - h.last < 0.4:
                a = clamp((lead + 1.0) / (self.COMMIT + 1.0), 0.0, 1.0)
                if a > self.ambiguity:
                    self.ambiguity, self.aim = a, h.Pw[min(len(h.Pw) - 1, 12)]
        if winner is None:
            return False
        h = winner[1]
        conf = C_NEW_MAX * clamp(h.conf, 0.3, 1.0) * 0.8
        ok = m.graft(h.Pw, conf, now, prof, h.n, ts) if h.kind == "branch" else m.adopt(h.Pw, conf, now, prof, h.n, ts)
        if ok:
            self.stats["committed"] += 1
            self.events.append(("route", "Route memory: the line %s (%d sightings, score %.1f against %.1f)."
                                % ("turns here: new direction accepted" if h.kind == "branch"
                                   else "is here: new line accepted", h.n, h.score, h.s0 - h.pen), "info", None))
            self.hyps = []
            self.ambiguity, self.aim = 0.0, None
        return ok

    def snapshot(self):
        return {"n": len(self.hyps), "ambiguity": round(self.ambiguity, 2), "used": self.used, "note": self.note,
                "rivals": [h.as_dict() for h in self.hyps], **self.stats}


# =====================================================================================================================
def turn_memory(linemap, pilot, prof, now, point=False):
    """Does the car remember which way the line went? (side: +1 right / -1 left / 0 no memory, bearing in degrees
    from the camera towards where the line should be, why). point=True adds the remembered / predicted point of the
    line (odometry frame, or None), that the recovery's arc aims at."""
    m = linemap
    shift = m.shift
    if not m.empty() and len(m.P) >= 3:
        Pc = to_frame(m.P, m.odo.pose)
        C = m.conf_now(now, prof.forget_s)
        if float(C[-6:].max()) >= 0.05:
            ext = predict_from(Pc, 0.25)
            x, z = (ext[-1] if len(ext) else Pc[-1])
            z -= shift
            if abs(x) >= 0.06:
                bearing = math.degrees(math.atan2(x, z)) if z > 0.03 else math.copysign(70.0, x)
                if abs(bearing) >= 12.0:
                    out = (1 if x > 0 else -1), bearing, "route memory"
                    return out + (to_world(np.array([[x, z + shift]]), m.odo.pose)[0],) if point else out
    s = float(getattr(pilot, "steer", 0.0) or 0.0)
    if abs(s) >= 0.35:
        out = (1 if s > 0 else -1), math.copysign(30.0, s), "steering when lost"
    else:
        out = 0, 0.0, "no memory"
    return out + (None,) if point else out


class Recovery:
    """Lost-line state machine (see the module docstring, point 2). Phases:

        brake -> look -> beep -> reverse -> look2 -> arc -> alert -> (give up: autopilot off)     with a turn memory
        brake -> scan ------------------------------------> alert -> (give up)                     without memory
        any phase -> rejoin (the route memory accepted fresh detections) -> done

    `arc`: the planned arc to rejoin. Slowly forward, steering (pure pursuit, at most full lock) towards the point
    where the route memory says the line is, the head looking that way, for at most `recover_arc_cm`; it stops at
    once when the line is seen (rejoin) or an obstacle is near. Without a memory of the turn it never moves.

    While it is active the car's output is this machine's (state "search" for the console, the LED and the logs),
    the following model keeps running underneath: when the map accepts detections again, it is the model's own
    steering that rejoins the line, slowly at first."""
    DWELL_S = 0.7            # one head position (servo travel + camera delay + two or three frames)
    BEEP_S = 0.8             # between the beep and the first movement backwards
    REVERSE_STEER = 0.5      # steering (away from the turn side) while reversing: the nose swings towards the line
    NEED_GOOD = 3            # detections accepted IN A ROW before driving on (4 without memory)
    REJOIN_M = 0.15          # m driven slowly after the line is found again
    ALERT_EVERY_S = 4.0
    REVERSE_AGAIN_M = 0.30   # the car must have driven this far forward before it may reverse again

    def __init__(self, linemap):
        self.map = linemap
        self.reset()

    def reset(self):
        self.phase = None
        self.t0 = 0.0
        self.side, self.bearing, self.why = 0, 0.0, ""
        self.good = 0
        self.seen_mark = self.frame_mark = None
        self.steps = []
        self.reversed_m = 0.0
        self.rev_from = None
        self.last_reverse_at = None      # odometry distance when the last reverse ended
        self.v_pct = 0.0
        self.steer = 0.0
        self.head = None
        self.cap = None
        self.rejoin_from = None
        self.alert_t = None
        self.last_yaw = self.found_yaw = None    # head yaw of the current look / of the look that found the line
        self.target = None               # odometry-frame point the arc aims at (the remembered line)
        self.arc_from = None             # odometry distance where the arc started
        self.arc_used = False            # one arc per loss
        self.events = []
        self.count = 0
        self.t_begin = None

    @property
    def active(self):
        return self.phase is not None

    def _enter(self, phase, now):
        self.phase, self.t0 = phase, now

    def _begin(self, pilot, out, cfg, prof, now, v_pct):
        m = self.map
        self.side, self.bearing, self.why, self.target = turn_memory(m, pilot, prof, now, point=True)
        self.arc_from, self.arc_used = None, False
        self.count += 1
        self.t_begin = now
        self.good, self.seen_mark, self.frame_mark = 0, m.now_seen, m.last_id
        self.v_pct = max(float(v_pct), 0.0)
        self.steer = float(getattr(pilot, "steer", 0.0) or 0.0)
        self.reversed_m, self.rev_from, self.alert_t = 0.0, None, None
        self.last_yaw, self.found_yaw = None, None
        head = bool(cfg["recover_head"]) and cfg["vision_mode"] != "simple"
        far_enough = self.last_reverse_at is None or m.odo.distance - self.last_reverse_at >= self.REVERSE_AGAIN_M
        can_reverse = float(cfg["recover_reverse_cm"]) > 0 and far_enough
        if self.side:
            steps = (["look"] if head else []) + (["beep", "reverse"] if can_reverse else []) + ["look2"] \
                + (["arc"] if float(cfg["recover_arc_cm"]) > 0 else [])
            text = (f"Line lost: it went to the {'right' if self.side > 0 else 'left'} ({self.why}). "
                    f"Stopping and looking there.")
        else:
            steps = ["scan"]
            text = "Line lost with no memory of where it went: stopping and scanning."
        self.steps = steps + ["alert"]
        self.events.append(("lost", text, "warn", "recover_stop"))
        self._enter("brake", now)

    def _next(self, now):
        self._enter(self.steps.pop(0) if self.steps else "alert", now)

    def _look_seq(self, wide):
        b = clamp(abs(self.bearing), 15.0, 40.0)
        seq = [(b, None), (min(b + 20.0, 55.0), 8.0), (0.5 * b, 8.0)]
        if wide:
            seq = [(min(b + 10.0, 50.0), 8.0), (0.5 * b, None), (-15.0, None), (b, 14.0)]
        return [(self.side * y, p) for y, p in seq]

    SCAN_SEQ = [(0.0, 10.0), (-30.0, None), (30.0, None), (-50.0, 8.0), (50.0, 8.0), (0.0, None)]
    ALERT_SEQ = [(-40.0, None), (0.0, 8.0), (40.0, None), (0.0, None)]

    def step(self, pilot, out, res, cfg, prof, now, dt, v_cmd_pct):
        """Returns the output to drive with (the model's own, or the recovery's)."""
        m = self.map
        lost = out.state == "search" or (out.stop and out.state == "lost")
        self.head, self.cap = None, None
        if self.phase is None:
            # (before the first lock there is nothing to recover: the autopilot only starts on a steady line)
            if not lost or not cfg["recover_enabled"] or not m.locked_once:
                return out
            self._begin(pilot, out, cfg, prof, now, v_cmd_pct)
        if out.stop and out.state == "end":
            self.phase = None
            return out
        # detections accepted by the route memory IN A ROW (a rejected or empty frame starts the count again: a
        # reflection that happens to fall on the remembered line once is not the line)
        if m.last_id != self.frame_mark:
            self.frame_mark = m.last_id
            if m.now_seen is not None and m.now_seen != self.seen_mark:
                self.seen_mark = m.now_seen
                self.good += 1
            elif self.phase != "rejoin":
                self.good = 0
        need = self.NEED_GOOD + (0 if self.side else 1)

        if self.phase == "rejoin":
            if lost:                                   # lost again while rejoining: look again (no second reverse)
                arc = ["arc"] if self.side and not self.arc_used and float(cfg["recover_arc_cm"]) > 0 else []
                self.steps = (["look2"] + arc + ["alert"]) if self.side else ["scan", "alert"]
                self.good = 0
                self._next(now)
            else:
                v_creep = float(cfg["min_drive"]) / 100.0 * float(cfg["car_speed_mps"])
                self.cap = max(1.3 * v_creep, 0.08)
                if m.odo.distance - self.rejoin_from >= self.REJOIN_M:
                    self.phase = None
                    self.events.append(("recovered", "Line found again: driving on.", "info", "recovered"))
                return out
        if self.good >= need and not lost:
            if self.phase == "reverse":
                self._end_reverse()
            if self.phase == "arc":
                self.steer = float(out.steer)          # (the model takes over from the arc's steering, smoothly)
            self.found_yaw = self.last_yaw
            self.rejoin_from = m.odo.distance
            self._enter("rejoin", now)
            self.v_pct = 0.0
            return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "line seen again")

        t = now - self.t0
        vmax = float(cfg["car_speed_mps"])
        if self.phase == "brake":
            # a smooth stop: the speed ramps down at the planned braking, the steering is held
            self.v_pct = max(self.v_pct - prof.decel / vmax * 100.0 * dt, 0.0)
            if self.v_pct < float(cfg["min_drive"]):
                self.v_pct = 0.0
            if self.v_pct <= 0.0 and t >= 0.2:
                self._next(now)
            return self._hold(pilot, out, cfg, prof, now, self.v_pct, self.steer, "stopping")
        if self.phase in ("look", "look2", "scan"):
            seq = self.SCAN_SEQ if self.phase == "scan" else self._look_seq(self.phase == "look2")
            k = int(t / self.DWELL_S)
            if k >= len(seq):
                self._next(now)
                return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "looking")
            self._head(seq[k], now, "lost line: looking " + ("around" if not self.side else
                                                             "right" if self.side > 0 else "left"))
            if self.side:                              # the wheels already point where the line went
                self.steer += clamp(self.side * 0.6 - self.steer, -2.0 * dt, 2.0 * dt)
            return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "looking")
        if self.phase == "beep":
            if t < dt * 1.5:
                self.events.append(("reverse", f"Backing up a little (at most {int(cfg['recover_reverse_cm'])} cm) "
                                               f"to find the line.", "warn", "reverse_beep"))
            self._head((self.side * 20.0, 8.0), now, "lost line: before reversing")
            self.steer += clamp(-self.side * self.REVERSE_STEER - self.steer, -2.0 * dt, 2.0 * dt)
            if t >= self.BEEP_S:
                self.rev_from = m.odo.distance
                self._next(now)
            return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "about to reverse")
        if self.phase == "reverse":
            limit = float(cfg["recover_reverse_cm"]) / 100.0
            v_min = max(float(cfg["min_drive"]) / 100.0 * vmax, 0.02)
            done = m.odo.distance - self.rev_from
            self._head((self.side * 20.0, 8.0), now, "lost line: reversing")
            # stop a little early: the car rolls on (and the start kick may have pushed it). The time limit holds
            # the distance even when the odometry does not see the car move (no wheel encoders; the camera's
            # motion estimate may be silent backwards): at the slowest drive it covers 90 % of the limit
            if done >= limit - 0.01 or t > 0.9 * limit / v_min + 0.15 or self.good >= 1:
                self._end_reverse()
                self._next(now)
                return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "reversed")
            return self._hold(pilot, out, cfg, prof, now, -float(cfg["min_drive"]), self.steer, "reversing")
        if self.phase == "arc":
            return self._arc(pilot, out, cfg, prof, now, dt, t)
        # alert: stay stopped, keep looking, tell the people around
        if self.alert_t is None or now - self.alert_t >= self.ALERT_EVERY_S:
            first = self.alert_t is None
            self.alert_t = now
            self.events.append(("lost_alert", "Line not found: the car stays stopped and keeps looking. "
                                              "Put it back on the line or take over." if first else
                                "Still looking for the line.", "danger" if first else "warn", "recover_alert"))
        if t > float(cfg["recover_wait_s"]):
            self.phase = None
            return AutoOutput(0.0, 0.0, "lost", stop=True)
        self._head(self.ALERT_SEQ[int(t / 1.2) % len(self.ALERT_SEQ)], now, "lost line: waiting")
        self.steer += clamp(0.0 - self.steer, -1.0 * dt, 1.0 * dt)
        return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "waiting (alert)")

    def _arc(self, pilot, out, cfg, prof, now, dt, t):
        """The planned arc towards the remembered line (see the class docstring)."""
        m = self.map
        vmax = float(cfg["car_speed_mps"])
        if self.arc_from is None:
            self.arc_from, self.arc_used = m.odo.distance, True
        done = m.odo.distance - self.arc_from
        L = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
        steer, reached = float(self.side), False
        if self.target is not None:
            x, z = to_frame(np.asarray(self.target).reshape(1, 2), m.odo.pose)[0]
            reached = math.hypot(x, z - m.shift) < 0.05 or z < m.shift - 0.05     # under / behind the front axle
            if z > 0.02 and not reached:
                kappa = 2.0 * x / (x * x + z * z)
                steer = clamp(math.atan(kappa * L) / math.radians(float(cfg["steer_max_deg"])), -1.0, 1.0)
                if steer * self.side < 0.3:
                    steer = 0.3 * self.side                   # (always towards the side the line went)
            yaw = math.degrees(math.atan2(x, max(z - m.shift, 0.03)))
            self._head((clamp(yaw, -50.0, 50.0) if self.side * yaw > 10.0 else self.side * 15.0, 8.0), now,
                       "lost line: arc towards it")
        else:
            self._head((self.side * 30.0, 8.0), now, "lost line: arc towards it")
        self.steer += clamp(steer - self.steer, -2.0 * dt, 2.0 * dt)
        arc_m = float(cfg["recover_arc_cm"]) / 100.0
        v_creep = max(float(cfg["min_drive"]) / 100.0 * vmax, 0.02)
        # (the time limit bounds the distance even if the odometry does not see the car move)
        if done >= arc_m or reached or t > 1.2 * arc_m / v_creep + 1.0:
            self._next(now)
            return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "arc done")
        # creep, gently from the stop; never into an obstacle
        v_lim = getattr(pilot, "v_limit", None)
        creep = float(cfg["min_drive"])
        if v_lim is not None and float(v_lim) < 1.2 * creep / 100.0 * vmax:
            return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "arc: obstacle")
        if abs(self.steer - steer) > 0.3:
            return self._hold(pilot, out, cfg, prof, now, 0.0, self.steer, "arc: steering first")
        return self._hold(pilot, out, cfg, prof, now, creep, self.steer, "arc towards the line")

    def _end_reverse(self):
        m = self.map
        if self.rev_from is not None:
            self.reversed_m += m.odo.distance - self.rev_from
            self.last_reverse_at = m.odo.distance
            self.rev_from = None

    def _head(self, yp, now, reason):
        self.last_yaw = float(yp[0])
        self.head = {"yaw_deg": float(yp[0]), "pitch_add": yp[1], "reason": reason, "until": now + 0.3,
                     "priority": PRIO_RECOVER}

    def _hold(self, pilot, out, cfg, prof, now, v_pct, steer, what):
        """The recovery's own output; the model's steering / speed state follows it, so that it takes over smoothly."""
        for name, val in (("steer", steer), ("target_steer", steer), ("v_plan", 0.0)):
            if hasattr(pilot, name):
                try:
                    setattr(pilot, name, val)
                except AttributeError:
                    pass
        plan = dict(out.plan or {})
        plan.setdefault("model", getattr(pilot, "name", ""))
        plan["limit"] = "lost line: " + what
        plan["v"] = round(v_pct / 100.0 * float(cfg["car_speed_mps"]), 2)
        return AutoOutput(steer, v_pct, "search", plan=plan)

    def snapshot(self, now):
        if self.phase is None:
            return None
        arc = 0.0 if self.arc_from is None else self.map.odo.distance - self.arc_from
        return {"phase": self.phase, "side": self.side, "why": self.why, "t": round(now - (self.t_begin or now), 1),
                "reversed_cm": round(self.reversed_m * 100, 1), "arc_cm": round(arc * 100, 1), "good": self.good}


# =====================================================================================================================
def reach(cfg, boost=0.0):
    """(curvature at full steering lock, curvature with the corner manoeuvre's torque vectoring), 1/m at the
    rear wheels. Wheel-speed steering has no lock: (inf, inf)."""
    if cfg["steer_mode"] != "servo":
        return float("inf"), float("inf")
    L = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
    k = math.tan(math.radians(float(cfg["steer_max_deg"]))) / L
    if boost <= 0.0:
        return k, k
    left, right = vector_torque(50.0, 1.0, cfg, boost)
    return k, k * vectored_yaw_gain(left, right, 1.0, cfg)


def find_corner(P, k_reach, min_angle_deg=35.0):
    """The first corner ahead that is tighter than the car can turn: dict(s0, s1 distance from the car along the line
    to its start / end, angle (rad, + = right), side, i0, i1, P resampled line, s, exit_m of line known beyond it),
    or None. `P`: the line ahead in the pilot frame."""
    if len(P) < 6 or not math.isfinite(k_reach):
        return None
    Pg, s, kap = _curvature_profile(P)
    tight = (np.abs(kap) > 1.15 * k_reach) & (s > 0.0)
    idx = np.nonzero(tight)[0]
    if idx.size == 0:
        return None
    i0 = i1 = int(idx[0])
    for i in idx[1:]:
        if i - i1 <= 3:
            i1 = int(i)
        else:
            break
    T = tangents(Pg)
    a, b = max(i0 - 3, 0), min(i1 + 3, len(Pg) - 1)
    h0, h1 = math.atan2(T[a, 0], T[a, 1]), math.atan2(T[b, 0], T[b, 1])
    angle = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
    # [T2] a corner whose exit leaves the picture by its side is seen with a short exit (6-10 cm): the smoothed
    # tangent there is pulled back towards the first leg (the smoothing pads the end) and the corner "vanished"
    # half-way through the approach (end-to-end simulator, 90 deg zigzag). The raw chords on either side of the
    # sharpest point measure it as it is.
    R = _resample(np.asarray(P, np.float64), 0.02)
    iv = i0 + int(np.argmax(np.abs(kap[i0:i1 + 1])))
    vertex = Pg[iv].copy()
    if len(R) == len(Pg):
        p0, p1 = R[max(iv - 6, 0)], R[max(iv - 1, 0)]
        q0, q1 = R[min(iv + 1, len(R) - 1)], R[min(iv + 6, len(R) - 1)]
        if math.hypot(*(p1 - p0)) > 0.03 and math.hypot(*(q1 - q0)) > 0.03:
            raw = (math.atan2(*(q1 - q0)) - math.atan2(*(p1 - p0)) + math.pi) % (2 * math.pi) - math.pi
            if raw * angle >= 0.0 and abs(raw) > abs(angle) and float(s[-1] - s[i1]) < 0.12:
                angle = raw          # (only for a short exit: elsewhere the raw chords add the map's own jitter)
                h0 = math.atan2(*(p1 - p0))
            # the corner point: where the two legs meet (exact for a kink, the virtual corner of a rounded one)
            u = np.array([math.sin(h0), math.cos(h0)])
            w = np.array([math.sin(h0 + angle), math.cos(h0 + angle)])
            den = u[0] * w[1] - u[1] * w[0]
            if abs(den) > 0.2:
                t = ((q0 - p1)[0] * w[1] - (q0 - p1)[1] * w[0]) / den
                cand = p1 + t * u
                if math.hypot(*(cand - R[iv])) < 0.08:
                    vertex = cand
    if abs(angle) < math.radians(min_angle_deg):
        return None
    return {"s0": float(s[i0]), "s1": float(s[i1]), "angle": angle, "side": 1 if angle > 0 else -1, "i0": i0, "i1": i1,
            "P": Pg, "s": s, "exit_m": float(s[-1] - s[i1]),
            "k_peak": float(np.abs(kap[i0:i1 + 1]).max()), "vertex": vertex, "h_in": h0}


def smooth_cut_m(c, k_reach):
    """How far (m) the car would leave the line if it just drove a corner found by find_corner at the tightest
    radius it can steer (1 / k_reach), without stopping: the arc tangent to both legs passes this far from the
    corner. A kink of angle a: R (1 / cos(a/2) - 1) (27 deg: 0.7 cm, 45 deg: 2 cm, 90 deg: 10 cm); a bend whose
    tightest radius r (1 / its peak curvature, measured over 10 cm chords) is below R: (R - r) (1 / cos(a/2) - 1).

    [T2] (round 5b, end-to-end simulator): the manoeuvre used to start on every corner tighter than the lock,
    also on the 25 deg kink of an S-bend and the chicane of the loop (full lock, creep, stop-and-search in the
    middle of a bend the models drive within 1-2 cm). Now only where driving it smoothly would cost more than
    `CUT_TOL_M`."""
    a = abs(float(c["angle"]))
    if a < 1e-3 or not math.isfinite(k_reach) or k_reach <= 0.0:
        return 0.0
    R = 1.0 / k_reach
    r = min(1.0 / max(float(c.get("k_peak", 0.0)), 1e-3), R)
    return (R - r) * (1.0 / max(math.cos(min(a, math.radians(170.0)) / 2.0), 0.05) - 1.0)


def fit_entry(c, L, k_turn, max_wait=0.40, converge=0.15):
    """Arc fitting on the map (the curvature-limited plan of a corner). The car's front axle follows the line to an
    entry point, then the car turns at its tightest (`k_turn`, rear wheels) until it points along the exit. For each
    entry point (every 2 cm) the front axle's arc is compared with the line: the entry that keeps the largest
    distance smallest is the plan. Too early cuts the corner on the inside, too late runs wide on the outside.

    The car is rarely exactly on the first leg (it may still be settling after the previous corner): an entry close
    ahead starts from the car's REAL pose (front axle straight ahead, heading as now), a farther one from the line
    (the model has `converge` m to settle on it), in between a blend. A car already pointing into the turn needs
    less of it and must start later.
    Returns (distance still to drive before turning (m, <= 0: turn now), expected largest error (m), turn (rad))."""
    P, s = c["P"], c["s"]
    side = c["side"]
    R = 1.0 / k_turn
    T = tangents(P)
    # where the front axle is on the line now
    front = np.array([0.0, L])
    i_f = int(np.argmin(((P - front) ** 2).sum(1)))
    s_f = float(s[i_f])
    phis = np.linspace(0.0, abs(c["angle"]) + math.radians(35.0), 28)
    # the heading of the first leg (before the corner rounds it) and the heading of the exit (pilot frame: the car
    # points along +Z, heading 0)
    a = max(c["i0"] - 3, 0)
    b = min(c["i1"] + 3, len(P) - 1)
    h_in, h_exit = math.atan2(T[a, 0], T[a, 1]), math.atan2(T[b, 0], T[b, 1])
    u_in = np.array([math.sin(h_in), math.cos(h_in)])
    idx = np.arange(i_f, c["i1"] + 1)
    idx = idx[s[idx] - s_f <= max_wait]
    if idx.size == 0:
        return None
    w = s[idx] - s_f
    # the front axle and the heading at each entry: on the first leg (continued straight through the corner: not
    # turned yet), or as the car is now, driven straight on
    on_leg = np.where((idx <= a)[:, None], P[idx], P[a][None] + (s[idx] - s[a])[:, None] * u_in[None])
    as_now = front[None] + np.maximum(w, 0.0)[:, None] * np.array([0.0, 1.0])[None]
    f = np.clip(w / max(converge, 1e-3), 0.0, 1.0)
    fronts = (1.0 - f)[:, None] * as_now + f[:, None] * on_leg
    h0 = f * h_in
    centres = fronts - L * np.stack([np.sin(h0), np.cos(h0)], 1) + side * R * np.stack([np.cos(h0), -np.sin(h0)], 1)
    hh = h0[:, None] + side * phis[None, :]                                 # (entries, arc points)
    rem = side * ((h_exit - hh + math.pi) % (2 * math.pi) - math.pi)       # turn still needed (> 0), per arc point
    done = rem <= 0.0
    k_end = np.where(done.any(1), done.argmax(1), len(phis) - 1)
    arc_pts = -side * R * np.stack([np.cos(hh), -np.sin(hh)], -1) + L * np.stack([np.sin(hh), np.cos(hh)], -1)
    ff = centres[:, None, :] + arc_pts                                      # (entries, arc points, 2)
    d, _ = poly_dist(ff.reshape(-1, 2), P)
    d = d.reshape(len(idx), -1)
    d[np.arange(len(phis))[None, :] > k_end[:, None]] = 0.0                 # (beyond the end of each turn)
    cost = d.max(1)
    k = int(np.argmin(np.round(cost, 4)))                                  # (the earliest of equally good entries)
    return float(w[k]), float(cost[k]), float(phis[k_end[k]])


class Corner:
    """Sharp-corner manoeuvre (see the module docstring, point 3). Phases: None -> approach (creep, look into the
    exit) -> turn (full lock + torque vectoring, started where `fit_entry` says) -> None.

    [T2] (round 5b, end-to-end simulator) The plan is kept in the odometry frame: the corner point, the heading of
    the first leg and of the exit. The camera sees little during a sharp turn (the head turned, the car rotating,
    pieces of tape crossing the picture), so the turn is driven on that plan: it ends when the car points along the
    exit (odometry), and while turning the front axle's distance to the planned corner is watched. A corner sharper
    than the car can turn (120 deg: an arc of the tightest radius swings 15-25 cm off the line) is finished with a
    small reverse instead of a big swing: when the front axle gets `REV_ERR_M` away from the corner with more than
    `REV_MIN_DEG` still to turn, the car stops, beeps, backs up at most `recover_reverse_cm` (10 cm at most) with
    the steering the other way - which turns its nose further into the exit - then turns forward again. Sub-phases
    of "turn": fwd, stop, beep, back."""
    NEAR_M = 0.45            # the corner is handled when it starts within this distance of the front axle
    LOOK_M = 0.30            # ... and the head looks into the exit from here
    RELEASE_DEG = 10.0       # the model takes the steering back when this little turn is left
    MIN_EXIT_M = 0.08        # m of line that must be known beyond the corner to plan the turn
    AGAIN_M = 0.20           # m to drive after a turn before another one may start
    HOLD_M = 0.22            # from this distance the car is held on the first leg until the entry point
    MAX_TURN_S = 6.0         # a turn never lasts longer than this
    INSIDE_M = 0.025         # the turn ends early when the front axle gets this far inside the line
    CUT_TOL_M = 0.03         # [T2] a corner driven smoothly at full lock would leave the line by more than this
    REV_ERR_M = 0.05         # [T2] front axle this far from the planned corner while turning ...
    REV_MIN_DEG = 25.0       # ... with more than this still to turn: back up a little
    REV_MAX_M = 0.10         # [T2] never more than this per corner (and never more than recover_reverse_cm)
    BEEP_S = 0.6             # [T2] between the warning beep and the first movement backwards
    REV_FIT_M = 0.08         # [T2] ... only for a corner whose best forward-only arc swings further than this
    REV_ANGLE_DEG = 100.0    # [T2] ... and that turns at least this much (a distorted map never backs the car up)
    #                          ([T3] not at 90 deg: backing up with the wheels the other way took the front axle
    #                          5 -> 13 cm off the exit there)
    CONFIRM_N = 3            # [T2] a corner must be seen in this many frames in a row before a turn is planned
    EXIT_FRAMES = 2          # [T2] after the rotation: along the planned exit until this many frames are accepted
    EXIT_MAX_M = 0.25        # ... or for at most this distance
    ON_LEG_M = 0.06          # [T2] ... with the front axle this close to its first leg

    def __init__(self, linemap):
        self.map = linemap
        self.done_at = None
        self.count = 0               # turns started since the autopilot was engaged (Tracking.reset)
        self.reset()

    def reset(self):
        self.phase = None
        self.side = 0
        self.cap = None
        self.head = None
        self.plan = None
        self.turn_from = None        # odometry heading when the turn started
        self.turn_angle = 0.0
        self.turn_t0 = 0.0
        self.vector = 0.0
        self.steer_cmd = None
        self.speed_cmd = None        # [T2] % of power (negative: backwards) imposed by the manoeuvre, or None
        self.fit = None              # [T2] dict: the last entry fit of the approach, in the odometry frame
        self.geo = None              # [T2] (corner point, first-leg heading, exit heading) odometry frame, turning
        self.sub = None              # [T2] fwd / stop / beep / back
        self.seen_n, self._seen_fid, self._seen_angle = 0, None, None
        self.exit_from, self.exit_acc = 0.0, 0
        self.sub_t0 = 0.0
        self.rev_from = None
        self.reversed_m = 0.0
        self.events = []

    def step(self, pilot, out, cfg, prof, now, dt):
        m = self.map
        self.cap = self.head = self.steer_cmd = self.speed_cmd = None
        self.vector = 0.0
        mode = cfg["corner_mode"]
        if mode == "off" or cfg["steer_mode"] != "servo" or out.stop or out.state not in ("follow", "memory"):
            self.phase = None
            return
        ref = m.ahead(now, prof)
        L = m.shift
        boost = float(cfg["corner_vector"]) if mode == "auto" else 0.0
        k_lock, k_turn = reach(cfg, boost)
        vmax = float(cfg["car_speed_mps"])
        v_creep = float(cfg["min_drive"]) / 100.0 * vmax
        # (creep: the turn is planned to the centimetre, and the camera must keep up)
        v_corner = clamp(0.35 * math.sqrt(prof.lat_accel / max(k_turn, 1e-3)), v_creep, 0.25)
        heading = m.odo.pose[2]
        if self.phase == "turn":
            self._turn(ref, cfg, now, dt, L, boost, v_corner, heading)
            return
        if ref is None:
            self.phase = None
            return
        # [T2] only the line really seen (a predicted continuation bends with the last curvature measured: it is
        # no evidence of a corner), and only a corner the car cannot simply drive at full lock within CUT_TOL_M
        seen = ref["P"][~ref["pred"]] if (~ref["pred"]).sum() >= 6 else ref["P"]
        c = find_corner(seen, k_lock)
        if c is not None:
            cut = smooth_cut_m(c, k_lock)
            if cut < self.CUT_TOL_M * (0.7 if self.phase == "approach" else 1.0):
                c = None
            else:
                c["cut_m"] = cut
        if c is not None and not self._witnessed(c, cfg, k_lock):
            c = None
        if c is not None and self.fit is not None and c["side"] != self.fit["side"]:
            c = None        # [T2] a corner planned to one side does not flip to the other (a misread map, mid-turn)
        again =self.done_at is not None and m.odo.distance - self.done_at < self.AGAIN_M
        v = max(m.odo.v_now, 0.0)
        # how far the car rolls while the steering slews to full lock (+ half the 2 cm grid of the entry fit)
        lead = v * ((1.0 - abs(float(getattr(pilot, "steer", 0.0)))) / max(float(cfg["steer_slew"]), 1.0) * 0.5
                    + dt) + 0.01
        if (c is None or again) and self.phase == "approach" and self.fit is not None and not again:
            # [T2] the corner was being approached with a fitted entry and it left the planner's view (the exit
            # leaves the picture by its side, the head looks elsewhere, the first leg slips under the camera's near
            # edge): the plan is kept in the odometry frame and driven to by odometry, on the first leg as
            # remembered, up to the entry (end-to-end simulator: the approach used to be dropped 20 cm before a
            # 90 deg corner and the car drove into it at cruise speed)
            if self._by_odometry(m, cfg, now, lead, boost, v_corner, heading):
                return
        if m.last_id != self._seen_fid:
            # (counted once per camera frame: the same corner, same side, about the same angle)
            self._seen_fid = m.last_id
            same = c is not None and self._seen_angle is not None and c["side"] * self._seen_angle > 0 \
                and abs(c["angle"] - self._seen_angle) < math.radians(30.0)
            self.seen_n = (self.seen_n + 1 if same else 1) if c is not None else 0
            self._seen_angle = None if c is None else c["angle"]
        if c is None or again:
            self.phase, self.fit = None, None
            return
        d = c["s0"] - L                                 # from the front axle to the start of the corner
        if d > self.NEAR_M + 0.5:
            self.phase = None
            return
        self.side = c["side"]
        # brake in time, then creep through
        self.cap = math.sqrt(v_corner ** 2 + 2.0 * prof.decel * max(d - 0.05, 0.0))
        if d > self.NEAR_M:
            self.phase = None
            return
        self.phase = "approach"
        self.plan = {"d_cm": round(d * 100), "angle": round(math.degrees(c["angle"])),
                     "exit_cm": round(c["exit_m"] * 100), "cut_cm": round(c.get("cut_m", 0.0) * 100, 1)}
        look_pt = c["P"][min(c["i1"] + 10, len(c["P"]) - 1)]
        if d <= self.LOOK_M:
            self._look(ref, L, now, look_pt, c)
        seen_exit = c["exit_m"] >= self.MIN_EXIT_M and self._seen_beyond(ref, c)
        if mode != "auto":
            return
        fit = fit_entry(c, L, k_turn) if seen_exit else None
        leg = self._leg(c)
        # [T2] a plan is made (and a turn started) only on a corner seen in SEVERAL frames, alike, with the car on
        # its first leg: at race speed a map bent by a missed frame showed a "131 deg corner" for one frame and the
        # car stopped and backed up in the middle of an S-bend
        off_leg = None if leg is None else \
            abs(math.cos(leg[1]) * (0.0 - leg[0][0]) - math.sin(leg[1]) * (L - leg[0][1]))
        self.plan.update(seen_n=self.seen_n, off_leg_cm=None if off_leg is None else round(off_leg * 100, 1))
        if fit is not None and (self.seen_n < self.CONFIRM_N or off_leg is None or off_leg > self.ON_LEG_M):
            fit = None
            if self.fit is None:
                return
        if fit is not None:
            wait, err, turn = fit
            self.plan.update(wait_cm=round(wait * 100, 1), err_cm=round(err * 100, 1))
            pose = m.odo.pose
            self.fit = {"wait": wait, "dist": m.odo.distance, "side": self.side, "turn": turn,
                        "anchor": None if leg is None else to_world(np.array([leg[0]]), pose)[0],
                        "h_leg": None if leg is None else leg[1] + pose[2],
                        "look": to_world(np.array([look_pt]), pose)[0],
                        "geo": (to_world(np.array([c["vertex"]]), pose)[0], c["h_in"] + pose[2],
                                c["h_in"] + c["angle"] + pose[2],
                                err > self.REV_FIT_M and abs(c["angle"]) >= math.radians(self.REV_ANGLE_DEG))}
        elif self.fit is not None and self.fit["side"] == self.side:
            # the exit slipped out of view (or the entry is now under the front axle): the last fit, by odometry
            if self._by_odometry(m, cfg, now, lead, boost, v_corner, heading):
                return
            self.fit = None
            return
        else:
            return
        if wait <= lead:
            self._start_turn(heading, turn, boost, v_corner, now, self.side, self.fit["geo"])
        elif d <= self.HOLD_M:
            # stay ON the first leg until the entry point: a model aiming at the line beyond the corner would start
            # to cut it now. Pure pursuit on the first leg continued straight ahead.
            self.steer_cmd = self._hold_leg(c, L, cfg)

    WITNESS_N = 2            # [T3] the corner and its exit must be in at least this many accepted detections

    def _witnessed(self, c, cfg=None, k_lock=None):
        """[T3] Was the corner seen by at least WITNESS_N detections (not only remembered from one)? The line memory
        keeps a single bad frame (a reflection beside an S-bend, a frame taken while the head moved) for seconds,
        so "seen in 3 frames in a row" (CONFIRM_N) was satisfied by one kinked frame: in race mode a full-lock
        manoeuvre then started in the middle of an S-bend and took the car 40 cm off (end-to-end simulator). The
        map's nodes along the corner and the first cm of its exit must each have been observed WITNESS_N times."""
        m = self.map
        if m.empty():
            return False
        P = c["P"]
        i0, i1 = c["i0"], min(c["i1"] + 4, len(P) - 1)
        Q = to_world(P[i0:i1 + 1], m.odo.pose)
        d2 = ((Q[:, None, :] - m.P[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        near = np.sqrt(d2[np.arange(len(Q)), j]) < 0.03
        ok = near & (m.N[j] >= self.WITNESS_N)
        if not len(ok) or ok.mean() < 0.6:
            return False
        if cfg is not None and self.phase is None and not geometry_known(cfg):
            # a guessed camera geometry fuses successive frames at slightly wrong places: the memory bends (an
            # S-bend or a 30 cm bend got "corners" and full-lock manoeuvres in the fresh set-up). A new corner
            # must then be in the current detection itself, same side.
            last = m.last
            if last is None or m.now_seen is None or m.now - m.now_seen > 0.3:
                return False
            d = find_corner(np.asarray(last["pts"], np.float64) + np.array([0.0, m.shift]), k_lock)
            return d is not None and d["side"] == c["side"]
        return True

    PLAN_KEEP_M = 0.60       # [T2] a fitted plan is driven to by odometry for at most this distance ...
    PLAN_LATE_M = 0.08       # ... and at most this far past its entry point

    def _by_odometry(self, m, cfg, now, lead, boost, v_corner, heading):
        """[T2] Drive to the last fitted entry by odometry: hold the first leg as remembered, look into the exit,
        start the turn at the entry. False when there is no usable plan any more."""
        f = self.fit
        wait0, dist0, side, turn, anchor, h_leg, look_w = (f["wait"], f["dist"], f["side"], f["turn"], f["anchor"],
                                                           f["h_leg"], f["look"])
        rolled = m.odo.distance - dist0
        left = wait0 - rolled
        if rolled > self.PLAN_KEEP_M or left < -self.PLAN_LATE_M:
            return False
        self.phase, self.side = "approach", side
        self.plan = dict(self.plan or {}, wait_cm=round(left * 100, 1), by="odometry")
        if left <= lead:
            self._start_turn(heading, turn, boost, v_corner, now, side, f["geo"])
            return True
        self.cap = v_corner
        L = m.shift
        if look_w is not None:
            self._look(None, L, now, to_frame(np.array([look_w]), m.odo.pose)[0], {"side": side})
        if anchor is not None:
            a = to_frame(np.array([anchor]), m.odo.pose)[0]
            h = h_leg - m.odo.pose[2]
            self.steer_cmd = self._pursue_line(a, np.array([math.sin(h), math.cos(h)]), L, cfg)
        return True

    @staticmethod
    def _leg(c):
        """The first leg of a corner (pilot frame): (a point on it, its heading), or None."""
        P = c["P"]
        i0 = max(c["i0"] - 2, 1)
        a = P[max(i0 - 6, 0)]
        u = P[i0] - a
        if math.hypot(*u) < 0.02:
            return None
        return P[i0].copy(), math.atan2(u[0], u[1])

    def _start_turn(self, heading, turn, boost, v_corner, now, side, geo=None):
        self.phase, self.turn_from, self.turn_angle, self.turn_t0 = "turn", heading, turn, now
        self.side, self.fit, self.geo = side, None, geo
        if geo is not None:                     # (the plan's own angle: the corner, not the fitted arc)
            self.turn_angle = max(self.turn_angle, side * _wrap(geo[2] - geo[1]))
        self.sub, self.sub_t0, self.rev_from, self.reversed_m = "fwd", now, None, 0.0
        self.count += 1
        self.steer_cmd, self.vector, self.cap = float(side), boost, v_corner

    def _turn(self, ref, cfg, now, dt, L, boost, v_corner, heading):
        """The turn (see the class docstring): full lock forwards, a small reverse if the corner is too sharp,
        until the car points along the exit."""
        m = self.map
        side = self.side
        turned = side * (heading - self.turn_from)
        release = math.radians(self.RELEASE_DEG)
        rem, aim, err = None, None, None
        if self.geo is not None:
            self._refine_exit(now)
            V, h_in, h_out, may_reverse = self.geo
            rem = side * _wrap(h_out - heading)
            u_in, u_out = np.array([math.sin(h_in), math.cos(h_in)]), np.array([math.sin(h_out), math.cos(h_out)])
            F = to_world(np.array([[0.0, L]]), m.odo.pose)
            err = float(poly_dist(F, np.array([V - 0.8 * u_in, V, V + 0.8 * u_out]))[0][0])
            # [T3] 30 cm along the exit beyond where the front axle is on it (from the corner point the aim fell
            # behind the camera once the car had rolled onto the exit, and the head swung 50 deg the wrong way)
            t_on = max(float((F[0] - V) @ u_out), 0.0)
            aim = to_frame(np.array([V + (t_on + 0.30) * u_out]), m.odo.pose)[0]
        elif ref is not None and len(ref["P"]) >= 6:
            # (no plan geometry: the line seen beyond the front axle, as before)
            P = ref["P"][~ref["pred"]] if (~ref["pred"]).sum() >= 6 else ref["P"]
            front = np.array([0.0, L])
            ahead = np.nonzero(np.hypot(*(P - front).T) < 0.25)[0]
            j = int(ahead[-1]) if ahead.size else len(P) - 1
            t = P[j] - P[max(j - 4, 0)]
            rem, aim = side * math.atan2(t[0], t[1]), P[j]
            if turned < 0.5 * self.turn_angle:
                rem = max(rem, self.turn_angle - turned)
        if rem is None:
            rem = self.turn_angle - turned
        self.plan = dict(self.plan or {}, turned=round(math.degrees(turned)), left=round(math.degrees(rem)),
                         sub=self.sub, err_now_cm=None if err is None else round(err * 100, 1),
                         reversed_cm=round(self.reversed_m * 100, 1))
        if aim is not None:
            self._look(ref, L, now, aim, {"side": side}, turning=True)
        budget = min(float(cfg["recover_reverse_cm"]) / 100.0, self.REV_MAX_M) - self.reversed_m
        t_sub = now - self.sub_t0
        min_drive = float(cfg["min_drive"])
        if self.sub == "exit":
            # [T2] the rotation is done: on along the planned exit leg until the camera has the line again (the
            # map ahead was laid while the car pivoted, on dead reckoning, and may still curve)
            fresh = m.stats["accepted"] + m.stats["relocks"] - self.exit_acc
            if fresh >= self.EXIT_FRAMES or m.odo.distance - self.exit_from >= self.EXIT_MAX_M or self.geo is None:
                self.phase, self.sub = None, None
                self.done_at = m.odo.distance
                return
            V, h_in, h_out = self.geo[:3]
            a = to_frame(np.array([V]), m.odo.pose)[0]
            h = h_out - m.odo.pose[2]
            self.steer_cmd, self.cap = self._pursue_line(a, np.array([math.sin(h), math.cos(h)]), L, cfg), v_corner
            return
        if self.sub == "fwd":
            if rem <= release or turned >= self.turn_angle + math.radians(35.0) or now - self.turn_t0 > self.MAX_TURN_S:
                m.relax()
                self.sub, self.exit_from = "exit", m.odo.distance
                self.exit_acc = m.stats["accepted"] + m.stats["relocks"]
                self.steer_cmd, self.cap = float(side) * 0.5, v_corner
                return
            if err is not None and may_reverse and err > self.REV_ERR_M and rem > math.radians(self.REV_MIN_DEG) \
                    and budget > 0.03:
                self.sub, self.sub_t0 = "stop", now
            else:
                self.steer_cmd, self.vector, self.cap = float(side), boost, v_corner
                return
        if self.sub == "stop":
            # stand still, steering the other way already
            self.steer_cmd, self.speed_cmd, self.cap = -float(side), 0.0, 0.0
            if abs(m.odo.v_now) < 0.02 and now - self.sub_t0 >= 0.3:
                self.sub, self.sub_t0 = "beep", now
                self.events.append(("reverse", f"Sharp corner: backing up a little (at most {budget * 100:.0f} cm) "
                                               f"to turn.", "warn", "reverse_beep"))
            return
        if self.sub == "beep":
            self.steer_cmd, self.speed_cmd, self.cap = -float(side), 0.0, 0.0
            if t_sub >= self.BEEP_S:
                self.sub, self.sub_t0, self.rev_from = "back", now, m.odo.distance
            return
        if self.sub == "back":
            done = m.odo.distance - self.rev_from
            v_min = max(min_drive / 100.0 * float(cfg["car_speed_mps"]), 0.02)
            # (the time limit holds the distance even when the odometry does not see the car move backwards)
            if done >= budget - 0.01 or rem <= math.radians(15.0) or t_sub > 0.9 * budget / v_min + 0.3:
                self.reversed_m += done
                self.sub, self.sub_t0 = "fwd", now
                self.steer_cmd, self.speed_cmd, self.cap = float(side), 0.0, 0.0
                return
            self.steer_cmd, self.vector, self.speed_cmd, self.cap = -float(side), boost, -min_drive, 0.0

    EXIT_FROM_M, EXIT_TO_M = 0.06, 0.40   # [T3] the exit leg measured on the map this far beyond the corner point

    def _refine_exit(self, now):
        """[T3] The exit's heading measured on the route memory while turning. The plan's exit heading comes from
        the approach, when the exit was a short piece at the side of the picture (or seen with the head turning):
        on the 90 deg zigzag it read 68 deg, the turn stopped at 57 deg and the car drove the planned exit 30 deg off
        the tape, the head looking along that wrong exit (end-to-end simulator). During the turn the head looks into
        the exit and the camera sees it well: nodes seen in 2+ frames 6-40 cm beyond the corner point give its
        direction (a line fit), which replaces the plan's when it agrees with the corner's side."""
        m = self.map
        if m.empty() or self.geo is None:
            return
        V, h_in, h_out, may_reverse = self.geo
        d = m.P - V
        r = np.hypot(d[:, 0], d[:, 1])
        sel = (r > self.EXIT_FROM_M) & (r < self.EXIT_TO_M) & (m.N >= 2)
        # (on the exit's side of the corner point: within 50 deg of the planned exit direction - not the first leg,
        # which lies behind the corner point, nor the next leg of a zigzag)
        u_out = np.array([math.sin(h_out), math.cos(h_out)])
        sel &= (d @ u_out) > np.cos(math.radians(50.0)) * np.maximum(r, 1e-6)
        if int(sel.sum()) < 4:
            return
        Q = m.P[sel]
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        u = vt[0]
        if float(u @ (c - V)) < 0:
            u = -u
        if float(np.ptp((Q - c) @ u)) < 0.08:
            return
        h = math.atan2(u[0], u[1])
        # the exit as the camera sees it NOW (the far half of the last accepted detection, its direction relative
        # to the car at that moment): independent of the heading the dead reckoning accumulated while pivoting
        # (4 deg off after 50 deg of torque-vectored turn; the memory laid meanwhile is rotated by as much, and the
        # turn ended at 101 deg on a 90 deg corner)
        last = m.last
        if last is not None and m.now_seen is not None and now - m.now_seen < 0.3 and len(last["pts"]) >= 4:
            D = np.asarray(last["pts"], np.float64)
            s_d = arc(D)
            far = D[s_d >= 0.5 * s_d[-1]]
            if s_d[-1] >= 0.08 and len(far) >= 3:
                cf = far.mean(0)
                _, _, vd = np.linalg.svd(far - cf, full_matrices=False)
                ud = vd[0] if float(vd[0] @ (far[-1] - far[0])) >= 0 else -vd[0]
                h_det = math.atan2(ud[0], ud[1]) + float(m.odo.pose_at(last["ts"])[2])
                if abs(_wrap(h_det - h)) < math.radians(30.0):
                    h = h_det
        turn = _wrap(h - h_in)
        if turn * self.side < math.radians(35.0) or abs(turn) > math.radians(170.0):
            return
        if abs(_wrap(h - h_out)) > math.radians(3.0):
            self.geo = (V, h_in, h, may_reverse)
            self.turn_angle = max(self.turn_angle, abs(turn))
            if self.plan is not None:
                self.plan["exit_deg"] = round(math.degrees(turn))

    @classmethod
    def _hold_leg(cls, c, L, cfg):
        leg = cls._leg(c)
        if leg is None:
            return 0.0
        return cls._pursue_line(leg[0], np.array([math.sin(leg[1]), math.cos(leg[1])]), L, cfg)

    @staticmethod
    def _pursue_line(a, u, L, cfg):
        """Pure pursuit (from the rear wheels, the frame's origin) on the straight line a + t u (pilot frame)."""
        look = L + 0.10
        # the point of the straight line (a + t u) at distance `look` from the rear wheels (the frame's origin)
        b = float(a @ u)
        disc = b * b - (float(a @ a) - look * look)
        if disc < 0.0:
            return 0.0
        tgt = a + (-b + math.sqrt(disc)) * u
        kappa = 2.0 * float(tgt[0]) / (look * look)
        return clamp(math.atan(kappa * L) / math.radians(float(cfg["steer_max_deg"])), -1.0, 1.0)

    @staticmethod
    def _seen_beyond(ref, c):
        """Is the line beyond the corner really seen (not only predicted)?"""
        P, pred = ref["P"], ref["pred"]
        seen = P[~pred]
        if len(seen) < 2:
            return False
        end = c["P"][min(c["i1"] + 4, len(c["P"]) - 1)]
        return bool(np.hypot(*(seen - end).T).min() < 0.03)

    def _look(self, ref, L, now, point, c=None, turning=False):
        x, z = float(point[0]), float(point[1]) - L
        yaw = math.degrees(math.atan2(x, max(z, 0.05)))
        if turning:
            # [T3] while the car turns, its own rotation sweeps the camera into the exit: the head never looks to
            # the other side, and comes back to the front as the exit comes ahead
            yaw = c["side"] * clamp(c["side"] * yaw, 0.0, 45.0)
        elif c is not None and abs(yaw) < 15.0:
            yaw = math.copysign(15.0, c["side"])
        self.head = {"yaw_deg": clamp(yaw, -45.0, 45.0), "pitch_add": 6.0, "reason": "sharp corner: looking into the exit",
                     "until": now + 0.3, "priority": PRIO_CORNER}

    def apply(self, pilot, out, cfg, dt):
        """Full lock during the turn (slew-limited like every steering command); the model's state follows."""
        if self.steer_cmd is None:
            return out
        cur = float(getattr(pilot, "_applied_steer", out.steer))
        step = float(cfg["steer_slew"]) * dt
        steer = cur + clamp(self.steer_cmd - cur, -step, step)
        for name in ("steer", "target_steer"):
            if hasattr(pilot, name):
                try:
                    setattr(pilot, name, steer)
                except AttributeError:
                    pass
        out.steer = steer
        out.vector = self.vector
        if self.speed_cmd is not None:
            out.speed = self.speed_cmd          # [T2] stopped / backing up in the manoeuvre
        if out.plan is not None and self.phase == "turn":
            out.plan["limit"] = "sharp corner: " + {"back": "backing up", "stop": "stopping",
                                                    "beep": "about to back up"}.get(self.sub, "full lock")
        return out

    def snapshot(self):
        if self.phase is None:
            return None
        return dict(self.plan or {}, phase=self.phase, side=self.side)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# =====================================================================================================================
class Tracking:
    """The shared layer: every following model calls pre() and post() (see the module docstring)."""

    def __init__(self, linemap):
        self.map = linemap
        self.hyp = Hypotheses(linemap)
        self.recovery = Recovery(linemap)
        self.corner = Corner(linemap)
        self.head = HeadPlanner()
        self.reset()

    def reset(self):
        self.hyp.reset()
        self.recovery.reset()
        self.corner.reset()
        self.head.reset()
        self.corner.done_at, self.corner.count = None, 0
        self.head_request = None
        self.mem_t, self.look_on, self.look_yaw, self.look = 0.0, False, 0.0, None
        self.look_t = -1e9
        self.sat = 0.0                  # 0..1: the model has been holding full steering lock
        self.cap = None                 # (m/s, reason): this layer's speed limit for the next plan
        self.blur_f = 0.0
        self.v_cmd = None               # m/s, jerk-limited speed command (guide mode)
        self.a_cmd = 0.0
        self.last_pct = 0.0
        self.applied_steer = 0.0
        self.cpu_ms = 0.0
        self._events = []
        self._blur_id = None
        self.mode = "normal"
        self.v_top = 0.0
        self.line_pitch = None
        self.endcheck = self.end_at = self.end_head = None
        # [T3] measured perception rate / delay, and the confirmed line seen ahead
        self.frame_dt, self.res_age = 0.10, 0.08
        self._clk_fid = self._clk_ts = None
        self._vis_mark, self._vis_at, self.vis_m = None, (0.0, 0.0), None

    # -- events ---------------------------------------------------------------------------------------------------
    def pop_events(self):
        """[(kind, text, level, sound or None)] since the last call (core turns them into console events + sounds)."""
        ev = self._events + self.hyp.events + self.recovery.events + self.corner.events
        self._events, self.hyp.events, self.recovery.events, self.corner.events = [], [], [], []
        return ev

    # -- before the model ---------------------------------------------------------------------------------------
    def pre(self, pilot, res, cfg, prof, now, dt):
        """Called by the model before the map ingests `res`: picks the candidate that goes to the map (hypotheses)
        and prepares this layer's speed limit. Returns the TrackResult to use."""
        t0 = time.perf_counter()
        self.mode = prof.mode
        smart = bool(cfg["track_smart"])
        self.map.strict = smart
        if smart:
            try:
                res = self.hyp.pre(res, cfg, prof, now)
            except Exception as e:               # the hypotheses must never stop the autopilot
                print("tracking (hypotheses) error:", repr(e))
        elif self.hyp.hyps:
            self.hyp.reset()
        self._t_pre = time.perf_counter() - t0
        return res

    def after_ingest(self, pilot, status, cfg, prof, now):
        """Called right after the map's verdict on the frame."""
        if not cfg["track_smart"]:
            return status
        t0 = time.perf_counter()
        try:
            if self.hyp.after(status, cfg, prof, now):
                status = "relock"
        except Exception as e:
            print("tracking (hypotheses) error:", repr(e))
        self._t_pre += time.perf_counter() - t0
        return status

    def speed_cap(self, res, cfg, prof):
        """(m/s, reason) or None: what this layer adds to the model's speed plan this tick."""
        caps = []
        cruise = prof.cruise_mps
        v_creep = float(cfg["min_drive"]) / 100.0 * float(cfg["car_speed_mps"])
        if res is not None and res.frame_id != self._blur_id:
            self._blur_id = res.frame_id
            b = getattr(res, "blur", None)
            b = 0.0 if b is None or not math.isfinite(float(b)) else clamp(float(b), 0.0, 1.0)
            self.blur_f += 0.4 * (b - self.blur_f)
        if self.blur_f > 0.3:
            # a blurred picture = the car is too fast for the camera's exposure: slow down until it is sharp again
            caps.append((max(cruise * (1.0 - 0.6 * clamp((self.blur_f - 0.3) / 0.5, 0.0, 1.0)), v_creep), "blurred picture"))
        if self.hyp.ambiguity > 0.05:
            caps.append((max(cruise * (1.0 - 0.6 * self.hyp.ambiguity), v_creep), "two possible lines"))
        if self.corner.cap is not None:
            caps.append((self.corner.cap, "sharp corner"))
        if self.recovery.cap is not None:
            caps.append((self.recovery.cap, "rejoining the line"))
        vis = self._visibility_cap(res, cfg, prof)
        if vis is not None:
            caps.append(vis)
        self.cap = min(caps) if caps else None
        return self.cap

    # -- [T3] speed from what the camera actually sees ------------------------------------------------------------
    CAM_DELAY_S = 0.05       # exposure + transfer before a frame is stamped (it is stamped on arrival)
    VIS_MARGIN_M = 0.04      # stop this far before the end of the confirmed line
    VIS_GAP_M = 0.20         # a gap of the confirmed line (a hole, a crease the detector missed) up to this is bridged

    def _frame_clock(self, res, now):
        """Measured perception rate and age of the results (the frames themselves, not a constant): the Pi may run
        at 6-15 frames per second depending on the load. Returns (frame period s, age of a result s)."""
        if res is not None and res.frame_id != self._clk_fid and res.ts is not None:
            if self._clk_ts is not None and 0.0 < res.ts - self._clk_ts < 1.0:
                self.frame_dt += 0.2 * (res.ts - self._clk_ts - self.frame_dt)
            age = now - float(res.ts)
            if 0.0 <= age < 1.0:
                self.res_age += 0.2 * (age - self.res_age)
            self._clk_fid, self._clk_ts = res.frame_id, float(res.ts)
        return self.frame_dt, self.res_age

    def seen_ahead_m(self, cfg):
        """[T3] Length (m) of CONFIRMED line ahead of the front axle that the camera sees: the last accepted
        detection (where the line is now, by odometry), from the front axle along it to its last point that the
        route memory has seen in at least two frames (a single frame may be a reflection; gaps up to VIS_GAP_M
        bridged). The memory beyond the picture does not count: the car must still be able to stop if it is wrong.
        It shrinks with the distance driven since that detection."""
        m = self.map
        last = m.last
        if m.empty() or last is None or last.get("pts") is None or len(last["pts"]) < 2:
            return 0.0
        key = (last.get("frame_id"), m.stats["accepted"] + m.stats["relocks"] + m.stats["stubs"])
        if key != self._vis_mark:
            pose_then = m.odo.pose_at(last["ts"])
            D = np.asarray(last["pts"], np.float64) + np.array([0.0, m.shift])
            Dw = to_world(D, pose_then)
            d2 = ((Dw[:, None, :] - m.P[None, :, :]) ** 2).sum(-1)
            j = d2.argmin(1)
            conf = (np.sqrt(d2[np.arange(len(Dw)), j]) < 0.03) & (m.N[j] >= 2)
            Dc = to_frame(Dw, m.odo.pose)
            seg = np.r_[0.0, np.hypot(*np.diff(Dc, axis=0).T)]
            reach, length, gap = 0.0, 0.0, 0.0
            for k in range(len(Dc)):
                if k:
                    if conf[k]:
                        length += seg[k] + gap
                        gap = 0.0
                    else:
                        gap += seg[k]
                        if gap > self.VIS_GAP_M:
                            break
                if conf[k]:
                    reach = length
            # (from the front axle to where the detection starts: the blind zone, seen on the way there)
            start = max(float(Dc[0, 1]) - m.shift, 0.0) if conf[:3].any() else 0.0
            self._vis_mark, self._vis_at = key, (start + reach, m.odo.distance)
        best, d0 = self._vis_at
        return max(best - (m.odo.distance - d0), 0.0)

    def _visibility_cap(self, res, cfg, prof):
        """[T3] (round 5b) The speed at which the car can still stop within the confirmed line it sees, given the
        measured perception rate and delay: v t_react + v^2 / (2 brake) <= seen - margin, t_react = result age +
        one frame period (the next look) + the camera's own delay + a control tick. Every mode, race included.
        Race S-bends at 0.38 m/s, 10 fps: the second bend left the picture by its side (3-10 cm of tape seen) and the
        car drove on at full speed, 82 cm off; at 6 fps the same view allows less. Not during the corner manoeuvre,
        the lost-line recovery or the end check (they creep at their own speed)."""
        now = self.map.now
        T, age = self._frame_clock(res, now)
        self.vis_m = None
        if not cfg["vis_speed"] or self.recovery.active or self.endcheck is not None or self.corner.phase == "turn" \
                or self.map.empty() or self.map.now_seen is None:
            return None
        seen = self.seen_ahead_m(cfg)
        self.vis_m = seen
        t_r = age + T + self.CAM_DELAY_S + 0.02
        a = max(prof.brake, 0.1)
        room = max(seen - self.VIS_MARGIN_M, 0.0)
        v = -a * t_r + math.sqrt((a * t_r) ** 2 + 2.0 * a * room)
        v_creep = float(cfg["min_drive"]) / 100.0 * float(cfg["car_speed_mps"])
        if self.corner.phase == "approach":
            v = max(v, v_creep)       # (the approach brakes and creeps by its own plan)
        return v, "line seen ahead"

    # -- after the model ----------------------------------------------------------------------------------------
    def post(self, pilot, out, res, cfg, prof, now, dt):
        """Called by the model on its output: lost-line recovery, sharp corners, the guide mode's smoothness, the
        head request and the state for the UI / logs."""
        t0 = time.perf_counter()
        try:
            out = self._post(pilot, out, res, cfg, prof, now, dt)
        except Exception as e:                   # a bug here must never leave the car driving blind
            print("tracking error:", repr(e))
            out = AutoOutput(0.0, 0.0, "lost", stop=True)
        self.cpu_ms = 0.9 * self.cpu_ms + 0.1 * (time.perf_counter() - t0 + getattr(self, "_t_pre", 0.0)) * 1000.0
        self._t_pre = 0.0
        return out

    END_LOOK = ((-35.0, 8.0), (35.0, 8.0), (-55.0, 4.0), (55.0, 4.0))   # [T2] (yaw, pitch_add) before an end
    END_LOOK_S = 0.6         # [T2] per head position
    END_AGAIN_M = 0.15       # [T2] the end is checked once per place

    def _end_check(self, pilot, out, cfg, prof, now, dt):
        """[T2] (round 5b, end-to-end simulator) "The line ends here" is checked before the car stops for good:
        standing still, the head looks left and right of the end. The tracer reads the vertex of a 120 deg corner
        as the end of the tape when the exit leg leaves the picture (false "end of the line" on the zigzags). If
        the route memory then grows beyond the end (the exit leg seen and accepted, hypotheses), the car drives on;
        otherwise the end is confirmed. Returns the output to use, or None when the end is confirmed."""
        m = self.map
        if not cfg["recover_head"] or cfg["vision_mode"] == "simple" or m.empty() \
                or getattr(pilot, "v_limit", None) is not None:
            return None             # (an obstacle ahead: core decides whether it hides the line)
        ec = self.endcheck
        if ec is None:
            if self.end_at is not None and abs(m.odo.distance - self.end_at) < self.END_AGAIN_M:
                return None
            P = to_frame(m.P, m.odo.pose)
            ec = self.endcheck = {"t0": now, "z_end": float(P[:, 1].max()), "n": len(m.P)}
            self.end_at = m.odo.distance
            self._events.append(("end_check", "The line seems to end: looking around before stopping.", "info", None))
        k = int((now - ec["t0"]) / self.END_LOOK_S)
        # (a smooth stop meanwhile: jerk-limited in guide mode, else at twice the planned braking)
        if prof.jerk > 0.0:
            v_pct = self._smooth(0.0, cfg, prof, dt)
        else:
            v_pct = max(self.last_pct - 2.0 * prof.decel / float(cfg["car_speed_mps"]) * 100.0 * dt, 0.0)
            self.v_cmd, self.a_cmd = v_pct / 100.0 * float(cfg["car_speed_mps"]), 0.0
        self.last_pct = v_pct
        P = to_frame(m.P, m.odo.pose)
        beyond = (P[:, 1] > ec["z_end"] + 0.08) & (m.N >= 2) if len(P) else np.zeros(0, bool)
        if int(beyond.sum()) >= 3 and m.recent(0.5):
            self.endcheck = None
            m.end_frames = 0
            self._events.append(("route", "The line goes on (a corner, not the end): driving on.", "info", None))
            return AutoOutput(self.applied_steer, v_pct, "search", plan=dict(out.plan or {}, limit="line goes on"))
        if k >= len(self.END_LOOK):
            self.endcheck = None
            return AutoOutput(0.0, 0.0, "end", stop=True)
        yaw, pitch = self.END_LOOK[k]
        self.end_head = {"yaw_deg": yaw, "pitch_add": pitch, "reason": "end of the line? looking around",
                         "until": now + 0.3, "priority": PRIO_RECOVER}
        return AutoOutput(self.applied_steer, v_pct, "search",
                          plan=dict(out.plan or {}, limit="end of the line? looking"))

    def _post(self, pilot, out, res, cfg, prof, now, dt):
        vmax = float(cfg["car_speed_mps"])
        pilot._applied_steer = self.applied_steer
        self.end_head = None
        if (out.stop and out.state == "end") or self.endcheck is not None:
            # (once started the check holds the car until it decides: turning the head changes what the model sees)
            chk = self._end_check(pilot, out, cfg, prof, now, dt)
            if chk is not None:
                if chk.stop:
                    self.last_pct, self.v_cmd, self.a_cmd = 0.0, 0.0, 0.0
                self._head_request(cfg, now)
                return chk
        lost = out.state == "search" or (out.stop and out.state == "lost")
        turning = False
        planned = self.corner.phase == "turn" or (self.corner.phase == "approach" and self._entry_close())
        if planned and not self.recovery.active and not (out.stop and out.state == "end"):
            # a planned turn is finished even if the line leaves the picture meanwhile (a corner sharper than
            # 90 deg: the exit lies behind the front axle until the car has turned), and an entry fitted a few cm
            # ahead is still driven to when the first leg slips under the camera's near edge just before it (a
            # head that cannot look down there): the route memory knows the way
            # (the cautious model's "stop and look" there is the same blind spot: the corner plan knows better)
            real, blind = out, lost or (out.state == "look" and not out.stop)
            if blind:
                out = AutoOutput(self.applied_steer, float(cfg["min_drive"]), "memory", plan=dict(out.plan or {}))
            self.corner.step(pilot, out, cfg, prof, now, dt)
            turning = self.corner.phase == "turn" or (blind and self.corner.phase == "approach" and self._entry_close())
            out = self.corner.apply(pilot, out, cfg, dt) if turning else real
        if not turning:
            out = self.recovery.step(pilot, out, res, cfg, prof, now, dt, self.last_pct)
            if not self.recovery.active or self.recovery.phase == "rejoin":
                self.corner.step(pilot, out, cfg, prof, now, dt)
                out = self.corner.apply(pilot, out, cfg, dt)
            else:
                self.corner.reset()
        following = not out.stop and out.state in ("follow", "memory")
        # a bend at the limit of the steering lock: while the model holds full lock and still wants more, the rear
        # wheels help (the inner one slows down further), smoothly in and out
        want = 0.0
        if following and abs(out.steer) >= 0.98 and cfg["corner_mode"] == "auto" and cfg["steer_mode"] == "servo":
            want = clamp((self._outside(out.steer, now, prof) - 0.01) / 0.03, 0.0, 1.0)
        self.sat += clamp(want - self.sat, -dt / 0.3, dt / 0.4)
        if following and self.sat > 0.0 and abs(out.steer) > 0.5:
            out.vector = max(out.vector, self.sat * float(cfg["corner_vector"]))
        # guide mode: jerk-limited speed (smooth starts and stops for the person who follows)
        if self.corner.speed_cmd is not None:
            # [T2] the corner manoeuvre stands still / backs up: its own (creeping) speed, no smoothing
            self.v_cmd, self.a_cmd = 0.0, 0.0
        elif prof.jerk > 0.0 and following:
            out.speed = self._smooth(out.speed, cfg, prof, dt)
        else:
            if following and self.last_pct > 0.0 and out.speed > 0.0:
                # every mode: the speed command never jumps (the predictive model picks among a few speeds and
                # could hop between them), up at the profile's acceleration, down at three times its braking
                up, down = prof.accel / vmax * 100.0 * dt, 3.0 * prof.decel / vmax * 100.0 * dt
                out.speed = max(clamp(out.speed, self.last_pct - down, self.last_pct + up), float(cfg["min_drive"]))
            self.v_cmd, self.a_cmd = max(out.speed, 0.0) / 100.0 * vmax, 0.0
        self.last_pct = 0.0 if out.stop else float(out.speed)
        self.applied_steer = 0.0 if out.stop else float(out.steer)
        self._route_look(pilot, out, cfg, prof, now, dt)
        self._head_request(cfg, now)
        self.v_top = prof.cruise_mps
        if out.plan is not None and not out.stop:
            out.plan["track"] = self.snapshot(now)
        return out

    BLIND_ENTRY_M = 0.25     # at most this far driven on memory alone to reach a fitted corner entry ([T2]: was 0.12;
    #                          the plan is held in the odometry frame now, and with the head looking into the exit the
    #                          first leg leaves the picture ~20 cm before a 120 deg corner)

    def _entry_close(self):
        """A corner entry was fitted on the map (the exit was seen) and is at most BLIND_ENTRY_M ahead."""
        fit = self.corner.fit
        if fit is None:
            return False
        rolled = self.map.odo.distance - fit["dist"]
        return rolled < Corner.PLAN_KEEP_M and fit["wait"] - rolled <= self.BLIND_ENTRY_M

    def _outside(self, steer, now, prof):
        """How far (m) the front axle runs on the OUTSIDE of the bend it is steering into (0 when on or inside the
        line): full lock and still drifting out = the bend is tighter than the lock."""
        ref = self.map.ahead(now, prof, predict=False)
        if ref is None or len(ref["P"]) < 2:
            return 0.0
        P = ref["P"]
        front = np.array([0.0, self.map.shift])
        j = int(np.argmin(((P - front) ** 2).sum(1)))
        a, b = P[max(j - 1, 0)], P[min(j + 1, len(P) - 1)]
        t = b - a
        n = math.hypot(*t)
        if n < 1e-6:
            return 0.0
        # + = the line is to the right of the front axle
        e = float(((P[j] - front)[0] * t[1] - (P[j] - front)[1] * t[0]) / n)
        return max(e * (1.0 if steer > 0 else -1.0), 0.0)

    def _smooth(self, pct, cfg, prof, dt):
        vmax = float(cfg["car_speed_mps"])
        lo = float(cfg["min_drive"]) / 100.0 * vmax
        v_des = max(pct, 0.0) / 100.0 * vmax
        if self.v_cmd is None:
            self.v_cmd = v_des
        if self.v_cmd < lo and v_des >= lo:
            self.v_cmd = lo                      # the motors cannot turn slower than this: starting begins here
        a_des = clamp((v_des - self.v_cmd) / 0.25, -2.0 * prof.decel, prof.accel)
        self.a_cmd += clamp(a_des - self.a_cmd, -prof.jerk * dt * 2.0, prof.jerk * dt)
        self.v_cmd = clamp(self.v_cmd + self.a_cmd * dt, 0.0, max(v_des, self.v_cmd))
        if self.a_cmd > 0.0 and self.v_cmd >= v_des:
            self.v_cmd, self.a_cmd = v_des, 0.0
        return clamp(self.v_cmd / vmax * 100.0, float(cfg["min_drive"]) if v_des > 0 else 0.0, 100.0)

    def _route_look(self, pilot, out, cfg, prof, now, dt):
        """The line has left the picture in a bend and the car drives on its memory: look where the route memory
        says the line is, BEFORE it is lost, and keep looking there until the bend is over."""
        state = out.state if not out.stop else "stop"
        m = self.map
        self.look = None
        if self.recovery.found_yaw is not None and self.recovery.phase == "rejoin":
            # the recovery found the line with the head turned: keep looking there while the car rejoins
            self.look_on, self.look_yaw = True, float(self.recovery.found_yaw)
            self.recovery.found_yaw = None
        # the line is leaving the picture: no detection for a moment, or only a short piece of it is still seen
        short = m.last is not None and float(arc(m.last["pts"])[-1]) < 0.15
        leaving = m.now_seen is not None and (now - m.now_seen > 0.08 or short)
        if state not in ("follow", "memory") or not (leaving or self.look_on):
            self.look_on = False
            return
        # [T2] (round 5b, end-to-end simulator) the line SEEN or remembered, in the camera frame: after a corner the
        # map's prediction still bends on with the corner's curvature, and the head kept looking along it, sideways:
        # the real exit leg then ran out by the side of the picture ("short" pieces, so "leaving" stayed true) and
        # a window reflection or the cut-off tape was taken for the end of the line, and before the next corner of
        # a zigzag the head looked the wrong way. The head now aims at the line seen / remembered (30 cm ahead, or
        # its far end), never at the prediction, so it comes back as soon as the route seen is ahead again.
        ref = m.ahead(now, prof, predict=False)
        seen = (ref["P"] - np.array([0.0, m.shift])) if ref is not None else np.zeros((0, 2))
        seen = seen[seen[:, 1] > 0.0]
        far = [p for p in seen if math.hypot(*p) >= 0.30]
        aim = far[0] if far else (seen[-1] if len(seen) and math.hypot(*seen[-1]) >= 0.15 else None)
        if aim is None:
            self.look_on = False
            return
        bearing = math.degrees(math.atan2(aim[0], max(aim[1], 0.03)))
        started = False
        if not self.look_on:
            self.look_on = started = abs(bearing) >= 12.0
            self.look_yaw = self.look_yaw if self.look_on else 0.0
        elif abs(bearing) < 8.0 and state == "follow":
            self.look_on = False
        if self.look_on:
            # [T2] saccades, not a slow continuous turn: a frame taken while the head moves has an uncertain pose
            # (servo lag, see pose_spread_deg), so the head jumps to a new direction only when it is SACCADE_DEG
            # off, and holds each direction SACCADE_HOLD_S: most frames are taken with a still head
            yaw = clamp(0.8 * bearing, -45.0, 45.0)
            if started or (abs(yaw - self.look_yaw) >= self.SACCADE_DEG and now - self.look_t >= self.SACCADE_HOLD_S):
                self.look_yaw, self.look_t = yaw, now
            self.look = {"yaw_deg": self.look_yaw, "pitch_add": None, "reason": "line out of view: looking along the route",
                         "until": now + 0.3, "priority": PRIO_AMBIGUOUS}

    SACCADE_DEG = 12.0       # [T2] the route look moves the head in steps of at least this ...
    SACCADE_HOLD_S = 0.5     # ... and holds each direction at least this long

    def _head_request(self, cfg, now):
        """One request at most: lost-line recovery > sharp corner > the line out of view / an undecided hypothesis."""
        req = None
        if cfg["recover_head"]:
            req = self.end_head or self.recovery.head or self.corner.head or self.look
            if req is None and self.hyp.ambiguity > 0.25 and self.hyp.aim is not None and not self.map.empty():
                x, z = to_frame(np.asarray(self.hyp.aim).reshape(1, 2), self.map.odo.pose)[0]
                z -= self.map.shift
                if z > 0.10:
                    req = {"yaw_deg": clamp(math.degrees(math.atan2(x, z)) * 0.6, -35.0, 35.0), "pitch_add": None,
                           "reason": "two possible lines: looking", "until": now + 0.3, "priority": PRIO_AMBIGUOUS}
        if cfg["head_timing"]:
            req = self.head.plan(req, cfg, now, self.map, self.frame_dt, self._clk_ts)
        if req is None:
            self.head_request = None
            return
        add = req.get("pitch_add")
        try:
            base = servo_to_pose(cfg, cfg["line_pan"], cfg["line_tilt"]).pitch_deg
        except KeyError:
            base = None
        self.head_request = {"yaw_deg": round(float(req["yaw_deg"]), 1),
                             "pitch_deg": None if add is None or base is None else round(base + float(add), 1),
                             "reason": req["reason"], "until": req["until"], "priority": req["priority"]}

    # -- state for the UI / logs ----------------------------------------------------------------------------------
    def log_row(self, vector=0.0):
        """A compact line for the session telemetry (car/session_log.py): only scalars and short lists."""
        rec, cor, hr = self.recovery, self.corner, self.head_request
        row = {"mode": self.mode, "v_top": round(self.v_top, 2), "cap": None if self.cap is None else self.cap[1],
               "rivals": len(self.hyp.hyps), "amb": round(self.hyp.ambiguity, 2), "used": self.hyp.used,
               "corner": cor.phase, "vector": round(float(vector or 0.0), 2), "blur": round(self.blur_f, 2),
               "head_yaw": None if hr is None else hr["yaw_deg"], "head_why": None if hr is None else hr["reason"],
               "cpu_ms": round(self.cpu_ms, 2),
               "fps": round(1.0 / max(self.frame_dt, 1e-3), 1),
               "vis_cm": None if self.vis_m is None else round(self.vis_m * 100, 1)}
        if rec.phase is not None:
            row.update(recovery=rec.phase, side=rec.side, reversed_cm=round(rec.reversed_m * 100, 1))
        return row

    def snapshot(self, now=None):
        now = self.map.now if now is None else now
        hr = self.head_request
        out = {"mode": self.mode, "v_top": round(self.v_top, 2),
               "cap": None if self.cap is None else [round(self.cap[0], 2), self.cap[1]],
               "recovery": self.recovery.snapshot(now), "corner": self.corner.snapshot(),
               "hyp": self.hyp.snapshot(), "blur": round(self.blur_f, 2),
               "head": None if hr is None else {"yaw": hr["yaw_deg"], "pitch": hr["pitch_deg"], "why": hr["reason"]},
               "cpu_ms": round(self.cpu_ms, 2), "fps": round(1.0 / max(self.frame_dt, 1e-3), 1),
               "seen_cm": None if self.vis_m is None else round(self.vis_m * 100, 1)}
        return out


LAG_KNOWN_S, LAG_GUESSED_S = 0.03, 0.07   # [T2] uncertainty of cam_servo_lag_s: measured / default
HEAD_SLEW_DEG_S = 240.0                    # [T3] the head servos' slew limit in core (core.CAM_SLEW_DEG_S)


def geometry_known(cfg):
    """[T3] The camera geometry was measured by the calibration (not the defaults' guess)."""
    try:
        return bool(cfg["cam_calibrated"]) and int(cfg["cam_calib_quality"]) > 0
    except (KeyError, TypeError, ValueError):
        return True


def lag_of(cfg):
    """[T3] (servo + camera delay in s, how well it is known in s): cam_servo_lag_s and its uncertainty."""
    try:
        lag = float(cfg["cam_servo_lag_s"])
        from .calibration import BIT
        known = bool(int(cfg["cam_calib_done"]) & BIT["lag"])
    except (KeyError, TypeError, ValueError, ImportError):
        lag, known = 0.13, False
    return lag, (LAG_KNOWN_S if known else LAG_GUESSED_S)


class HeadPlanner:
    """[T3] Lag-aware head control (round 5b). Every head request of the tracking layer (look into a corner's exit,
    along the route, at a rival line, around an end, the lost-line search) goes through here before it reaches the
    servos. Why: between a head command and the picture there are ~0.15 s (servo ~0.08 s + camera ~0.05 s +
    exposure), known to +-0.03 s once measured (+-0.07 s guessed). A frame taken while the head moves is measured
    with an uncertain angle (pose_spread_deg): it is down-weighted or left out of the line memory, so a head that
    swings continuously in a corner leaves the car blind exactly when it needs to see.

    1. AHEAD OF TIME: the head reaches a command `lag` later; by then the car has turned by (yaw rate x lag): the
       command is the direction wanted at that moment (the car's own rotation does part of the work).
    2. BETWEEN FRAMES, STILL WHILE THEY ARE TAKEN: frames come every T (measured); the head angle a frame sees is
       the one commanded `lag` before its time stamp. A move starts just after the instant the last frame "saw"
       (+ the lag uncertainty u). A change that fits before the next frame looks ((T - 2u) x the servo slew: ~5 deg
       at 10 fps with a measured lag, ~25 deg at 6 fps) is made at once and costs no frame; a bigger one is ONE
       saccade (the fewest frames lost), and saccades are at least SACCADE_HOLD_S apart so that the frames
       between them are taken with a still head. Changes smaller than MIN_DEG are not made.
    3. A car standing still moves the head at once (a moved frame costs nothing then: lost-line search, end check);
       the return to the line view after a request goes through the same steps.
    The frames are still weighted by pose certainty (linemap SPREAD_OK_DEG / SPREAD_SKIP_DEG)."""
    MIN_DEG = 3.0            # smaller changes are not worth a moved frame
    SACCADE_HOLD_S = 0.25    # at least this between two saccades (and at least 2 frame periods)
    TICK_S = 0.02            # the control tick: a command takes effect at the next one
    EDGE_S = 0.01            # moves start a little after the last frame's window (the history ramps between ticks)

    def __init__(self):
        self.reset()

    def reset(self):
        self.yaw, self.pitch_add, self.active = 0.0, None, False
        self.last_s = None               # the frame instant after which the last move was made
        self.t_saccade = -1e9
        self._h = []                     # (t, heading) of the last ~0.25 s: the car's yaw rate
        self.moves = 0

    def _yaw_rate(self, m, now):
        th = float(m.odo.pose[2])
        self._h.append((now, th))
        while len(self._h) > 2 and now - self._h[0][0] > 0.25:
            self._h.pop(0)
        t0, th0 = self._h[0]
        return (th - th0) / (now - t0) if now - t0 > 0.05 else 0.0

    def plan(self, req, cfg, now, m, T, ts_last):
        """The request to send now (same keys), or None when the head may go back to the line view."""
        rate = self._yaw_rate(m, now)
        moving = abs(m.odo.v_now) > 0.02
        lag, u = lag_of(cfg)
        if req is None:
            if not self.active:
                return None
            if abs(self.yaw) < self.MIN_DEG or not moving:
                self.active, self.yaw, self.pitch_add = False, 0.0, None
                return None
            req = {"yaw_deg": 0.0, "pitch_add": None, "reason": "back to the line view", "until": now + 0.3,
                   "priority": PRIO_AMBIGUOUS, "car_frame": True}
        want = float(req["yaw_deg"])
        if moving and req.get("priority", 0) < PRIO_RECOVER and not req.get("car_frame"):
            # (+ = right: a car turning right brings a target on its right towards its front by itself)
            want -= math.degrees(rate * lag)
        want = clamp(want, -60.0, 60.0)
        p_want = req.get("pitch_add")
        changed_pitch = (p_want is None) != (self.pitch_add is None) or \
            (p_want is not None and abs(float(p_want) - float(self.pitch_add)) >= self.MIN_DEG)
        if not self.active or not moving:
            self.yaw, self.pitch_add, self.active = want, p_want, True
        elif abs(want - self.yaw) >= self.MIN_DEG or changed_pitch:
            step = self._window(now, T, ts_last, lag, u, abs(want - self.yaw))
            if step > 0.0:
                self.yaw += clamp(want - self.yaw, -step, step)
                if changed_pitch:
                    self.pitch_add = p_want
                self.moves += 1
        out = dict(req)
        out["yaw_deg"], out["pitch_add"] = self.yaw, self.pitch_add
        return out

    def _window(self, now, T, ts_last, lag, u, need):
        """How far (deg) the head may move now (0: wait). `need`: the change wanted (deg)."""
        if ts_last is None or not (0.02 < T < 1.0):
            return need                   # no frames to protect (yet)
        # the head instant each frame sees: ts_k - lag, ts_k = ts_last + k T; the last one before now - u
        e = self.EDGE_S
        s_prev = ts_last - lag + math.floor((now - u - e - (ts_last - lag)) / T) * T
        if self.last_s is not None and abs(s_prev - self.last_s) < 0.5 * T:
            return 0.0                    # one move per frame period
        if now > s_prev + u + e + self.TICK_S + 1e-6:
            return 0.0                    # moves start right after a frame has looked
        clean = max(s_prev + T - u - now - self.TICK_S, 0.0) * HEAD_SLEW_DEG_S
        need = max(need, 1e-3)
        if need <= clean:
            self.last_s = s_prev
            return need
        if now - self.t_saccade >= max(self.SACCADE_HOLD_S, 2.0 * T):
            self.last_s, self.t_saccade = s_prev, now
            return need                   # one saccade
        if clean >= self.MIN_DEG:
            self.last_s = s_prev
            return clean
        return 0.0



def pose_spread_deg(servo_hist, cfg, ts):
    """[T2] How uncertain the camera's yaw / pitch was when a frame was taken at `ts` (degrees): the spread of the
    head angles over [ts - lag - u, ts - lag + u], u = how well the servo + camera delay `cam_servo_lag_s` is
    known (measured by the calibration's "Servo lag" step, or the default guess). Still head: 0, whatever the lag.

    Why (round 5b, end-to-end simulator): with the default lag 0.08 s against a real chain of ~0.13 s, every frame
    taken while the tracking turned the head in a corner was measured with the wrong angle (7 deg at 150 deg/s) and
    the 30 cm bend went 48 cm off. Such frames are now down-weighted or left out of the line memory (linemap)."""
    if servo_hist is None or ts is None:
        return 0.0
    lag, u = lag_of(cfg)
    pts = [servo_hist.at(ts - lag + d) for d in (-u, -0.5 * u, 0.0, 0.5 * u, u)]
    pts = [p for p in pts if p is not None]
    if len(pts) < 2:
        return 0.0
    pans, tilts = [p[0] for p in pts], [p[1] for p in pts]
    gp = abs(float(cfg["cam_pan_gain"])) or 1.0
    gt = abs(float(cfg["cam_tilt_gain"])) or 1.0
    return max((max(pans) - min(pans)) * gp, (max(tilts) - min(tilts)) * gt)


def attach(linemap):
    """The tracking layer of a line map (created on first use): models that share a map share the layer."""
    trk = getattr(linemap, "tracking", None)
    if trk is None:
        trk = linemap.tracking = Tracking(linemap)
    return trk


def head_target(cfg, req, now):
    """(pan, tilt) servo angles for a head request (None when there is none, or it has expired)."""
    if not req or now > float(req.get("until", 0.0)):
        return None
    base = servo_to_pose(cfg, cfg["line_pan"], cfg["line_tilt"])
    pitch = req.get("pitch_deg")
    pan, tilt = pose_to_servo(cfg, float(req.get("yaw_deg", 0.0)), base.pitch_deg if pitch is None else float(pitch))
    return (clamp(pan, float(cfg["cam_pan_min"]), float(cfg["cam_pan_max"])),
            clamp(tilt, float(cfg["cam_tilt_min"]), float(cfg["cam_tilt_max"])))


def apply_head_request(core, now):
    """Fallback driver of `core.head_request` (the gaze controller of [G] is the real one: when it sets
    `gaze.obeys_requests = True` this does nothing). Never during the obstacle check, never while the user moves
    the camera by hand, only in autopilot. Returns True when it moved the head target."""
    req = getattr(core, "head_request", None)
    gaze = getattr(core, "gaze", None)
    if getattr(gaze, "obeys_requests", False):
        return False
    if req is None:
        if getattr(core, "_head_req_active", False):       # the request is over: back to the line view, once
            core._head_req_active = False
            if core.mode == "auto" and not (gaze is not None and gaze.active):
                core.pan_t, core.tilt_t = float(core.cfg["line_pan"]), float(core.cfg["line_tilt"])
                core._clamp_cam()
        return False
    if core.mode != "auto" or core._look is not None or core.estop or not core.link_ok:
        return False
    if gaze is not None and now < getattr(gaze, "paused_until", 0.0):
        return False
    aim = head_target(core.cfg, req, now)
    if aim is None:
        return False
    core.pan_t, core.tilt_t = aim
    core._clamp_cam()
    core._head_req_active = True
    return True

"""The line as a path, from the evidence map (ATLAS step 3), with a short prediction beyond what was seen.

  1. Ridge filter. The tape is a band of known width; on the map (metric, top view) a band-pass filter matched to
     that width (difference of two Gaussians) is high on the tape's centre line, low inside wide bright areas
     (a wall, a big reflection) and on thin scratches.
  2. Anchor. Where the line is next to the car: the ridge cell closest to where the previous path passed (the line
     does not jump), or, when there is no previous path, the strongest ridge near the car's nose.
  3. Trace. From the anchor, forwards and backwards, in steps of 3 cm: among the directions within +-60 deg of the
     current heading, take the one with the highest ridge value (minus a small price for turning). A hole in the
     tape (worn, hidden, not seen yet) is jumped straight ahead when ridge is found again within `gap_m`.
  4. The end (end_state). If every direction beyond the last point was SEEN from close (where a tape would be
     resolved) and is floor, and no tape-like evidence goes on straight ahead (a hole), the line really ends there:
     "end". Floor straight on but the sides not seen yet: "check", with points for the head to inspect. Otherwise the
     line just leaves what we know: it is continued with the curvature of its last 30 cm (at most 4 /m), fading to
     straight, for `predict_m` - marked as predicted, with a confidence that falls with the distance and is 0 from
     the first predicted point over floor already seen.
  A path that ends at or behind the car is kept (the end of the line); any line found ahead replaces it. With no
  width learned yet, the engine tries a few widths (engine._cold_widths); the width is then measured on the map.
"""
import math

import cv2
import numpy as np


class Path:
    """Result of the tracer. Points are in the odometry (world) frame, ordered along the driving direction."""
    __slots__ = ("pts", "conf", "kind", "s", "anchor_i", "end", "seen_len", "width_m", "strength", "inspect")

    def __init__(self, pts, conf, kind, anchor_i, end, width_m=None, strength=0.0):
        self.pts = pts                  # (N, 2) world
        self.conf = conf                # (N,) 0..1
        self.kind = kind                # (N,) 0 = seen, 1 = jumped hole, 2 = predicted
        d = np.hypot(*np.diff(pts, axis=0).T) if len(pts) > 1 else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(d)])
        self.anchor_i = anchor_i
        self.end = end                  # "open" (unknown beyond), "end" (seen floor beyond), "edge" (map border),
                                        # "check" (floor straight on, the sides not seen yet: look there)
        self.inspect = None             # world points the head should look at to settle "check"
        seen = np.flatnonzero(kind < 2)
        self.seen_len = float(self.s[seen[-1]] - self.s[anchor_i]) if len(seen) and seen[-1] > anchor_i else 0.0
        self.width_m = width_m
        self.strength = strength

    def __len__(self):
        return len(self.pts)


_RING = {}


def _ring_kernel(tape_cells):
    """Normalised annulus between 0.95 and 1.7 tape widths from the centre (cached per width)."""
    key = round(float(tape_cells) * 4) / 4.0
    k = _RING.get(key)
    if k is None:
        r2 = max(1.7 * key, 2.5)
        r1 = max(0.95 * key, 1.2)
        n = int(math.ceil(r2))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
        d = np.hypot(xx, yy)
        k = ((d >= r1) & (d <= r2)).astype(np.float32)
        k /= max(float(k.sum()), 1.0)
        _RING[key] = k
    return k


def ridge_map(E, tape_cells):
    """Band-pass of the evidence E (0..1) matched to a band `tape_cells` wide: the evidence right there, minus what
    surrounds it one tape width away. On the tape's centre line the ring only meets tape ahead and behind (about a
    third of it): high. Inside anything wider than the tape (a wall, a window's reflection) the ring is full: zero or
    less. Thin scratches hardly fill the centre: low."""
    a = cv2.GaussianBlur(E, (0, 0), max(0.6, tape_cells * 0.30))
    ring = cv2.filter2D(E, -1, _ring_kernel(tape_cells), borderType=cv2.BORDER_CONSTANT)
    return a - 1.25 * ring


class PathTracer:
    def __init__(self, memory, step_m=0.03, fan_deg=60.0, gap_m=0.18, thr=0.12, max_len_m=2.2, back_m=0.35,
                 predict_m=0.35):
        self.mem = memory
        self.step = step_m / memory.cell            # cells
        self.fan = np.radians(np.arange(-fan_deg, fan_deg + 1, 10.0))
        self.gap_steps = max(1, int(round(gap_m / step_m)))
        self.thr = thr
        self.max_steps = int(max_len_m / step_m)
        self.back_steps = int(back_m / step_m)
        self.predict_m = predict_m
        self.step_m = step_m
        self.R = None
        self.turn_cost = 0.22                        # price of a 60 deg turn in one 3 cm step (ridge units)
        self.prev = None                             # previous Path

    def reset(self):
        self.prev = None

    # ------------------------------------------------------------------ helpers
    def _val(self, c):
        n = self.mem.n
        ci, ri = int(round(c[0])), int(round(c[1]))
        if 0 <= ci < n and 0 <= ri < n:
            return float(self.R[ri, ci])
        return -1.0

    def _refine(self, c, d):
        """Slide c sideways (across direction d) onto the ridge crest, at most 2 cells."""
        nrm = np.array([-d[1], d[0]])
        offs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        C = c[None, :] + offs[:, None] * nrm[None, :]
        v = self.mem.sample_linear(self.R, C)
        w = np.maximum(v - self.thr * 0.5, 0.0)
        if w.sum() <= 1e-6:
            return c
        return c + nrm * float((w * offs).sum() / w.sum())

    def _dir_at(self, c, hint):
        """Local direction of the ridge at cell c (unit vector), signed like `hint`."""
        r = 4
        ci, ri = int(round(c[0])), int(round(c[1]))
        n = self.mem.n
        if not (r <= ci < n - r and r <= ri < n - r):
            return hint
        P = np.maximum(self.R[ri - r:ri + r + 1, ci - r:ci + r + 1] - self.thr * 0.5, 0.0)
        tot = P.sum()
        if tot < 1e-6:
            return hint
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        mx, my = (P * xx).sum() / tot, (P * yy).sum() / tot
        cxx = (P * (xx - mx) ** 2).sum() / tot
        cyy = (P * (yy - my) ** 2).sum() / tot
        cxy = (P * (xx - mx) * (yy - my)).sum() / tot
        ang = 0.5 * math.atan2(2 * cxy, cxx - cyy)      # principal axis of the patch (image moments)
        d = np.array([math.cos(ang), math.sin(ang)])
        return d if float(d @ hint) >= 0 else -d

    def _march(self, c0, d0, max_steps):
        """Trace from c0 in direction d0. Returns (cells list, kinds list, end reason)."""
        pts, kinds = [], []
        c, d = np.array(c0, float), np.array(d0, float)
        n = self.mem.n
        hole = 0
        pending = []
        end = "open"
        for _ in range(max_steps):
            ang = math.atan2(d[1], d[0])
            fan = self.fan if hole == 0 else self.fan[np.abs(self.fan) <= 0.36]     # in a hole: nearly straight on
            A = ang + fan
            C = c[None, :] + self.step * np.stack([np.cos(A), np.sin(A)], 1)
            v = self.mem.sample_linear(self.R, C) - self.turn_cost * (fan / 1.05) ** 2
            k = int(np.argmax(v))
            nc = C[k]
            if not (1 <= nc[0] < n - 1 and 1 <= nc[1] < n - 1):
                end = "edge"
                break
            if v[k] > self.thr:
                nd = np.array([math.cos(A[k]), math.sin(A[k])])
                nc = self._refine(nc, nd)
                d = nc - c
                d /= max(np.linalg.norm(d), 1e-9)
                if pending:
                    pts += pending
                    kinds += [1] * len(pending)
                    pending = []
                hole = 0
                pts.append(nc)
                kinds.append(0)
                c = nc
            else:
                hole += 1
                c = c + self.step * d
                pending.append(c.copy())
                if hole > self.gap_steps:
                    break
        return pts, kinds, end

    # ------------------------------------------------------------------ anchors
    def _anchors(self, car_cell, heading, reach_cells, k=3):
        """Candidate places where the line passes next to the car: [(cell, direction, from_previous_path)].
        First the previous path's own crossing (the line does not jump), then the strongest separate ridge spots
        within reach. Every candidate is traced; the best PATH wins (trace()), not the best spot."""
        R, n = self.R, self.mem.n
        out = []
        if self.prev is not None and len(self.prev) >= 2:
            C = self.mem.to_cell(self.prev.pts)
            d2 = ((C - car_cell) ** 2).sum(1)
            for i in np.argsort(d2):
                if d2[i] > (reach_cells * 1.6) ** 2:
                    break
                j0, j1 = max(i - 1, 0), min(i + 1, len(C) - 1)
                t = C[j1] - C[j0]
                t = t / max(np.linalg.norm(t), 1e-9)
                c = self._refine(C[i], t)
                if self._val(c) > self.thr:
                    out.append((c, self._dir_at(c, t), True))
                    break
        r = int(reach_cells)
        ci, ri = int(round(car_cell[0])), int(round(car_cell[1]))
        c0, c1, r0, r1 = max(ci - r, 0), min(ci + r + 1, n), max(ri - r, 0), min(ri + r + 1, n)
        if c1 - c0 < 3 or r1 - r0 < 3:
            return out
        sub = R[r0:r1, c0:c1]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        dx, dy = xx - car_cell[0], yy - car_cell[1]
        along = dx * heading[0] + dy * heading[1]
        side = -dx * heading[1] + dy * heading[0]
        dist = np.hypot(dx, dy)
        score = sub - 0.25 * (np.abs(side) / max(r, 1)) - 0.15 * (dist / max(r, 1)) - 0.3 * (along < -0.25 * r)
        score = np.where((dist > r) | (sub <= self.thr), -9.0, score)
        for _ in range(k):
            kk = int(np.argmax(score))
            if score.flat[kk] <= -9:
                break
            c = np.array([float(xx.flat[kk]), float(yy.flat[kk])])
            if all(np.hypot(*(c - o[0])) > 5 for o in out):
                out.append((c, self._dir_at(c, heading), False))
            score[np.hypot(xx - c[0], yy - c[1]) < 9] = -9.0        # next candidate: somewhere else
        return out

    # ------------------------------------------------------------------ main
    def _cold(self, car_cell, heading, E, reach_cells):
        """No path yet (or it was lost): trace from every candidate anchor, keep the best PATH."""
        mem = self.mem
        best, best_score = None, -1e9
        for c0, d0, _ in self._anchors(car_cell, heading, reach_cells):
            cand = self._trace_from(c0, d0, heading, None, E)
            if cand is None:
                continue
            C, kinds, anchor_i, end = cand
            seen = kinds == 0
            strength = float(np.mean(mem.sample(self.R, C[seen]))) if seen.any() else 0.0
            ic = int(np.argmin(np.hypot(*(C - car_cell).T)))
            n_seen = int(seen[ic:].sum())            # only what lies AHEAD of the car counts
            if n_seen < 3:
                continue
            d_car = float(np.min(np.hypot(*(C - car_cell).T))) * mem.cell
            # the line the car stands on: starts close to it, and leaves roughly the way the car points
            k = min(ic + 5, len(C) - 1)
            tv = C[k] - C[ic]
            align = float(tv @ heading) / max(np.linalg.norm(tv), 1e-9)
            score = n_seen * self.step_m * (0.5 + strength) - 0.8 * d_car + 0.15 * align
            if score > best_score:
                best, best_score = (C, kinds, anchor_i, end, strength), score
        return best, best_score

    def _follow_prev(self, car_cell, E):
        """Keep the path we have: slide every point sideways onto the ridge, cut what lost its tape, extend the far
        end. The line cannot jump from one frame to the next this way."""
        mem = self.mem
        prev = self.prev
        keep = prev.kind < 2
        C = mem.to_cell(prev.pts[keep])
        if len(C) < 3:
            return None
        ic = int(np.argmin(np.hypot(*(C - car_cell).T)))
        i0 = max(0, ic - self.back_steps)
        C = C[i0:]
        ic -= i0
        if len(C) < 3:
            return None
        t = np.gradient(C, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        offs = np.arange(-3.0, 3.01, 1.0)
        S = C[:, None, :] + offs[None, :, None] * nrm[:, None, :]
        v = mem.sample_linear(self.R, S.reshape(-1, 2)).reshape(len(C), len(offs))
        w = np.maximum(v - self.thr * 0.5, 0.0)
        tot = w.sum(1)
        shift = np.where(tot > 1e-6, (w * offs[None, :]).sum(1) / np.maximum(tot, 1e-6), 0.0)
        C = C + np.clip(shift, -1.5, 1.5)[:, None] * nrm            # (at most 3 cm per frame)
        sup = v.max(1) > self.thr
        idx = np.flatnonzero(sup)
        if len(idx) < 2:
            return None                    # (a path that ends at or behind the car is kept: the end of the line)
        C, sup = C[:idx[-1] + 1], sup[:idx[-1] + 1]                 # drop the unsupported far tail (re-traced below)
        # a long stretch without tape AHEAD of the car: the path is cut there
        run, cut = 0, None
        for i in range(max(ic, 0), len(C)):
            run = 0 if sup[i] else run + 1
            if run > self.gap_steps:
                cut = i - run
                break
        if cut is not None:
            if cut <= ic + 1:
                return None
            C, sup = C[:cut + 1], sup[:cut + 1]
        kinds = np.where(sup, 0, 1).astype(np.int8)
        # even spacing again, then extend the far end
        C, kinds = self._resample(C, kinds)
        k = min(len(C) - 1, 3)
        d = C[-1] - C[-1 - k]
        d /= max(np.linalg.norm(d), 1e-9)
        room = self.max_steps - len(C)
        end = "open"
        if room > 0:
            fwd, kf, end = self._march(C[-1], d, room)
            if fwd:
                C = np.vstack([C, np.array(fwd)])
                kinds = np.concatenate([kinds, np.array(kf, np.int8)])
        else:
            end = "edge"
        for _ in range(1):
            if len(C) >= 5:
                Cs = C.copy()
                Cs[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
                C = Cs
        ic = int(np.argmin(np.hypot(*(C - car_cell).T)))
        seen = kinds == 0
        strength = float(np.mean(mem.sample(self.R, C[seen]))) if seen.any() else 0.0
        return C, kinds, ic, end, strength

    def _resample(self, C, kinds):
        d = np.hypot(*np.diff(C, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(d)])
        if s[-1] < self.step * 2:
            return C, kinds
        q = np.arange(0.0, s[-1] + 1e-6, self.step)
        Cn = np.stack([np.interp(q, s, C[:, 0]), np.interp(q, s, C[:, 1])], 1)
        j = np.clip(np.searchsorted(s, q), 0, len(kinds) - 1)
        return Cn, kinds[j]

    def trace(self, pose, t, tape_m=0.04, reach_m=0.45, ref_ahead_m=0.0):
        """Path around the car at `pose` (x, z, heading), or None."""
        mem = self.mem
        E = mem.evidence()
        self.R = ridge_map(E, tape_m / mem.cell)
        heading = np.array([math.sin(pose[2]), math.cos(pose[2])])
        ref = np.array([pose[0], pose[1]]) + ref_ahead_m * heading
        car_cell = mem.to_cell(ref)[0]
        best = None
        if self.prev is not None and len(self.prev) >= 3:
            best = self._follow_prev(car_cell, E)
        ahead_len = 0.0
        if best is not None:
            C, kinds, ic = best[0], best[1], best[2]
            ahead_len = float((kinds[ic:] == 0).sum()) * self.step_m
        if best is None or ahead_len < 0.12:
            cold, _ = self._cold(car_cell, heading, E, reach_m / mem.cell)
            if cold is not None:
                Cc, kc = cold[0], cold[1]
                icc = int(np.argmin(np.hypot(*(Cc - car_cell).T)))
                cold_len = float((kc[icc:] == 0).sum()) * self.step_m
                # (a kept path that ends at or behind the car gives way to any line found ahead)
                need = max(2.0 * ahead_len, 0.25) if ahead_len > 0.03 else 0.06
                if best is None or cold_len > need:
                    best = cold
        if best is None:
            self.prev = None
            return None
        C, kinds, anchor_i, end, strength = best
        conf = np.clip(mem.sample(E, C) * 1.3, 0.0, 1.0).astype(np.float64)
        conf[kinds == 1] *= 0.5
        # what is beyond the end? (see end_state)
        inspect = None
        if end == "open" and len(C) >= 3:
            end, inspect = self.end_state(C)
        W = mem.to_world(C)
        pts, cf, kd = W, conf, kinds
        if end in ("open", "check") and self.predict_m > 0 and len(W) >= 4:
            ext, ec = self._predict(W)
            if len(ext):
                # a prediction over floor that was already seen as floor (even from afar) earns nothing: from the
                # first such point on, its confidence is 0 (the pilot gives no credit to it: end of the line ahead)
                Lp = mem.sample(mem.L, mem.to_cell(ext))
                bad = np.flatnonzero(Lp < -0.5)
                if len(bad):
                    ec = ec.copy()
                    ec[bad[0]:] = 0.0
                pts = np.vstack([W, ext])
                cf = np.concatenate([conf, ec])
                kd = np.concatenate([kinds, np.full(len(ext), 2, np.int8)])
        p = Path(pts, cf, kd, anchor_i, end, strength=strength)
        p.inspect = inspect
        self.prev = p
        return p

    END_FAN_DEG = np.arange(-105.0, 105.1, 15.0)
    END_CONE_DEG = 20.0

    def end_state(self, C):
        """Is the last point C[-1] the end of the line? Probes 6 to 21 cm beyond it, in every direction the tape could
        take (+-105 deg: a 120 deg corner turns the tape back that far). A direction is "floor" when most of its
        probes were seen from close enough to resolve the tape (seen_w, memory.integrate) and are clearly not tape;
        "unknown" when not seen well enough. Any probe with tape evidence: the line may go on (a hole, a corner
        not traced yet): not an end.
            all floor                                      -> "end"
            straight on (+-20 deg) floor, sides unknown    -> "check"
            otherwise                                      -> "open"
        With no tape in sight, the directions not seen well enough are returned (inspect): the head looks there.
        A hole (up to ~16 cm here) has tape again within the probes, a sharp corner shows tape to the side once
        seen: neither is called an end."""
        mem = self.mem
        tv = C[-1] - C[-3]
        a0 = math.atan2(tv[1], tv[0])
        dist = np.arange(2, 8)[:, None] * self.step
        unknown = []
        cone_ok = True
        for da in np.radians(self.END_FAN_DEG):
            a = a0 + da
            probe = C[-1][None, :] + np.array([math.cos(a), math.sin(a)])[None, :] * dist
            Lb = mem.sample(mem.L, probe)
            wb = mem.sample(mem.seen_w, probe)
            if (Lb > 1.5).any():
                return "open", None
            floor = np.mean((wb > 0.35) & (Lb < -1.0)) >= 0.8
            if not floor:
                if abs(math.degrees(da)) <= self.END_CONE_DEG:
                    cone_ok = False
                unknown.append(probe[2])
        if not unknown:
            return "end", None
        return ("check" if cone_ok else "open"), mem.to_world(np.array(unknown))

    def _trace_from(self, c0, d0, heading, prevC, E):
        """Trace both ways from an anchor. Returns (cells (N, 2), kinds, anchor index, end reason) or None."""
        want = heading
        if prevC is not None:
            i = int(np.argmin(((prevC - c0) ** 2).sum(1)))
            if ((prevC[i] - c0) ** 2).sum() < 36:
                j0, j1 = max(i - 1, 0), min(i + 1, len(prevC) - 1)
                tv = prevC[j1] - prevC[j0]
                if np.linalg.norm(tv) > 1e-6:
                    want = tv / np.linalg.norm(tv)
        if float(d0 @ want) < 0:
            d0 = -d0
        fwd, kf, end = self._march(c0, d0, self.max_steps)
        bwd, kb, _ = self._march(c0, -d0, self.back_steps)
        cells = bwd[::-1] + [np.array(c0, float)] + fwd
        if len(cells) < 3:
            return None
        kinds = np.array(kb[::-1] + [0] + kf, np.int8)
        C = np.array(cells)
        for _ in range(2):                       # smoothing along the path (the tracer steps on a grid)
            if len(C) >= 5:
                Cs = C.copy()
                Cs[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
                C = Cs
        return C, kinds, len(bwd), end

    def measure_width(self, path, max_s=0.7, E=None):
        """Width (m) of the tape's band ON THE MAP, measured across the seen part of the path near the car, or None.

        What the ridge filter needs is the band as the map holds it (the tape plus the smear of the head pose), so
        it is measured on the map. Not with a threshold (the evidence's height varies: a threshold measured 2 to 7
        cm for a 3 cm tape): the profile across the path, minus its floor level, gives an "equivalent box"
        width = area / height (the height: the mean of the profile's top two samples), the median over the
        points. Profiles that do not fall back to the floor on both sides (another band beside it, a wide
        reflection) are skipped."""
        mem = self.mem
        C = mem.to_cell(path.pts)
        idx = [i for i in range(max(path.anchor_i, 1), len(C) - 1)
               if path.kind[i] == 0 and path.s[i] - path.s[path.anchor_i] <= max_s]
        if len(idx) < 6:
            return None
        if E is None:
            E = mem.evidence()
        offs = np.arange(-6.0, 6.01, 0.5)                          # cells (+-12 cm)
        c = len(offs) // 2
        idx = idx[::2]
        t = C[np.array(idx) + 1] - C[np.array(idx) - 1]
        n = np.stack([-t[:, 1], t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        S = C[idx][:, None, :] + offs[None, :, None] * n[:, None, :]
        Sx = (S[..., 0]).astype(np.float32)
        Sy = (S[..., 1]).astype(np.float32)
        V = cv2.remap(E, Sx, Sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        widths = []
        for v in V:
            edge = np.concatenate([v[:3], v[-3:]])
            base = float(np.median(edge))
            top = float(np.mean(np.sort(v[c - 3:c + 4])[-2:]))
            h = top - base
            if h < 0.25 or edge.max() > base + 0.5 * h:
                continue                                           # weak, or not a lone band
            area = float(np.clip(v - base, 0.0, None).sum()) * 0.5
            widths.append(area / h * mem.cell)
        if len(widths) < 4:
            return None
        return float(np.median(widths))

    def _predict(self, W):
        """Continue the path with the curvature of its last ~30 cm, fading to straight."""
        k = min(len(W) - 1, int(0.30 / self.step_m))
        seg = W[-(k + 1):]
        d = np.diff(seg, axis=0)
        ang = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))          # heading of each step (0 = +z, + = towards +x)
        if len(ang) >= 4:
            kap = float(np.polyfit(np.arange(len(ang)) * self.step_m, ang, 1)[0])   # rad per metre
        else:
            kap = 0.0
        kap = max(-4.0, min(4.0, kap))            # (radius >= 25 cm, about the car's own: tighter left the real tape)
        a = float(np.mean(ang[-3:]))
        p = W[-1].copy()
        out, conf = [], []
        nsteps = int(self.predict_m / self.step_m)
        for i in range(nsteps):
            f = 1.0 - (i + 1) / (nsteps + 1.0)
            a += kap * self.step_m * f
            p = p + self.step_m * np.array([math.sin(a), math.cos(a)])
            out.append(p.copy())
            conf.append(0.45 * f)
        return np.array(out), np.array(conf)

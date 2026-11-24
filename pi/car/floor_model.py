"""Where does the floor end in the picture? ([P], round 4, November 2026)

"You cannot really know where the horizon is: make an intelligent system." The camera sits 9 cm above a glossy
floor; the top of the picture is often a wall, windows, chairs - and whatever is bright up there was followed as
"the line". The camera geometry gives a horizon row, but it was wrong by tens of degrees on the first real runs.
So the floor limit is ESTIMATED every frame from several independent clues, and no single one is trusted:

  1. Geometry (prior): the horizon row of this frame's camera model (head pitch from the servo history). Exact when
     the calibration is right, useless when it is not; it never sees a wall that is nearer than the horizon.
  2. The picture itself, on a tiny copy (96 x 72), in 12 vertical strips. In each strip we look for the row that
     best splits "not floor above / floor below":
        * a long near-horizontal edge (skirting board, wall/floor boundary): the strip's brightness jumps there and
          what lies just above differs from the floor below;
        * clutter: above the floor the picture is busy (chairs, legs, people, windows), the glossy floor is smooth
          (its reflections are blurred) - the share of busy cells above the row minus below it.
     A tape that runs up to the top of the picture also looks like "something else starts here", but only in the
     strips it crosses: a boundary needs the agreement of most strips on one straight line (robust line fit).
     Strips with no boundary vote for "floor up to the top".
  3. Time: the limit is smoothed over frames (median of the recent good measurements, in rows RELATIVE to the
     geometric horizon), and
  4. head motion: because the memory is kept relative to the geometric horizon of each frame, tilting the head
     moves the remembered limit with the picture, at once, without waiting for new evidence.

Fusion: a confident picture boundary wins (also when it contradicts the geometry: that is reported, the
calibration can use it). Without a boundary in the picture: if what lies above the geometric horizon looks like
floor (smooth, most strips open), the geometry is not believed and the limit is the top of the picture with a low
confidence; otherwise the geometric horizon is used.

Output (FloorLimit): `v` = image row (full-frame pixels, at the middle column) above which the picture is not floor,
`slope` (rows per column, the boundary may be slanted), `conf` 0..1 and `source` ("image" / "geometry" /
"open floor" / "memory"). `row_at(u)` gives the limit at a column. Cost: about 0.5 ms on the dev container.
"""
import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

SMALL_W, SMALL_H = 96, 72
N_STRIPS = 12
BUSY_GRAD = 9.0          # grey levels per small pixel: a cell with a stronger gradient is "busy" (clutter, edges)
BUSY_ABOVE = 0.35        # share of busy cells needed above a row for the clutter cue
EDGE_MIN = 14.0          # grey levels: brightness jump of a strip across a boundary row
MIN_SUPPORT = 0.6        # share of the strips that must agree on a boundary line
LINE_TOL = 0.06          # ... within this fraction of the picture height
MAX_SLOPE = 0.35         # rows per column: steeper "boundaries" are not a floor limit (a tape edge, a table leg)
MEMORY = 8               # recent measurements kept (median)
MEMORY_S = 1.2           # ... and for how long (s)
OPEN_HOLD_S = 0.3        # a remembered boundary survives this long of "no boundary at all" (one blurred frame)


@dataclass
class FloorLimit:
    v: float                 # row at the middle column, full-frame pixels (0 = the whole picture is floor)
    slope: float = 0.0       # rows per column
    conf: float = 0.0
    source: str = "geometry"
    v_geom: float = 0.0      # geometric horizon row of this frame (may be outside the picture)
    v_image: float = None    # what the picture alone said this frame (None: no boundary seen)
    width: int = 640

    def row_at(self, u):
        return self.v + self.slope * (np.asarray(u, float) - self.width / 2.0)


class FloorModel:
    def __init__(self):
        self.fast = False            # [P3] Param vision_fast (set by Perception): see image_boundary
        self._mem = deque()          # (ts, v relative to the geometric horizon, slope, conf)
        self._open_since = None      # since when the picture has looked like floor right up to the top
        self.last = None
        self.debug = {}

    def reset(self):
        self._mem.clear()
        self._open_since = None
        self.last = None

    # ------------------------------------------------------------------ the picture's own evidence
    @staticmethod
    def image_boundary(frame, fast=False):
        """(row fraction 0..1 at the middle column, slope in row-fraction per column-fraction, quality 0..1,
        open_frac) from the picture alone, or (None, 0, 0, open_frac) when no floor limit is seen.
        open_frac = share of the strips in which the floor seems to go on to the top of the picture."""
        if fast and frame.ndim == 3:
            # [P3] brightness first, then shrunk: a third of the work (the same picture within one grey level)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(frame, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) if small.ndim == 3 else small.astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        busy = (np.abs(gx) + np.abs(gy)) > BUSY_GRAD
        sw = SMALL_W // N_STRIPS
        H = SMALL_H
        # per strip and row: mean brightness, share of busy cells
        m = g.reshape(H, N_STRIPS, sw).mean(2)                      # (H, strips)
        b = busy.reshape(H, N_STRIPS, sw).mean(2)
        # clutter cue: share of busy cells above the row minus below it. (It prefers a split a little too HIGH when
        # things stand on the floor - chair bases, shoes: the safe side, real floor is never cut off.)
        cb = np.vstack([np.zeros((1, N_STRIPS), np.float32), np.cumsum(b, 0)])               # busy rows in [0, v)
        idx = np.arange(H)
        above = cb[:-1] / np.maximum(idx, 1)[:, None]
        below = (cb[-1][None, :] - cb[:-1]) / (H - idx)[:, None]
        clutter = np.clip(above - below, 0.0, 1.0) * np.clip(idx / 4.0, 0.0, 1.0)[:, None]   # (needs a few rows above)
        clutter[above < BUSY_ABOVE] = 0.0         # a few edges above (a tape, a shoe on the floor) are not "clutter"
        # edge cue: the strip's brightness jumps across the row (3 rows below vs 3 rows above), the jump is SHARP
        # (a soft brightness gradient of the glossy floor is not a boundary) and what is above STAYS different
        # further up (a tape crossing the strip is a band: above it the floor comes back)
        k = 3
        cm = np.vstack([np.zeros((1, N_STRIPS), np.float32), np.cumsum(m, 0)])
        lo3 = (cm[np.minimum(idx + k, H)] - cm[idx]) / np.maximum(np.minimum(idx + k, H) - idx, 1)[:, None]
        up3 = (cm[idx] - cm[np.maximum(idx - k, 0)]) / np.maximum(idx - np.maximum(idx - k, 0), 1)[:, None]
        up_all = cm[idx] / np.maximum(idx, 1)[:, None]                                       # mean of all rows above
        lo_n = np.minimum(idx + 4 * k, H)
        lo12 = (cm[lo_n] - cm[idx]) / np.maximum(lo_n - idx, 1)[:, None]
        jump = np.abs(lo3 - up3)
        # ... all the way: the very top of the picture (the upper quarter of what is above the row) must differ from
        # the floor below as well. A wide tape lying ACROSS the picture has floor again above it.
        n_top = np.maximum(idx // 4, np.minimum(idx, 2))
        up_top = cm[n_top] / np.maximum(n_top, 1)[:, None]
        # ... and the very bottom of the strip (the floor in front of the car) must differ from that top too: with
        # a band, both are floor.
        n_bot = np.minimum(idx + (3 * (H - idx)) // 4, H - 1)
        bottom = (cm[H] - cm[n_bot]) / (H - n_bot)[:, None]
        stays = np.minimum(np.minimum(np.abs(lo12 - up_all), np.abs(lo12 - up_top)), np.abs(bottom - up_top))
        step1 = np.abs(m - np.vstack([m[:1], m[:-1]]))                                       # row v against row v-1
        step1 = np.maximum(step1, np.vstack([step1[1:], step1[-1:]]))
        sharp = np.clip(step1 / np.maximum(0.45 * jump, 1.0), 0.0, 1.0)
        edge = np.clip(np.minimum(jump, stays) / EDGE_MIN - 1.0, 0.0, 3.0) / 3.0 * sharp
        edge[:3] = 0.0
        clutter = 1.6 * clutter * (0.4 + np.clip(jump / EDGE_MIN, 0.0, 1.0))
        clutter[H - 6:] = 0.0
        score = edge + clutter
        score[H - 6:] = 0.0                       # a boundary in the last rows is the car's own bumper, not a wall
        cols = np.arange(N_STRIPS)
        s_max = score.max(0)
        has = s_max > 0.3
        # Per strip: the HIGHEST row that scores nearly as well as the best one. With several boundaries one above
        # the other (a tape lying across a floor that is brighter beyond it, then the real wall), the floor ends at
        # the upper one - and a limit that is too high is the safe mistake (real floor is never cut off).
        best = np.argmax(score >= np.maximum(0.6 * s_max, 0.3)[None, :], 0)
        s_best = score[best, cols]
        open_frac = float(1.0 - has.mean())
        xs = (cols + 0.5) / N_STRIPS - 0.5                          # column fraction, 0 = middle
        ys = best.astype(np.float32) / H
        dbg = dict(rows=ys, has=has, score=s_best)
        if has.mean() < MIN_SUPPORT:
            return None, 0.0, 0.0, open_frac, dbg
        sel = np.nonzero(has)[0]
        # robust line: every pair of supporting strips proposes a line, the one with the most strips near it wins
        # (the first of equals). [P3] All pairs at once (66 pairs looped in Python were half of this function).
        best_fit, best_in = None, -1
        ii, jj = np.triu_indices(len(sel), 1)
        if ii.size:
            p, r = sel[ii], sel[jj]
            sl = (ys[r] - ys[p]) / (xs[r] - xs[p])
            ok = np.abs(sl) * SMALL_H / SMALL_W <= MAX_SLOPE
            inl = has[None, :] & (np.abs(ys[None, :] - (ys[p][:, None] + sl[:, None] * (xs[None, :] - xs[p][:, None])))
                                  < LINE_TOL)
            cnt = np.where(ok, inl.sum(1), -1)
            k = int(np.argmax(cnt))
            if cnt[k] > best_in:
                best_in, best_fit = int(cnt[k]), inl[k]
        if best_fit is not None and best_in >= MIN_SUPPORT * N_STRIPS:
            sl, v0 = np.polyfit(xs[best_fit], ys[best_fit], 1)
            q = float(np.clip(best_in / N_STRIPS, 0, 1) * np.clip(np.median(s_best[best_fit]) / 0.8, 0.3, 1.0))
            return float(v0), float(sl), q, open_frac, dbg
        # ragged clutter (chair bases reach down into the floor): no straight line, but in most strips the picture
        # is busy above some row and calm below. The far end of the floor is above the things standing on it: take
        # a high row (30th percentile). Only the clutter cue counts here: edges that do not line up are tape
        # borders, shoes, shadows - not the end of the floor.
        messy = clutter[best, cols] > 0.3
        if messy.mean() < MIN_SUPPORT:
            return None, 0.0, 0.0, open_frac, dbg
        return float(np.percentile(ys[messy], 30)), 0.0, 0.35 * float(messy.mean()), open_frac, dbg

    # ------------------------------------------------------------------ fusion
    def update(self, frame, cam, ts=None, calibrated=False):
        """Floor limit of this frame. cam: CameraModel of the frame (its head pose); calibrated: is the geometry
        trusted (calibration done)?"""
        h, w = frame.shape[:2]
        v_geom = float(cam.for_size(w, h).horizon_v())
        v_img, slope, q, open_frac, dbg = self.image_boundary(frame, self.fast)
        self.debug = dbg
        now = ts if ts is not None else 0.0
        while self._mem and (now - self._mem[0][0] > MEMORY_S or now < self._mem[0][0]):
            self._mem.popleft()

        if v_img is not None and q >= 0.3:
            v = v_img * h
            sl = slope * h / w
            self._mem.append((now, v - v_geom, sl, q))
            while len(self._mem) > MEMORY:
                self._mem.popleft()
            rel = np.array([m[1] for m in self._mem])
            # median of the recent measurements, but never lag behind a boundary that is coming DOWN the picture
            # fast (a wall the car drives towards): take the newest when it is lower than the median.
            v_s = v_geom + float(np.median(rel))
            v_out = max(v_s, v) if len(rel) >= 3 else v
            if calibrated and q < 0.6:
                # a ragged, low-confidence picture limit tends to sit too high; with a trusted geometry nothing
                # above the horizon is floor
                v_out = max(v_out, min(v_geom, h - 1.0))
            self._open_since = None
            out = FloorLimit(float(np.clip(v_out, 0.0, h - 1.0)), float(sl), float(q), "image", v_geom, v, w)
        elif self._mem and (open_frac < 0.75 or self._open_since is None or now - self._open_since < OPEN_HOLD_S):
            if open_frac >= 0.75 and self._open_since is None:
                self._open_since = now                   # looks like open floor: believed only if it lasts
            # nothing clear this frame (blur, glare) but a boundary was seen a moment ago: it moved with the head
            rel = np.array([m[1] for m in self._mem])
            sl = float(np.median([m[2] for m in self._mem]))
            v = v_geom + float(np.median(rel))
            out = FloorLimit(float(np.clip(v, 0.0, h - 1.0)), sl, 0.3, "memory", v_geom, None, w)
        else:
            if open_frac >= 0.75:
                self._mem.clear()
            self._open_since = None
            geom_ok = 0.0 <= v_geom < h
            if geom_ok and (calibrated or open_frac < 0.75):
                # the geometry says the top of the picture is above the horizon, and the picture does not deny it
                out = FloorLimit(v_geom, 0.0, 0.5 if calibrated else 0.25, "geometry", v_geom, None, w)
            else:
                # most strips look like floor right up to the top: the horizon is above the picture (or the
                # geometry is wrong): do not cut anything off
                out = FloorLimit(max(min(v_geom, 0.0), 0.0), 0.0, 0.3 * open_frac, "open floor", v_geom, None, w)
        self.last = out
        return out

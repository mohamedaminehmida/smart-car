"""Camera calibration from the tape itself ([G], round 4, November 2026).

Why: on the real car the saved geometry was wrong by 2-3x (calibrated once at another head pose with two strips and
a ruler), the tape detector then measured an "11-19 cm wide" band for the 5 cm tape and rejected it. The strongest
thing the car always has in front of it is the TAPE: a straight band of KNOWN WIDTH on the floor.

What one picture of a straight tape gives (pinhole camera, focal length f in pixels, lens height H, pitch p):
  * the two edges are parallel on the floor, so in the picture they meet at a vanishing point ON THE HORIZON:
        row of the horizon  v_h = cy - f tan(p)            -> the pitch
        column              u_h = cx + f tan(yaw) / cos(p)  -> where the camera looks relative to the tape
  * the band gets narrower towards the horizon: its width in pixels on row v is
        w(v) = W cos(p) / H * (v - v_h)                     -> the lens height H (W = real tape width)
  * the slant of the band's centre line                     -> how far the tape is to the left / right of the lens
So one view gives pitch, height, yaw and the tape's lateral position - if f is known. Moving the head (known servo
angles) gives many views of the SAME tape: a least-squares fit over all of them then also finds the servo gains
(sign and scale), the camera's roll on its bracket, and (weakly, helped by a prior, a ruler measurement or a printed
chessboard lying on the floor) the focal length. That fit is solve_chain().

This module is pure measurement and mathematics (no car, no threads):
  measure_band(frame)        the straight part of a bright band in a picture: two edge lines, sub-pixel
  solve_chain(views, ...)    least squares over the head chain (car/camera_pose.py) with priors
  solve_single(band, ...)    what ONE view gives (pitch, height, yaw, tape position): used on recorded videos and
                             by the self-check while driving
  find_board(frame)          the printed chessboard (tools/calib_target.py), optional extra for the fit
  band_width_m(cam, band)    the band's real width according to a camera model (the self-check's measurement)
Costs (dev container; the Pi is ~3x slower): measure_band ~1.5 ms, solve_chain 0.1-0.4 s (run in a worker thread).
"""
import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .camera_pose import camera_at

BAND_PROC_W = 320            # the band is measured on a small grey picture (sub-pixel edges make up for it)
MIN_ROWS = 14                # rows (small picture) of straight band needed
BOARD_INNER = (7, 4)         # inner corners of the printed chessboard (8 x 5 squares), see tools/calib_target.py
BOARD_SQUARE_MM = 30.0


# ------------------------------------------------------------------------------------------------ the band in a picture
@dataclass
class Band:
    """The straight part of the tape in one picture. Edges are image lines u = a + b * v (full-frame pixels)."""
    left: tuple
    right: tuple
    v0: float                    # top row of the straight part
    v1: float                    # bottom row
    n: int = 0                   # rows used
    rms: float = 0.0             # straightness: rms distance of the edge points to the lines (full-frame pixels)
    contrast: float = 0.0        # tape brightness minus floor brightness (0-255)
    size: tuple = (640, 480)
    frac: float = 1.0            # share of the blob's rows that are straight (1 = a straight tape, less = a bend)
    sharp: float = 0.0           # [C] edge sharpness: brightness step across one pixel / contrast (soft reflection < 0.2)
    mode: str = "strict"         # [C] "strict" (round 4) or "robust" (traced rows, tolerance relative to the width)
    score: float = 0.0           # [C2] how tape-like the band looked in its picture (measure_bands ranks by it)

    def edges(self, v):
        return self.left[0] + self.left[1] * v, self.right[0] + self.right[1] * v

    def width_px(self, v):
        l, r = self.edges(v)
        return r - l

    def centre(self, v):
        l, r = self.edges(v)
        return 0.5 * (l + r)

    def vanishing(self):
        """(u, v) where the two edges meet (the tape's vanishing point), or None when they are parallel."""
        db = self.right[1] - self.left[1]
        if abs(db) < 1e-9:
            return None
        v = -(self.right[0] - self.left[0]) / db
        return self.left[0] + self.left[1] * v, v

    def as_dict(self):
        vp = self.vanishing()
        # (6 decimals: tools/calib_replay.py re-solves logged bands and must find the same numbers)
        return {"left": [round(float(x), 6) for x in self.left], "right": [round(float(x), 6) for x in self.right],
                "v0": round(float(self.v0), 3), "v1": round(float(self.v1), 3), "n": int(self.n),
                "rms": round(float(self.rms), 2), "frac": round(float(self.frac), 2),
                "vp": None if vp is None else [round(float(vp[0]), 1), round(float(vp[1]), 1)],
                "contrast": round(float(self.contrast), 1), "size": [int(self.size[0]), int(self.size[1])],
                "sharp": round(float(self.sharp), 3), "mode": self.mode, "score": round(float(self.score), 3)}

    @staticmethod
    def from_dict(d):
        """[C] The inverse of as_dict() (calibration logs, tools/calib_replay.py)."""
        return Band(tuple(d["left"]), tuple(d["right"]), float(d["v0"]), float(d["v1"]), int(d.get("n", 0)),
                    float(d.get("rms", 0.0)), float(d.get("contrast", 0.0)), tuple(d.get("size", (640, 480))),
                    float(d.get("frac", 1.0)), float(d.get("sharp", 0.0)), str(d.get("mode", "strict")),
                    float(d.get("score", 0.0)))

    def same_as(self, other):
        """[C2] Do the two bands describe the same stripe of the picture (centre within 0.3 band widths and the
        same width within 25 % on a common row)?"""
        v = min(self.v1, other.v1)
        wa, wb = self.width_px(v), other.width_px(v)
        if wa <= 0 or wb <= 0:
            return False
        return abs(self.centre(v) - other.centre(v)) <= 0.3 * max(wa, wb) and 0.8 <= wa / wb <= 1.25


def _crossings(g, rows, cols, mid, rising):
    """Sub-pixel columns where the brightness of each row crosses its `mid` level near column cols[k] (the mask's
    edge), by linear interpolation between the two pixels around the crossing. Vectorised over the rows.
    rising: dark -> bright when going right (the band's left edge)."""
    W = g.shape[1]
    offs = np.arange(-3, 4)
    c = np.clip(cols[:, None] + offs[None, :], 0, W - 2)                    # (n, 7) candidate left pixels
    a, b = g[rows[:, None], c], g[rows[:, None], c + 1]
    m = mid[:, None]
    hit = (a < m) & (b >= m) if rising else (a >= m) & (b < m)
    # the crossing nearest to the mask's edge (offset 0)
    cost = np.where(hit, np.abs(offs)[None, :], 99)
    k = np.argmin(cost, 1)
    idx = np.arange(len(rows))
    ok = hit[idx, k]
    aa, bb, cc = a[idx, k], b[idx, k], c[idx, k]
    den = np.where(np.abs(bb - aa) < 1e-6, 1.0, bb - aa)
    x = cc + np.clip((mid - aa) / den, 0.0, 1.0)
    return np.where(ok, x, cols + 0.5), ok, np.abs(bb - aa)       # [C] (the step: how sharp the edge is)


def _line(v, u):
    """Least-squares line u = a + b v: (a, b)."""
    vm, um = v.mean(), u.mean()
    dv = v - vm
    den = float(dv @ dv)
    b = float(dv @ (u - um)) / den if den > 1e-9 else 0.0
    return um - b * vm, b


def _fit_pair(v, ul, ur, tol, rng):
    """Two straight lines u = a + b v through the left and right edge points with ONE common set of rows
    (RANSAC, then least squares on the longest run of consistent rows). Returns (left, right, rows_mask) or None.
    tol: pixels, or [C] one tolerance per row (robust mode: a share of the band's width on that row)."""
    n = len(v)
    if n < MIN_ROWS:
        return None
    tol = np.broadcast_to(np.asarray(tol, float), (n,))
    # RANSAC, all 30 hypotheses at once (one (30, n) array instead of a Python loop: 4x cheaper on the Pi)
    pairs = rng.integers(0, n, (30, 2))
    i, j = pairs[:, 0], pairs[:, 1]
    dv = v[i] - v[j]
    keep = np.abs(dv) >= 6
    if not keep.any():
        return None
    i, j, dv = i[keep], j[keep], dv[keep]
    bl = ((ul[i] - ul[j]) / dv)[:, None]
    br = ((ur[i] - ur[j]) / dv)[:, None]
    d = v[None, :] - v[i][:, None]
    oks = (np.abs(ul[i][:, None] + bl * d - ul[None, :]) < tol) & (np.abs(ur[i][:, None] + br * d - ur[None, :]) < tol)
    counts = oks.sum(1)
    h = int(np.argmax(counts))                  # (the first of equal counts, as the loop did)
    if counts[h] < MIN_ROWS:
        return None
    ok = oks[h]
    for _ in range(3):
        L, R = _line(v[ok], ul[ok]), _line(v[ok], ur[ok])
        ok2 = (np.abs(L[0] + L[1] * v - ul) < tol) & (np.abs(R[0] + R[1] * v - ur) < tol)
        # longest run of consistent rows (holes of up to 4 rows allowed: a wrinkle, a mark on the tape)
        idx = np.nonzero(ok2)[0]
        if len(idx) < MIN_ROWS:
            return None
        cut = np.nonzero(np.diff(v[idx]) > 5)[0]
        starts, ends = np.r_[0, cut + 1], np.r_[cut, len(idx) - 1]
        k = int(np.argmax(v[idx[ends]] - v[idx[starts]]))
        run = np.zeros(n, bool)
        run[idx[starts[k]:ends[k] + 1]] = True
        if run.sum() < MIN_ROWS:
            return None
        if np.array_equal(run, ok):
            break
        ok = run
    return _line(v[ok], ul[ok]), _line(v[ok], ur[ok]), ok


ROBUST_REL_TOL = 0.05       # [C] robust mode: edge tolerance = this share of the band's width on the row
SOFT_EDGE = 0.2             # [C] edge sharpness below this: a soft (blurred) bright band, typically a reflection


def _trace_runs(M, seed_run):
    """[C] Follow ONE bright run of a blob from its bottom row upwards (robust mode).

    A wrinkled tape has crease lines (darker / brighter) that cut holes in its rows, and a reflection lying beside
    it can merge with it into one blob further away. Instead of rejecting every row that is not one solid run, each
    row keeps the run that overlaps the run below it; a run that suddenly gets much wider than the one below (the
    band merged with something) is not used, and the tracing goes on with the last good run.
    M: the blob's mask (h, w); seed_run: (row, left, right) of the starting run. Returns (left, right) per row
    (-1 where no run was kept)."""
    h, w = M.shape
    pad = np.zeros((h, w + 2), np.int8)
    pad[:, 1:-1] = M
    d = np.diff(pad, axis=1)
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1)
    bounds = np.searchsorted(rs, np.arange(h + 1))
    L, R = np.full(h, -1), np.full(h, -1)
    y0, pl, pr = seed_run
    L[y0], R[y0] = pl, pr
    widths = [pr - pl + 1]
    miss = 0
    for y in range(y0 - 1, -1, -1):
        a, b = bounds[y], bounds[y + 1]
        st, en = cs[a:b], ce[a:b] - 1
        ov = np.minimum(en, pr + 2) - np.maximum(st, pl - 2)
        hit = np.nonzero(ov >= 1)[0]
        if len(hit) == 0:
            miss += 1
            if miss > 6:
                break
            continue
        # the runs overlapping the band below, joined across small holes (crease lines cut a row into pieces)
        ref_w = float(np.median(widths[-6:]))
        k0 = k1 = int(hit[np.argmax(ov[hit])])
        while k0 > 0 and st[k0] - en[k0 - 1] - 1 <= max(3.0, 0.3 * ref_w) and st[k0 - 1] >= pl - 0.5 * ref_w:
            k0 -= 1
        while k1 < len(st) - 1 and st[k1 + 1] - en[k1] - 1 <= max(3.0, 0.3 * ref_w) and en[k1 + 1] <= pr + 0.5 * ref_w:
            k1 += 1
        nl, nr = int(st[k0]), int(en[k1])
        if nr - nl + 1 > 1.35 * ref_w + 3:
            miss += 1                       # merged with something beside it: keep following the last good run
            if miss > 12:
                break
            continue
        L[y], R[y], pl, pr, miss = nl, nr, nl, nr, 0
        widths.append(nr - nl + 1)
    return L, R


def _seed_runs(M, n_max=3):
    """[C] Up to n_max starting runs (row, left, right) of a blob: the widest runs among its lowest rows, pieces of
    one row separated by a small hole (a crease line) joined into one run."""
    h = M.shape[0]
    found = []
    for y in range(h - 1, max(-1, h - 12), -1):
        row = np.r_[0, M[y].astype(np.int8), 0]
        d = np.diff(row)
        st, en = list(np.nonzero(d == 1)[0]), list(np.nonzero(d == -1)[0] - 1)
        k = 0
        while k < len(st) - 1:
            if st[k + 1] - en[k] - 1 <= max(3, 0.3 * (en[k] - st[k] + 1)):
                en[k] = en.pop(k + 1)
                st.pop(k + 1)
            else:
                k += 1
        found += [(y, int(a), int(b)) for a, b in zip(st, en) if b - a + 1 >= 4]
    found.sort(key=lambda o: -(o[2] - o[1]))
    out = []
    for o in found:
        if not any(abs(o[1] - p[1]) < 6 and abs(o[2] - p[2]) < 6 for p in out) \
                and not any(o[1] >= p[1] - 2 and o[2] <= p[2] + 2 for p in out):
            out.append(o)
        if len(out) >= n_max:
            break
    return out


def _band_rows(g, rr, la, rb, min_contrast, rng, hs, W0, H0, s, n_rows, robust):
    """The band from candidate rows (rr: small-picture rows; la, rb: the blob's left / right column per row):
    floor / tape levels, sub-pixel edges, two straight lines. Returns (score, Band) or None."""
    # brightness of the tape (inside the blob's row) and of the floor just outside it, per row
    cs = np.concatenate([np.zeros((len(rr), 1), np.float32), np.cumsum(g[rr], 1)], 1)
    n_in = np.maximum(rb - la - 1, 1)
    tape_lvl = (cs[np.arange(len(rr)), rb] - cs[np.arange(len(rr)), la + 1]) / n_in
    lo0, lo1 = np.maximum(la - 7, 0), np.maximum(la - 2, 1)
    hi0, hi1 = np.minimum(rb + 3, BAND_PROC_W - 1), np.minimum(rb + 8, BAND_PROC_W)
    ar = np.arange(len(rr))
    n_out = np.maximum((lo1 - lo0) + (hi1 - hi0), 1)
    floor_lvl = ((cs[ar, lo1] - cs[ar, lo0]) + (cs[ar, hi1] - cs[ar, hi0])) / n_out
    good = tape_lvl - floor_lvl >= min_contrast
    if good.sum() < MIN_ROWS:
        return None
    rr, la, rb, tape_lvl, floor_lvl = rr[good], la[good], rb[good], tape_lvl[good], floor_lvl[good]
    mid = 0.5 * (tape_lvl + floor_lvl)
    ul, ok_l, st_l = _crossings(g, rr, la - 1, mid, True)
    ur, ok_r, st_r = _crossings(g, rr, rb, mid, False)
    both = ok_l & ok_r
    if both.sum() < MIN_ROWS:
        return None
    vv, ul, ur = rr[both].astype(float), ul[both], ur[both]
    cons = (tape_lvl - floor_lvl)[both]
    tol = np.maximum(1.2, ROBUST_REL_TOL * (ur - ul)) if robust else 1.2
    fit = _fit_pair(vv, ul, ur, tol, rng)
    if fit is None:
        return None
    L, R, used = fit
    v_top, v_bot = float(vv[used].min()), float(vv[used].max())
    wt, wb = (R[0] + R[1] * v_top) - (L[0] + L[1] * v_top), (R[0] + R[1] * v_bot) - (L[0] + L[1] * v_bot)
    if min(wt, wb) < 3.0 or v_bot - v_top < 0.08 * hs:
        return None
    res = np.r_[L[0] + L[1] * vv[used] - ul[used], R[0] + R[1] * vv[used] - ur[used]]
    rms = float(np.sqrt(np.mean(res ** 2)))
    sharp = float(np.median(np.r_[st_l[both][used], st_r[both][used]] / np.maximum(np.r_[cons, cons][np.r_[used, used]], 1.0)))
    score = (v_bot - v_top) * min(1.0, 0.5 * (wt + wb) / 12.0) / (1.0 + rms)
    score *= floor_shape(wt, wb, R[1] - L[1])
    if robust:
        # a soft-edged band is most likely a reflection on the glossy floor: the real tape has crisp edges
        score *= min(1.0, sharp / (1.5 * SOFT_EDGE)) ** 2
    # small picture -> full-frame pixel coordinates (pixel centres: x_full = s (x_small + 0.5) - 0.5)
    conv = lambda ab: (s * (ab[0] - 0.5 * ab[1] + 0.5) + 0.5 * ab[1] - 0.5, ab[1])  # noqa: E731
    return score, Band(conv(L), conv(R), s * (v_top + 0.5) - 0.5, s * (v_bot + 0.5) - 0.5, int(used.sum()), rms * s,
                       float(np.median(cons[used])), (W0, H0), float(used.sum()) / max(1, n_rows), sharp,
                       "robust" if robust else "strict", float(score))


HORIZON_MAX = 6.0           # [C2] a floor band's edges meet at most this many picture widths above its top


def floor_shape(w_top, w_bot, slope_diff, width=BAND_PROC_W):
    """[C2] 1 for a band that can lie FLAT ON THE FLOOR, down to 0.08 for one that cannot.

    Two parallel lines on the floor meet on the horizon, ABOVE the band: the band always gets narrower upwards (its
    width in pixels is proportional to the distance below the horizon). A window on the wall has vertical, parallel
    sides (same width on every row) and the mirror image of a window or a door in the glossy floor gets WIDER
    upwards (its sides meet below the picture): on the simulated glossy floor these were measured instead of the
    tape whenever the head looked up a little (round 5b), and they fooled the whole-head fit.
    w_top, w_bot: the band's width (pixels) at its top / bottom row; slope_diff: d(width)/d(row)."""
    if slope_diff <= 1e-6 or w_bot <= w_top:
        return 0.08
    d = w_top / slope_diff                        # rows from the band's top up to where the edges meet
    lim = HORIZON_MAX * width
    return 1.0 if d <= lim else max(0.08, lim / d)


def measure_band(frame, min_contrast=14.0, seed=0, max_blobs=4, robust=False):
    """The straight part of the tape in a picture, or None.

    A bright blob on a darker floor whose left and right borders are two straight lines over many rows (the tape
    may bend further away: only the straight part is kept; rows where the blob touches the picture's side are not
    used). Brightness thresholds are relative to the floor (the picture's median). Edges are located to a fraction
    of a pixel where the brightness crosses the middle between floor and tape.

    [C] robust=True (calibration retries, pre-check, self-test; round 5): for the real, wrinkled 3 cm tape on a
    glossy floor. Rows are TRACED from the bottom (crease lines cutting a row into pieces, a reflection merging with
    the tape far away: see _trace_runs), the edge tolerance grows with the band's width (a wrinkled edge wanders by
    a share of the tape's width, ROBUST_REL_TOL), and soft-edged bands (reflections) score lower. The default stays
    the round-4 measurement (the driving self-check and the tests of round 4 rely on it).

    [C2] Bands that cannot lie flat on the floor (a window: parallel sides; a mirror image in the glossy floor:
    wider upwards) score 12x lower (floor_shape), and the floor level ignores a bright wall at the top."""
    return _measure(frame, min_contrast, seed, max_blobs, robust, all_thresholds=False)[0]


def measure_bands(frame, min_contrast=14.0, seed=0, max_blobs=4, robust=True, max_n=5):
    """[C2] Every distinct straight band of the picture (best score first, at most max_n), each with its `score`.

    measure_band() keeps the best-scoring band of the WHOLE picture: on a glossy floor that may be a reflection or a
    window while the tape is the second best. The whole-head calibration keeps all of them and chooses, view by view,
    the one that agrees with the tape seen from the other head poses (calib_solve.select_tape)."""
    return _measure(frame, min_contrast, seed, max_blobs, robust, all_thresholds=True)[1][:max_n]


def measure_band_and_bands(frame, min_contrast=14.0, seed=0, max_blobs=4, robust=True, max_n=5):
    """[C2] (measure_band(frame, robust=...), measure_bands(frame, robust=...)) in one pass: the same numbers as
    the two calls, at the cost of the second one only (the calibration measures both on every frame)."""
    early, out = _measure(frame, min_contrast, seed, max_blobs, robust, all_thresholds=True)
    return early, out[:max_n]


def _floor_level(g8):
    """The floor's brightness: the picture's median, or the median of its lower half when that is darker (a bright
    wall or window filling the top of the picture is not the floor; the tape is a small part of either)."""
    h = g8.shape[0]
    return min(float(np.median(g8[::3, ::3])), float(np.median(g8[h // 2::3, ::3])))


def _measure(frame, min_contrast, seed, max_blobs, robust, all_thresholds):
    """(the band measure_band returns, [every distinct band, best first])."""
    H0, W0 = frame.shape[:2]
    s = W0 / float(BAND_PROC_W)
    hs = max(8, int(round(H0 / s)))
    small = cv2.resize(frame, (BAND_PROC_W, hs), interpolation=cv2.INTER_AREA)
    g8 = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    g8 = cv2.GaussianBlur(g8, (3, 3), 0)
    g = g8.astype(np.float32)
    floor = _floor_level(g8)
    otsu, _ = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rng = np.random.default_rng(seed)
    best = early = None
    found = []
    tried = set()
    for thr in (max(float(otsu), floor + min_contrast), floor + min_contrast, floor + 2.5 * min_contrast):
        thr = round(min(thr, 250.0))
        if thr in tried:
            continue
        tried.add(thr)
        mask = (g > thr).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        order = [i for i in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:max_blobs] + 1
                 if stats[i, cv2.CC_STAT_AREA] >= 0.004 * mask.size and stats[i, cv2.CC_STAT_HEIGHT] >= MIN_ROWS]
        for i in order:
            x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                      cv2.CC_STAT_HEIGHT))
            M = lab[y:y + h, x:x + w] == i
            rows = y + np.arange(h)
            cands = []
            if robust:
                for seed_run in _seed_runs(M):
                    l, r = _trace_runs(M, seed_run)
                    l, r = x + l, x + r
                    ok = (l >= x) & (r - l + 1 >= 4) & (l >= 2) & (r <= BAND_PROC_W - 3) & (rows >= 1) & (rows <= hs - 2)
                    cands.append((l, r, ok))
            else:
                l = x + np.argmax(M, 1)
                r = x + w - 1 - np.argmax(M[:, ::-1], 1)
                cnt = M.sum(1)
                ok = (cnt >= 4) & (cnt >= 0.85 * (r - l + 1)) & (l >= 2) & (r <= BAND_PROC_W - 3) \
                    & (rows >= 1) & (rows <= hs - 2)
                cands.append((l, r, ok))
            for l, r, ok in cands:
                if ok.sum() < MIN_ROWS:
                    continue
                kk = np.nonzero(ok)[0]
                got = _band_rows(g, rows[kk], l[kk].astype(int), r[kk].astype(int), min_contrast, rng, hs, W0, H0, s,
                                 int(ok.sum()), robust)
                if got is None:
                    continue
                found.append(got[1])
                if best is None or got[0] > best[0]:
                    best = got
        if early is None and best is not None and best[1].n >= 3 * MIN_ROWS:
            early = best                # a long clean band at the first threshold: no need to try the others
            if not all_thresholds:
                break
    # distinct bands, best first (the same stripe found at several thresholds / from several seeds: the best one)
    out = []
    for b in sorted(found, key=lambda b: -b.score):
        if not any(b.same_as(o) for o in out):
            out.append(b)
    early = early or best
    return (None if early is None else early[1]), out


def median_band(bands):
    """Median of several measurements of the same view (frames taken while the head stood still)."""
    bands = [b for b in bands if b is not None]
    if not bands:
        return None
    if len(bands) == 1:
        return bands[0]
    med = lambda f: float(np.median([f(b) for b in bands]))  # noqa: E731
    return Band((med(lambda b: b.left[0]), med(lambda b: b.left[1])), (med(lambda b: b.right[0]), med(lambda b: b.right[1])),
                max(b.v0 for b in bands), min(b.v1 for b in bands), int(np.median([b.n for b in bands])),
                med(lambda b: b.rms), med(lambda b: b.contrast), bands[0].size, med(lambda b: b.frac),
                med(lambda b: b.sharp), bands[0].mode)


def band_width_m(cam, band, rows=5, near=1.0):
    """Real width (m) of the band according to camera model `cam`: median over a few rows of the perpendicular
    distance between the two edges on the floor. near: share of the band used, from its near (bottom) end.
    None when a row is above the model's horizon (then the model is certainly wrong: the tape lies on the floor)."""
    vs = np.linspace(band.v1 - near * (band.v1 - band.v0), band.v1, rows)
    l, r = band.edges(vs)
    Xl, Zl = cam.pixel_to_ground(l, vs)
    Xr, Zr = cam.pixel_to_ground(r, vs)
    if not (np.all(np.isfinite(Zl)) and np.all(np.isfinite(Zr))):
        return None
    # direction of the tape on the floor from the centre points
    Xc, Zc = 0.5 * (Xl + Xr), 0.5 * (Zl + Zr)
    d = np.array([Xc[0] - Xc[-1], Zc[0] - Zc[-1]])
    n = np.hypot(*d)
    if n < 1e-6:
        return None
    d /= n
    return float(np.median(np.abs((Xr - Xl) * d[1] - (Zr - Zl) * d[0])))


# ------------------------------------------------------------------------------------------------ the printed board
def board_points_m(square_mm=BOARD_SQUARE_MM, inner=BOARD_INNER):
    """Inner-corner positions of the chessboard on the paper (metres; x along the long side, y along the short)."""
    nx, ny = inner
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny))
    P = np.stack([xs.ravel(), ys.ravel()], 1).astype(float) * square_mm / 1000.0
    return P - P.mean(0)


def find_board(frame, inner=BOARD_INNER):
    """Inner corners of the printed chessboard, (N, 2) full-frame pixels in the board's own order, or None."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    # (no FAST_CHECK: it misses a board seen at a grazing angle from 10 cm above the floor)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(g, inner, flags=flags)
    if not ok:
        return None
    corners = cv2.cornerSubPix(g, corners, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01))
    return corners.reshape(-1, 2).astype(float)


# ------------------------------------------------------------------------------------------------ least squares
@dataclass
class View:
    """One picture taken with the head standing still at logical servo angles (pan, tilt)."""
    pan: float
    tilt: float
    band: Optional[Band] = None
    board: Optional[np.ndarray] = None      # (N, 2) chessboard corners, pixels
    size: tuple = (640, 480)
    band_r: Optional[Band] = None           # [C] the same view measured with measure_band(robust=True)
    cands: list = field(default_factory=list)   # [C2] every straight band of the view (measure_bands), best first


@dataclass
class Solution:
    params: dict                    # head-chain keys (cam_...) with the fitted values
    scene: dict                     # {"x0": tape X under the origin (m), "psi": tape heading (deg), "board": ...}
    rms_px: float = 0.0             # fit residual (pixels)
    sigma: dict = field(default_factory=dict)       # 1-sigma uncertainty of each fitted parameter
    n_views: int = 0
    n_res: int = 0
    widths_cm: list = field(default_factory=list)   # tape width measured in each view with the fitted model
    ok: bool = False
    iters: int = 0
    view_rms: list = field(default_factory=list)    # [C] residual (px) of each band view, in the order of `views`
    dropped: list = field(default_factory=list)     # [C] indices (in the caller's list) of views left out as outliers


# Typical numerical steps (also the scale of each parameter) for the Jacobian.
_STEP = {"cam_pitch_deg": 0.02, "cam_roll_deg": 0.02, "cam_mount_yaw_deg": 0.02, "cam_height_cm": 0.01,
         "cam_calib_pan": 0.02, "cam_pan_gain": 2e-4, "cam_tilt_gain": 2e-4, "cam_hfov_deg": 0.02,
         "cam_lens_arm_cm": 0.01, "cam_lens_up_cm": 0.01, "cam_pan_arm_cm": 0.01, "x0": 1e-4, "psi": 0.02,
         "board_x": 1e-4, "board_z": 1e-4, "board_psi": 0.02}
_LIMITS = {"cam_pitch_deg": (-20.0, 89.0), "cam_roll_deg": (-20.0, 20.0), "cam_mount_yaw_deg": (-25.0, 25.0),
           "cam_height_cm": (2.0, 60.0), "cam_calib_pan": (0.0, 180.0), "cam_pan_gain": (-2.0, 2.0),
           "cam_tilt_gain": (-2.0, 2.0), "cam_hfov_deg": (25.0, 130.0), "cam_lens_arm_cm": (0.0, 8.0),
           "cam_lens_up_cm": (-5.0, 8.0), "cam_pan_arm_cm": (-3.0, 5.0)}
CHAIN_DEFAULTS = {"cam_pitch_deg": 20.0, "cam_roll_deg": 0.0, "cam_mount_yaw_deg": 0.0, "cam_height_cm": 12.0,
                  "cam_calib_pan": 90.0, "cam_calib_tilt": 120.0, "cam_pan_gain": -1.0, "cam_tilt_gain": 1.0,
                  "cam_hfov_deg": 66.0, "cam_lens_arm_cm": 2.0, "cam_pan_arm_cm": 0.0, "cam_lens_up_cm": 0.0,
                  "cam_lens_side_cm": 0.0}
# The whole calibration also fits the head's lever arms: the camera is so low (about 9 cm) that 5 mm of arm changes
# what it sees by several pixels, so the views pin them down (simulation: to a fraction of a millimetre) - and a
# wrong assumed arm would be paid with a wrong field of view (5 mm -> 2.5 deg).
FULL_FREE = ("cam_pitch_deg", "cam_roll_deg", "cam_height_cm", "cam_calib_pan", "cam_pan_gain", "cam_tilt_gain",
             "cam_hfov_deg", "cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm")
ARM_SIGMA_CM = 3.0           # how far the fitted arms may wander from the configured ones (soft)
REMOUNT_FREE = ("cam_pitch_deg", "cam_roll_deg", "cam_mount_yaw_deg", "cam_height_cm")


def chain_params(cfg):
    """The head-chain values of a Config (or dict) as a plain dict, defaults for missing keys."""
    out = dict(CHAIN_DEFAULTS)
    for k in out:
        try:
            out[k] = float(cfg[k])
        except (KeyError, TypeError, ValueError):
            pass
    return out


def _band_residuals(cam, band, x0, psi_deg, tape_m):
    """Distances (pixels) of the measured edges' end points to the edges the model predicts (4 numbers)."""
    try:
        HiT = np.linalg.inv(cam.ground_homography()).T
    except np.linalg.LinAlgError:
        return [50.0] * 4
    t = math.tan(math.radians(psi_deg))
    half = 0.5 * tape_m / max(math.cos(math.radians(psi_deg)), 0.2)
    out = []
    for sign, (a, b) in ((-1.0, band.left), (1.0, band.right)):
        l = HiT @ np.array([1.0, -t, -(x0 + sign * half)])          # floor line X = x0 +- half + t Z, in the picture
        n = math.hypot(l[0], l[1])
        if n < 1e-12:
            out += [50.0, 50.0]
            continue
        for v in (band.v0, band.v1):
            out.append(float((l[0] * (a + b * v) + l[1] * v + l[2]) / n))
    return out


def _residuals(P, scene, views, tape_m, board_xy, priors, board_weight=0.35, height_at=None):
    res = []
    if height_at is not None:
        # [C] the ruler: the lens height at the head pose where it was MEASURED (not at the reference pose)
        pan, tilt, cm, sigma = height_at
        res.append((camera_at(P, pan, tilt).height_m * 100.0 - cm) / sigma)
    for vw in views:
        cam = camera_at(P, vw.pan, vw.tilt, *vw.size)
        if vw.band is not None:
            res += _band_residuals(cam, vw.band, scene["x0"], scene["psi"], tape_m)
        if vw.board is not None and board_xy is not None:
            c, s = math.cos(math.radians(scene["board_psi"])), math.sin(math.radians(scene["board_psi"]))
            X = scene["board_x"] + c * board_xy[:, 0] + s * board_xy[:, 1]
            Z = scene["board_z"] - s * board_xy[:, 0] + c * board_xy[:, 1]
            uv = cam.ground_to_pixel(X, Z)
            d = np.clip((uv - vw.board) * board_weight, -60.0, 60.0)
            res += list(np.nan_to_num(d, nan=60.0).ravel())
    for key, (value, sigma) in priors.items():
        if key.startswith("abs:"):                   # prior on the size only (a servo gain: +-1, sign unknown)
            cur = abs(P[key[4:]])
        else:
            cur = P[key] if key in P else scene[key]
        res.append((cur - value) / sigma)
    return np.asarray(res, float)


def _lm(fun, x, steps, lo, hi, iters=40):
    """Small Levenberg-Marquardt with a numerical Jacobian. Returns (x, residuals, J, iterations)."""
    r = fun(x)
    cost = float(r @ r)
    lam = 1e-2
    J = None
    for it in range(iters):
        gain, step = 0.0, np.zeros(len(x))
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            dx = np.zeros(len(x))
            dx[k] = steps[k]
            J[:, k] = (fun(x + dx) - r) / steps[k]
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            x2 = np.clip(x + step, lo, hi)
            r2 = fun(x2)
            c2 = float(r2 @ r2)
            if np.isfinite(c2) and c2 < cost:
                gain = cost - c2
                x, r, cost, lam, improved = x2, r2, c2, max(lam / 4.0, 1e-7), True
                break
            lam *= 5.0
        if not improved or gain < 1e-10 * max(cost, 1e-12) or float(np.max(np.abs(step / steps))) < 0.05:
            return x, r, J, it + 1
    return x, r, J, iters


def _rigid_fit(B, Q):
    """Best rotation + shift (no mirror) taking board points B to floor points Q: (rms error, psi deg, shift)."""
    qc, bc = Q.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - bc).T @ (Q - qc))
    D = np.diag([1.0, float(np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0)])
    Rm = Vt.T @ D @ U.T
    err = float(np.sqrt(np.mean(np.sum(((B - bc) @ Rm.T + qc - Q) ** 2, 1))))
    # our convention: X = bx + c x + s y ; Z = bz - s x + c y  ->  R = [[c, s], [-s, c]]
    return err, math.degrees(math.atan2(Rm[0, 1], Rm[0, 0])), qc - Rm @ bc


def _first_board_guess(P, views, board_xy, inner=BOARD_INNER):
    """Where the board lies on the floor, roughly, and the corners of every view put in ONE order.

    OpenCV may start counting the corners from either end of the board (and its row order is that of the picture,
    not of the floor), so each view's corners are tried in the four possible orders: the two mirrored ones are
    dropped; the other two are put on the floor with the starting model and fitted to the board by a rotation +
    shift, and the one with the same heading as the first view is kept."""
    nx, ny = inner
    ref = None
    for vw in views:
        if vw.board is None:
            continue
        if len(vw.board) != nx * ny:
            vw.board = None
            continue
        cam = camera_at(P, vw.pan, vw.tilt, *vw.size)
        grid = np.asarray(vw.board, float).reshape(ny, nx, 2)
        cands = []
        for g in (grid, grid[::-1], grid[:, ::-1], grid[::-1, ::-1]):
            # seen from above the floor, the board's x (along a row) and y (to the next row) turn the same way
            # in every picture: a mirrored order is recognised without any camera model
            dx, dy = g[0, -1] - g[0, 0], g[-1, 0] - g[0, 0]
            if dx[0] * dy[1] - dx[1] * dy[0] >= 0.0:
                continue
            c = g.reshape(-1, 2)
            X, Z = cam.pixel_to_ground(c[:, 0], c[:, 1])
            if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Z))):
                continue
            err, psi, shift = _rigid_fit(board_xy, np.stack([X, Z], 1))
            cands.append((err, psi, shift, c))
        if not cands:
            vw.board = None
            continue
        if ref is None:
            best = min(cands, key=lambda c: (abs(c[1]) > 90.0, c[0]))       # of the two headings, the one within +-90
            ref = {"board_x": float(best[2][0]), "board_z": float(best[2][1]), "board_psi": float(best[1])}
        else:
            best = min(cands, key=lambda c: abs((c[1] - ref["board_psi"] + 180.0) % 360.0 - 180.0))
            if abs((best[1] - ref["board_psi"] + 180.0) % 360.0 - 180.0) > 60.0:
                vw.board = None
                continue
        vw.board = best[3]
    return ref


def solve_chain(views, start, tape_cm=5.0, free=FULL_FREE, priors=None, free_psi=False, square_mm=BOARD_SQUARE_MM,
                height_at=None):
    """Fit the head chain to the views.

    Fitting the lever arms (FULL_FREE) needs a prior on each (see full_priors()): they are only weakly seen when
    the head moves little.

    views: [View]; start: chain dict (chain_params(cfg)) = the starting values AND the values of everything not in
    `free`; free: chain keys to fit (FULL_FREE for the whole calibration, REMOUNT_FREE after the camera was taken
    off and put back); priors: {key: (value, sigma)} soft knowledge (e.g. the gain is about +-1, the field of
    view about the lens' data-sheet value, a ruler measurement of the lens height) in units of the key;
    free_psi: also fit the tape's heading (otherwise the tape is taken as parallel to the car: that DEFINES
    "straight ahead"). The tape's lateral position is always fitted.
    [C] height_at: (pan, tilt, cm, sigma) a lens height measured with a ruler at that head pose (soft)."""
    views = [v for v in views if v.band is not None or v.board is not None]
    P = dict(CHAIN_DEFAULTS)
    P.update(start)
    tape_m = float(tape_cm) / 100.0
    priors = dict(priors or {})
    scene = {"x0": 0.0, "psi": 0.0}
    names = list(free) + ["x0"] + (["psi"] if free_psi else [])
    board_xy = None
    if any(v.board is not None for v in views):
        board_xy = board_points_m(square_mm)
        guess = _first_board_guess(P, views, board_xy)
        if guess is None:
            for v in views:
                v.board = None
            board_xy = None
        else:
            scene.update(guess)
            names += ["board_x", "board_z", "board_psi"]
    n_band = sum(v.band is not None for v in views)
    if n_band == 0 and board_xy is None:
        return Solution(P, scene)
    # a first guess of the tape's lateral position from the starting model
    if n_band:
        b0 = next(v for v in views if v.band is not None)
        cam = camera_at(P, b0.pan, b0.tilt, *b0.size)
        Xc, Zc = cam.pixel_to_ground(np.array([b0.band.centre(b0.band.v1)]), np.array([b0.band.v1]))
        if np.isfinite(Xc[0]):
            scene["x0"] = float(np.clip(Xc[0], -0.5, 0.5))

    def unpack(x):
        Pk, sc = dict(P), dict(scene)
        for name, val in zip(names, x):
            (Pk if name in Pk else sc)[name] = float(val)
        return Pk, sc

    def fun(x):
        Pk, sc = unpack(x)
        return _residuals(Pk, sc, views, tape_m, board_xy, priors, height_at=height_at)

    x0 = np.array([P[n] if n in P else scene[n] for n in names], float)
    steps = np.array([_STEP[n] for n in names])
    lo = np.array([_LIMITS.get(n, (-1e9, 1e9))[0] for n in names])
    hi = np.array([_LIMITS.get(n, (-1e9, 1e9))[1] for n in names])
    x, r, J, iters = _lm(fun, x0, steps, lo, hi)
    Pk, sc = unpack(x)
    k0 = 1 if height_at is not None else 0
    n_data = len(r) - len(priors) - k0
    data = r[k0:k0 + n_data] if n_data > 0 else r
    rms = float(np.sqrt(np.mean(data ** 2))) if len(data) else 0.0
    sigma = {}
    try:
        dof = max(len(r) - len(x), 1)
        cov = np.linalg.inv(J.T @ J) * max(float(r @ r) / dof, 0.15 ** 2)
        sigma = {n: float(math.sqrt(max(cov[k, k], 0.0))) for k, n in enumerate(names)}
    except np.linalg.LinAlgError:
        pass
    widths, vrms = [], []
    for vw in views:
        if vw.band is not None:
            cam = camera_at(Pk, vw.pan, vw.tilt, *vw.size)
            w = band_width_m(cam, vw.band)
            widths.append(None if w is None else round(w * 100.0, 2))
            rv = np.asarray(_band_residuals(cam, vw.band, sc["x0"], sc["psi"], tape_m))
            vrms.append(round(float(np.sqrt(np.mean(rv ** 2))), 3))
    return Solution({k: Pk[k] for k in CHAIN_DEFAULTS}, sc, rms, sigma, len(views), int(n_data), widths,
                    bool(np.all(np.isfinite(x)) and rms < 3.0), iters, vrms)


def solve_chain_robust(views, start, tape_cm=5.0, free=FULL_FREE, priors=None, free_psi=False,
                       square_mm=BOARD_SQUARE_MM, height_at=None, max_drop=0.3, min_keep=3):
    """[C] solve_chain() that leaves out views which do not agree with the others (round 5).

    On the real floor one view in a sweep may have measured a reflection, the end of the tape or a bend instead of
    the straight tape: least squares then bends every parameter to half-fit it (the first real-like simulation: a
    reflection beside the tape in a few views gave a roll of 20 deg and a field of view of 124 deg). After a fit, the
    view whose edges are furthest from the model is dropped when it is far worse than the others (more than 4x the
    median residual and more than 2 px), and the fit is done again from there - at most `max_drop` of the band views,
    keeping at least `min_keep`. Solution.dropped lists the indices (in `views`) that were left out."""
    idx = [i for i, v in enumerate(views) if v.band is not None or v.board is not None]
    sol = solve_chain([views[i] for i in idx], start, tape_cm, free, priors, free_psi, square_mm, height_at)
    dropped = []
    n_band = sum(views[i].band is not None for i in idx)
    for _ in range(max(0, int(max_drop * n_band))):
        keep = [i for i in idx if i not in dropped]
        band_idx = [i for i in keep if views[i].band is not None]
        if len(sol.view_rms) != len(band_idx) or len(band_idx) - 1 < min_keep:
            break
        vr = np.asarray(sol.view_rms, float)
        k = int(np.argmax(vr))
        if vr[k] <= max(2.0, 4.0 * float(np.median(vr))):
            break
        dropped.append(band_idx[k])
        keep = [i for i in keep if i != band_idx[k]]
        sol = solve_chain([views[i] for i in keep], dict(start, **sol.params), tape_cm, free, priors, free_psi,
                          square_mm, height_at)
    sol.dropped = sorted(dropped)
    return sol


def full_priors(start, ruler_cm=None):
    """Soft knowledge for the whole calibration: servo gains about 1 in size (either sign: the fit finds the
    direction), field of view about the configured one (wide: the sensor mode may crop), arms about the configured
    ones, optional ruler height. Soft enough that ~15 good views overrule all of it."""
    pri = {"abs:cam_pan_gain": (1.0, 0.15), "abs:cam_tilt_gain": (1.0, 0.15),
           "cam_hfov_deg": (start["cam_hfov_deg"], 15.0)}
    for k in ("cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm"):
        pri[k] = (start[k], ARM_SIGMA_CM)
    if ruler_cm:
        pri["cam_height_cm"] = (float(ruler_cm), 0.4)
    return pri


def solve_single(band, start, tape_cm=5.0, pan=None, tilt=None):
    """What ONE view of a straight tape gives, with the field of view, the roll and the servo model of `start`:
    the pitch, the lens height, and where the tape is (lateral position x0 in m, heading psi in deg relative to
    the car's axis as the model sees it). Returns a Solution (params: pitch and height at the reference pose)."""
    P = dict(CHAIN_DEFAULTS)
    P.update(start)
    pan = P["cam_calib_pan"] if pan is None else pan
    tilt = P["cam_calib_tilt"] if tilt is None else tilt
    vw = View(pan, tilt, band, size=band.size)
    best = None
    for pitch0 in (P["cam_pitch_deg"], 15.0, 35.0, 55.0):          # the fit has one basin; several starts for safety
        sol = solve_chain([vw], dict(P, cam_pitch_deg=pitch0), tape_cm, free=("cam_pitch_deg", "cam_height_cm"),
                          free_psi=True)
        if best is None or sol.rms_px < best.rms_px:
            best = sol
        if best.rms_px < 0.05:
            break
    return best


def quality_score(sol, tape_cm, n_wanted=9):
    """0..100: how much to trust a fit. 100 = many views, sub-pixel residual, the tape's width right in every view."""
    if sol is None or not sol.ok or sol.n_views == 0:
        return 0
    q_rms = 1.0 / (1.0 + (sol.rms_px / 1.2) ** 2)
    ws = [w for w in sol.widths_cm if w is not None]
    spread = (max(abs(w - tape_cm) for w in ws) / tape_cm) if ws else 0.5
    q_w = 1.0 / (1.0 + (spread / 0.08) ** 2)
    q_n = min(1.0, sol.n_views / float(n_wanted)) ** 0.5
    return int(round(100.0 * q_rms * q_w * q_n))

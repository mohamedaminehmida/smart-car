"""
Tape detector for REAL floors: finds the masking tape and rejects floor reflections.

Written by Aymen KHECHINE (group 7, pillar 1 "perception"), November 2026 version, integrated into the console.
Changes made when integrating: relative imports, and `meas.loc` / `meas.img` are kept for the live views.

Additions (late November 2026):
  * every candidate also gets colour, texture and real-width features (Candidate.feats), so a classifier can be
    TRAINED on our own floor (car/tape_model.py, tools/tape_label.py, tools/tape_train.py); when a trained model
    is given, its opinion is blended into the score (TapeConfig.model, model_weight);
  * a colour memory of the tape being followed (relative to the floor) penalises blobs of another colour;
  * the centre line is now TRACED along the tape on the floor, step by step (_trace_path), instead of one point
    per band of image rows: a sharp corner is followed round, short gaps in the tape (worn or missing pieces,
    up to gap_max_m) are jumped when another piece of tape lies straight ahead, and the result says whether the
    line really ends inside the view (end_in_view) or just leaves the picture.

Round 4 ([P], 18 Nov 2026, after the first runs of the real car: silver wrinkled duct tape, 9 cm camera, glossy
grey-green floor, window reflections, motion blur, a calibration wrong by 2-3x):
  * the floor limit is no longer "the geometric horizon": Perception gives the detector an estimated limit line
    (car/floor_model.py) and everything above it is ignored; a blob that hugs that line is suspect;
  * new cues per candidate: `step` (is it really brighter than what surrounds it? a slice cut out of a wide soft
    glow is not), `flat` (flat-top brightness profile = an object with a border; a reflection is a soft bump),
    `burnt` (really saturated pixels; the silver tape is bright and colourless but not burnt, so the old glare
    penalty no longer hits it when its profile is flat), `low` (how far down the floor part of the picture it
    reaches) and `ground_motion` (car/ground_motion.py: does it move like the floor when the car moves?);
  * the edge sharpness is judged against the blur of the whole frame (`meas.blur`, motion blur at speed);
  * "a line that starts at the top of the picture" (not connected to the car's end of the floor) is only a
    hypothesis: it is reported in `meas.alternatives`, not followed, unless it continues the line of the last frames;
  * `meas.alternatives` (other plausible lines, car frame) and `meas.evidence` (why the chosen one was accepted)
    for the tracking layer; the metric width is evidence, not a veto (perception.py).

Round 4 ([P2], 18 Nov 2026), retuned for the CORRECT geometry (the smart calibration: 34 deg down, not 23): with it
the curved tape was lost as "a line that starts at the top" (perspective -1) and slivers of the tape as "a 1 cm band":
  * the perspective cue is one-sided (_perspective): thinner far away = floor-like, by however much;
  * the width is measured ACROSS the traced tape on the floor, on the bright band, not on rows of the selected
    pixels (_cross_width); a band that runs out of the picture is only a lower bound (`width_partial`);
  * sharp vertices of the same tape (a 120 deg zigzag) are traced through instead of ending there (_vertex_exit).

Round 5b ([P3], 18-19 Nov 2026): the Pi saw the line ~6 times a second (the detector took 41 ms per frame on the dev
container, the Pi is ~3x slower). Per stage timings in `self.ms` (tools/bench_cpu.py). Faster, same answers:
  * only the floor rows are processed (region of interest below the floor limit, `_roi_row`);
  * the floor level from one histogram per block instead of 48 sorts, the thickness profile with np.partition, the
    row-by-row trace on lists of runs, the tracing walk on a grid of its floor points, the projections of one frame
    with a cached rotation (`_FrameCamera`), the cuts of the width measurement in one projection;
  * Param vision_fast (default on; off = the full path, to compare): while the line is followed without doubt only
    the blobs near it are analysed (`_search_window`, a full search at least every FULL_EVERY frames), the image
    quality is measured on the full searches.
And more robust: the floor level is reflection-proof (Param tape_floor_jump, `_floor_level`): a tape running between
two window reflections is no longer lost.

Why a new detector? Measured on real videos of the track:
  * the tape is not white but grey-beige (brightness ~150-170 / 255),
  * the floor is dark (60-110) but glossy: reflections of windows, chairs and table legs are
    often BRIGHTER than the tape (up to 255 in the sun).
So "the brightest thing" is the wrong rule. The tape differs from a reflection by its SHAPE:

  1. Sharp edges: tape is a physical object with a crisp border; a reflection on a satin
     floor is blurred. Score = edge gradient / contrast (1 / width of the edge).
  2. Perspective: the tape lies ON the floor, so its width in the image shrinks steadily
     towards the horizon (width proportional to the distance to the horizon row).
     A reflection of a vertical object is a vertical streak of roughly constant width.
  3. Glare: burnt-out, colourless pixels belong to reflections (the tape is never 255).
  4. Position: the tape the car follows starts near the bottom of the image.
  5. Elongation and continuity with the previous frame.

Candidates are found as "brighter than the local floor" with a background estimated over
half of the image width (so even the wide tape right in front of the camera stands out),
only below the horizon. Each candidate gets a score from the cues above; the best one is
the tape.

Outputs the same values as LineDetector (offset_cm, angle_deg ... from the camera geometry)
plus image-only values (usable without calibration): image_angle_deg, image_offset.
"""

import math
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .cpu_timing import Laps
from .geometry import CameraModel
from .image_quality import measure as measure_quality
from .line_detector import LineMeasurement
from .preprocess import glare_map, gray_world


@dataclass
class TapeConfig:
    proc_height: int = 360            # processing resolution (rows)
    contrast_min: int = 22            # brighter than the local floor by at least this (0-255)
    s_max: int = 110                  # tape is not strongly coloured
    min_area_frac: float = 0.0015
    horizon: Optional[float] = None   # horizon row as a fraction of the height (None: camera model)
    horizon_margin: float = 0.03      # ignore what is above horizon + margin
    min_score: float = 0.9
    white_balance: bool = True
    z_ref: float = 0.30
    tape_width_m: float = 0.05        # real width of your tape (masking tape: ~5 cm)
    auto_height: bool = False         # estimate the camera height from the tape width
                                      # (for uncalibrated videos; floor distances scale with it)
    # --- tracing along the tape, gaps -------------------------------------------------------
    trace: bool = True                # follow the tape step by step on the floor (corners, gaps)
    gap_max_m: float = 0.20           # longest hole in the tape that is jumped
    gap_min_score: float = -1.6       # a piece after a hole needs at least this score (it is short, far: low score)
    # [P2] the walk's step and search radius, in TAPE WIDTHS (they were 3 / 4.5 cm for a 5 cm tape; the team's tape
    # is 3 cm): every length of the trace derives from tape_width_m (see TapeDetector._unit)
    step_w: float = 0.6
    radius_w: float = 0.9
    path_max_m: float = 1.4
    # --- learning ------------------------------------------------------------------------------
    model: object = None              # TapeClassifier (car/tape_model.py) or None = hand-made score only
    model_weight: float = 0.7         # 0 = hand-made score, 1 = learned score only
    colour_memory: bool = True        # remember the tape colour while driving
    # --- round 4 [P]: real floor ----------------------------------------------------------------
    top_start_frac: float = 0.3       # a blob living in the upper 30 % of the floor rows "starts at the top"
    top_start_policy: bool = True     # ... and is only a hypothesis (alternatives) unless it continues the line
    top_margin: float = 1.2           # a band hanging from the top edge needs min_score + this to be followed
    alt_margin: float = 1.2           # other candidates within this of min_score are reported as alternatives
    motion_veto: float = 0.25         # ground_motion below this (measured, car moving) = not on the floor
    # --- round 5b [P3]: speed --------------------------------------------------------------------------
    fast: bool = True                 # Param vision_fast: region of interest, cheaper evidence (False = as before)
    floor_jump: Optional[float] = None  # Param tape_floor_jump: reflection-proof floor level (e.g. 35; None = off)


class _PointGrid:
    """[P3] Floor points bucketed in square cells of side `cell`: near(q) = the indices (ascending) of the points in
    the 3 x 3 cells around q, which contains every point closer to q than `cell`."""

    def __init__(self, pts, cell):
        self.cell = float(cell)
        ij = np.floor(np.asarray(pts, float) / self.cell).astype(np.int64)
        key = ij[:, 0] * 1000003 + ij[:, 1]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        cut = np.flatnonzero(np.diff(ks)) + 1
        starts = np.r_[0, cut]
        self.cells = {int(ks[a]): order[a:b] for a, b in zip(starts, np.r_[cut, len(ks)])} if len(ks) else {}

    def near(self, q):
        i, j = int(math.floor(q[0] / self.cell)), int(math.floor(q[1] / self.cell))
        got = [self.cells[key] for key in ((i + di) * 1000003 + (j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1))
               if key in self.cells]
        if not got:
            return np.zeros(0, np.intp)
        return np.sort(np.concatenate(got)) if len(got) > 1 else got[0]


def _clip(x, lo, hi):
    """np.clip for one number, without numpy's overhead (the same value, NaN stays NaN)."""
    return lo if x < lo else hi if x > hi else x


class _FrameCamera:
    """[P3] The camera model of one frame, with its rotation, position and intrinsics computed once: the tracing
    projects points between the picture and the floor ~50 times per frame and CameraModel rebuilds its rotation
    matrix on every call (0.1 ms each on the dev PC). The same formulas, in the same order, as
    geometry.CameraModel.pixel_to_ground / ground_to_pixel (identical results); everything else is the model's."""

    def __init__(self, cam):
        self._cam = cam
        self._R, self._C = cam.R(), cam.C()
        self._fx, self._fy, self._cx, self._cy = cam.fx, cam.fy, cam.cx, cam.cy
        self._off = np.array([cam.x_m, 0, cam.z_m])

    def __getattr__(self, name):
        return getattr(self._cam, name)

    def pixel_to_ground(self, u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        d = np.stack([(u - self._cx) / self._fx, (v - self._cy) / self._fy, np.ones_like(u)], -1) @ self._R
        dy = d[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dy < -1e-9, -self._cam.height_m / dy, np.nan)
        C = self._C
        return C[0] + t * d[..., 0] - self._cam.x_m, C[2] + t * d[..., 2] - self._cam.z_m

    def ground_to_pixel(self, X, Z):
        P = np.stack([np.atleast_1d(X), np.zeros_like(np.atleast_1d(X)), np.atleast_1d(Z)], -1) + self._off
        P = np.atleast_2d(np.asarray(P, float))
        pc = (self._R @ (P - self._C).T).T
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([self._fx * pc[:, 0] / z + self._cx, self._fy * pc[:, 1] / z + self._cy], 1)


@dataclass
class Candidate:
    label: int
    score: float
    feats: dict
    contour: np.ndarray
    pix: Optional[tuple] = None       # (rows, cols) of its pixels at the processing resolution
    prof: Optional[tuple] = None      # [P3] its thickness profile (TapeDetector._profile), computed once


class TapeDetector:
    MAX_JUMPS = 3           # holes jumped along one line
    MAX_JUMP_Z = 1.2        # m: farther away a "piece after a hole" is too few pixels to trust
    MAX_VERTICES = 2        # [P2] sharp vertices (zigzag) followed along one line
    ROI_MARGIN = 12         # [P3] rows processed above the floor limit (filter neighbourhoods, see detect)
    FULL_EVERY = 3          # [P3] the whole floor is searched at least every 3rd frame (see _search_window) ...
    WINDOW_FRAC = 0.08      # ... else only blobs within 8 % of the picture width of the last tape
    CLEAR_LEAD = 1.0        # ... when that tape scored min_score + this or more
    CLEAR_MARGIN = 1.5      # ... and no other blob came within this of its score

    def __init__(self, camera: CameraModel, cfg: Optional[TapeConfig] = None):
        self.camera = camera
        self.cfg = cfg or TapeConfig()
        self.prev_mask = None
        self.h_est = []            # horizon estimates from confident detections
        self.last_cands: List[Candidate] = []
        # round 4 [P], set by Perception before each frame (None = old behaviour: geometric horizon)
        self.floor_limit = None    # (row at the middle column, slope rows/column, confidence), processing pixels
        self.motion_scorer = None  # callable(cands, mask, cam, top): adds feats["ground_motion"] (ground_motion.py)
        self.blur = 0.0            # 0 sharp .. 1 very blurred, smoothed over frames
        self.search = "full"       # [P3] how this frame was searched: "full" or "window" (around the last line)
        self._search_st = None
        self._last_quality = None
        from .tape_model import TapeColourMemory
        self.colour = TapeColourMemory()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _floor_level(L, top, blocks_x=8, blocks_y=6, pct=25, jump=None):
        """Local floor brightness: the 25th percentile of blocks (each with its left and right neighbours).
        jump ([P3], round 5b): a block whose level is more than `jump` grey levels above that of a neighbouring
        block (left, right, above or below) takes the darker neighbour's level instead (applied twice: two blocks
        deep). Why: two window reflections on
        either side of the tape fill whole blocks; their "floor" became the reflections' brightness and the tape
        running between them was no longer brighter than it (simulator, round 5: the tape was lost there). The
        floor itself changes slowly from block to block (lighting): a jump between neighbouring blocks means the
        darker quarter of the brighter one is not floor."""
        full_shape = L.shape
        y0 = top
        step = 3 if full_shape[0] - y0 >= 6 * blocks_y else 1
        L = L[y0::step, ::3]              # every 3rd pixel is plenty for a percentile (and 9x faster on the Pi)
        H, W = L.shape
        ys = np.linspace(0, H, blocks_y + 1).astype(int)
        xs = np.linspace(0, W, blocks_x + 1).astype(int)
        grid = TapeDetector._block_percentiles(L, ys, xs, pct)
        H, W = full_shape
        bg = np.zeros((H, W), np.float32)
        bg[y0:] = cv2.resize(grid, (W, H - y0), interpolation=cv2.INTER_LINEAR)
        if jump:
            g2 = grid
            for _ in range(2):
                pad = np.pad(g2, 1, mode="edge")
                darkest = np.minimum.reduce([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
                g2 = np.where(g2 - darkest > jump, darkest, g2).astype(np.float32)
            if not np.array_equal(g2, grid):
                bg[y0:] = cv2.resize(g2, (W, H - y0), interpolation=cv2.INTER_LINEAR)
        return bg

    @staticmethod
    def _block_percentiles(L, ys, xs, pct):
        """[P3] np.percentile(L[ys[i]:ys[i+1], xs[j-1]:xs[j+2]], pct) for every block (i, j) - each block with its
        left and right neighbours - from ONE histogram of the uint8 picture per block, instead of 48 sorts (8 ms
        on the Pi). The same numbers as np.percentile ('linear': between the order statistics k and k+1, k =
        floor(q (n - 1)), with numpy's own interpolation formula)."""
        by, bx = len(ys) - 1, len(xs) - 1
        ri = np.repeat(np.arange(by), np.diff(ys))
        ci = np.repeat(np.arange(bx), np.diff(xs))
        cell = (ri[:, None] * bx + ci[None, :]) * 256 + L[:ys[-1], :xs[-1]].astype(np.int64)
        hist = np.bincount(cell.ravel(), minlength=by * bx * 256).reshape(by, bx, 256)
        win = hist.copy()                                   # each block with its left and right neighbours
        win[:, 1:] += hist[:, :-1]
        win[:, :-1] += hist[:, 1:]
        cum = np.cumsum(win, axis=2)                        # (by, bx, 256)
        n = cum[:, :, -1]
        q = pct / 100.0 * (np.maximum(n, 1) - 1).astype(np.float64)
        k = np.floor(q)
        t = q - k
        k = k.astype(np.int64)
        # value of order statistic k = the first level whose cumulative count exceeds k
        a = np.count_nonzero(cum <= k[:, :, None], axis=2).astype(np.float64)
        k1 = np.minimum(k + 1, np.maximum(n, 1) - 1)
        b = np.count_nonzero(cum <= k1[:, :, None], axis=2).astype(np.float64)
        d = b - a
        out = np.where(t >= 0.5, b - d * (1 - t), a + d * t)
        return out.astype(np.float32)

    def horizon_row(self, H):
        c = self.cfg
        if c.horizon is not None:
            return c.horizon * H
        return self.cam.horizon_v()

    @staticmethod
    def _profile(ys, xs, nb=8):
        """Thickness profile along the main axis: (mean row, thickness) per bin.
        [P3] Same statistics as before, written for blobs of 10-30 thousand pixels (a glow merged with the tape): the
        covariance from three dot products, the pixels of each bin picked by a mask and only the two order statistics
        needed taken (np.partition) - 3x faster than np.cov + lexsort."""
        x = np.asarray(xs, np.float64)
        y = np.asarray(ys, np.float64)
        n = x.size
        mx, my = x.mean(), y.mean()
        dx, dy = x - mx, y - my
        k = 1.0 / max(n - 1, 1)
        cov = np.array([[dx @ dx * k, dx @ dy * k], [dx @ dy * k, dy @ dy * k]]) + 1e-6 * np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        ax = evec[:, 1]
        a = dx * ax[0] + dy * ax[1]
        p = dy * ax[0] - dx * ax[1]
        a_min, a_max = a.min(), a.max()
        span = a_max - a_min + 1e-9
        bi = np.clip(((a - a_min) / span * nb).astype(np.intp), 0, nb - 1)
        counts = np.bincount(bi, minlength=nb)
        sy = np.bincount(bi, weights=y, minlength=nb)
        sx = np.bincount(bi, weights=x, minlength=nb)
        rows, thick, cent = [], [], []
        for i in range(nb):
            cnt = counts[i]
            if cnt < 8:
                continue
            i5, i95 = int(0.05 * (cnt - 1)), int(0.95 * (cnt - 1))
            part = np.partition(p[bi == i], (i5, i95))
            rows.append(sy[i] / cnt)
            thick.append(part[i95] - part[i5] + 1)
            cent.append((sx[i] / cnt, sy[i] / cnt))
        length = a_max - a_min
        return np.array(rows), np.array(thick), np.array(cent), length, ax

    @staticmethod
    def _trace_from_bottom(comp, hv, g_peak, min_rows=12):
        """Follow a tape from the bottom row upwards. Expected width at row v:
        k * (v - horizon), k learned on the first rows. Wider runs (glow attached) are
        trimmed on their blurred side; the trace stops when the tape is lost.
        [P3] comp may be the blob's bounding box only (hv and g_peak in the same coordinates). The runs of every
        row are found at once (one np.diff of the box) and walked as plain lists: the same decisions as the
        row-by-row numpy version, about 10x cheaper (it ran once per blob reaching the bottom, ~300 rows each)."""
        H, W = comp.shape
        ys = np.nonzero(comp.any(1))[0]
        if ys.size < min_rows:
            return None
        pad = np.zeros((H, W + 2), np.int8)
        pad[:, 1:-1] = comp
        d = np.diff(pad, axis=1)
        s_r, s_c = np.nonzero(d == 1)
        e_c = np.nonzero(d == -1)[1]                       # (row-major: the ends pair with the starts)
        bounds = np.searchsorted(s_r, np.arange(H + 1)).tolist()
        s_c, e_c = s_c.tolist(), e_c.tolist()
        out = np.zeros_like(comp)
        prev_c, k, widths, misses = None, None, [], 0
        for v in range(int(ys.max()), int(ys.min()) - 1, -1):
            lo, hi = bounds[v], bounds[v + 1]
            if lo == hi:
                misses += 1
                if misses > 4:
                    break
                continue
            if prev_c is not None:      # (the first of equals, as np.argmin / np.argmax)
                i = min(range(lo, hi), key=lambda q: abs((s_c[q] + e_c[q]) / 2 - prev_c))
            else:
                i = max(range(lo, hi), key=lambda q: e_c[q] - s_c[q])
            a, b = s_c[i], e_c[i]
            dist = max(v - hv, 1.0)
            if k is None:
                widths.append((b - a) / dist)
                if len(widths) >= 8:
                    k = float(np.median(widths))
            else:
                exp = k * dist
                if b - a > 1.6 * exp:                # glow attached: keep the sharp side
                    e = int(round(exp))
                    if g_peak[v, a] >= g_peak[v, b - 1]:
                        b = a + e
                    else:
                        a = b - e
                elif b - a < 0.35 * exp:
                    misses += 1
                    if misses > 4:
                        break
                    continue
            if prev_c is not None and abs((a + b) / 2 - prev_c) > max(6, 0.6 * (b - a)):
                misses += 1
                if misses > 4:
                    break
                continue
            misses = 0
            out[v, a:b] = True
            prev_c = (a + b) / 2
        return out if out.any() else None

    # ------------------------------------------------------------------ main
    def detect(self, frame) -> LineMeasurement:
        c = self.cfg
        laps = self.ms = Laps()    # [P3] where the time goes (TrackResult.debug["ms"], tools/bench_cpu.py)
        self._pieces = {}          # sub-blobs created by splitting merged candidates
        H0, W0 = frame.shape[:2]
        s = c.proc_height / H0
        H, W = int(c.proc_height), max(8, int(W0 * s))
        self.cam = _FrameCamera(self.camera.for_size(W, H))

        # floor = below the horizon (estimated from previous detections if not calibrated)
        hv = self.horizon_row(H)
        if c.horizon is None and len(self.h_est) >= 5:
            hv = float(np.median(self.h_est[-30:]))
        top = int(np.clip(hv + c.horizon_margin * H, 0, H - 10))
        # [P] the estimated floor limit (a line, possibly slanted) replaces the geometric horizon when given
        limit_rows, limit_conf = None, 0.0
        if self.floor_limit is not None:
            v_mid, slope, limit_conf = self.floor_limit
            limit_rows = v_mid + slope * (np.arange(W) - W / 2.0) + 0.01 * H
            top = int(np.clip(limit_rows.min(), 0, H - 10))

        # [P3] Only the floor is processed: the rows from just above the floor limit down (region of interest). The
        # picture above it (walls, windows) was converted, filtered and thrown away (cand[:top] = False) on every
        # frame: a third to a half of the work with the camera 8-9 cm above the floor. r0 keeps a margin of
        # ROI_MARGIN rows (the 3x3 / 5x5 filters near the limit see the same neighbours) and starts on a source row
        # (the shrunk rows are then exactly the rows of the whole shrunk picture). Arrays keep the full size (zeros
        # above r0), so every row index below is unchanged. vision_fast off: the whole picture, as before.
        r0 = self._roi_row(top, H, H0) if c.fast else 0
        self._r0 = r0
        img = np.zeros((H, W, 3), np.uint8)
        img[r0:] = cv2.resize(frame[int(round(r0 / s)):], (W, H - r0), interpolation=cv2.INTER_AREA)
        if c.white_balance:
            # (the colour balance of the WHOLE picture, as before: its mean is the mean of the camera frame)
            img[r0:] = self._gray_world(img[r0:], means=cv2.mean(frame)[:3] if r0 else None)
        L = np.zeros((H, W), np.uint8)
        hsv = np.zeros((H, W, 3), np.uint8)
        glare = np.zeros((H, W), np.float32)
        L[r0:] = cv2.cvtColor(img[r0:], cv2.COLOR_BGR2GRAY)          # brightness (faster than Lab)
        hsv[r0:] = cv2.cvtColor(img[r0:], cv2.COLOR_BGR2HSV)
        glare[r0:] = glare_map(img[r0:], hsv[r0:])
        laps.lap("prep")

        # local FLOOR brightness = 25th percentile in blocks (the floor is the darker part:
        # the tape and the reflections can cover up to 3/4 of a block without biasing it)
        bg = self._floor_level(L, top, jump=c.floor_jump)
        loc = L.astype(np.int16) - bg.astype(np.int16)
        bright = loc > c.contrast_min
        cand = bright & (hsv[..., 1] < c.s_max)
        cand[:top] = False
        if limit_rows is not None and limit_rows.max() > top + 1:
            cand &= np.arange(H, dtype=np.float32)[:, None] >= limit_rows[None, :].astype(np.float32)
        laps.lap("background")

        Lf = L[r0:].astype(np.float32)
        g_peak = np.zeros((H, W), np.float32)
        g = cv2.magnitude(cv2.Sobel(Lf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lf, cv2.CV_32F, 0, 1, ksize=3))
        g *= 1.0 / 8
        # cut the mask along SHARP edges: the tape keeps a crisp border even where it
        # crosses a reflection glow, so it gets separated from the (blurred) glow
        edges = np.zeros((H, W), np.uint8)
        edges[r0:] = cv2.Canny(cv2.GaussianBlur(L[r0:], (3, 3), 0), 40, 90)
        cand_u8 = np.zeros((H, W), np.uint8)
        cand[r0:] &= cv2.dilate(edges[r0:], np.ones((2, 2), np.uint8)) == 0
        cand_u8[r0:] = cv2.morphologyEx(cand[r0:].astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cand = cand_u8

        g_peak[r0:] = cv2.dilate(g, np.ones((5, 5), np.uint8))       # strongest edge nearby
        laps.lap("edges")
        self._measure_blur(L, g_peak, top)
        laps.lap("blur")
        V = hsv[..., 2]
        floorlike = ((np.abs(loc) < 18) & (hsv[..., 1] < 70)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        min_area = c.min_area_frac * W * H
        # candidate list; a large blob may be "tape + glow" merged: the tape is the
        # uniformly brighter part -> also try its upper brightness class (Otsu split)
        labels = labels.astype(np.int32)
        next_label = n
        comp_ids = []
        # [P3] while the tape is followed without doubt, only the blobs near it are analysed (search window)
        near = self._search_window(labels, n, W, H) if c.fast else None
        self.search = "full" if near is None else "window"
        for j in range(1, n):
            if stats[j, 4] < min_area:
                continue
            if near is not None and not near[j]:
                continue
            comp_ids.append(j)
            if stats[j, 4] > 6 * min_area:
                x, y, bw, bh, _ = stats[j]
                sub = labels[y:y + bh, x:x + bw] == j
                vals = L[y:y + bh, x:x + bw][sub]
                t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                hi = (sub & (L[y:y + bh, x:x + bw] > t)).astype(np.uint8)
                hi = cv2.morphologyEx(hi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n2, lab2, st2, _ = cv2.connectedComponentsWithStats(hi)
                for k2 in range(1, n2):
                    if st2[k2, 4] >= min_area and st2[k2, 4] < 0.9 * stats[j, 4]:
                        comp_ids.append(("split", j, (x, y), lab2 == k2))
        # for blobs touching the bottom of the view: follow the tape row by row from the
        # bottom, keeping a width consistent with perspective (removes attached glow)
        for j in list(comp_ids):
            if isinstance(j, tuple) or stats[j, 1] + stats[j, 3] < 0.85 * H:
                continue
            x, y, bw, bh, _ = stats[j]
            traced = self._trace_from_bottom(labels[y:y + bh, x:x + bw] == j, hv - y, g_peak[y:y + bh, x:x + bw]) \
                if len(comp_ids) < 60 else None
            if traced is not None and np.count_nonzero(traced) >= min_area:
                comp_ids.append(("split", j, (x, y), traced))
        laps.lap("components")
        cands, parent_of = [], {}
        glare_hi, burnt_map = glare > 0.5, V >= 250        # ([P3] once per frame, not per candidate)
        k3, k15 = np.ones((3, 3), np.uint8), np.ones((15, 15), np.uint8)
        for cid in comp_ids:
            if isinstance(cid, tuple):
                _, parent, (x, y), piece = cid
                ys, xs = np.nonzero(piece)
                ys, xs = ys + y, xs + x
                j = next_label
                next_label += 1
                parent_of[j] = parent
                self._pieces[j] = (ys, xs)          # ([P3] its full-size mask is made only if it is chosen)
            else:
                j = cid
                x, y, bw, bh, area = stats[j]
                ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == j)
                ys, xs = ys + y, xs + x
            sy, sx = ys, xs                                  # (the pixels the statistics are taken from)
            contrast = float(np.median(loc[sy, sx]))
            # work in a small window around the candidate (much faster than full-image ops)
            m8 = 9
            y_min, y_max = int(ys[0]), int(ys[-1])          # (row-major order: the first and the last row)
            x_min, x_max = int(xs.min()), int(xs.max())
            x0, x1 = max(x_min - m8, 0), min(x_max + m8 + 1, W)
            y0, y1 = max(y_min - m8, 0), min(y_max + m8 + 1, H)
            mm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            mm[ys - y0, xs - x0] = 1
            # 1. edge sharpness (border pixels not on the image border / horizon cut)
            # ([P3] the window's rows / columns outside the allowed range are cleared by slicing)
            border = cv2.morphologyEx(mm, cv2.MORPH_GRADIENT, k3) > 0
            border[:max(top + 2 - y0, 0)] = False
            border[max(H - 2 - y0, 0):] = False
            border[:, :max(2 - x0, 0)] = False
            border[:, max(W - 2 - x0, 0):] = False
            g_border = g_peak[y0:y1, x0:x1][border]
            if g_border.size < 10:
                continue
            sharp = float(np.median(g_border)) / max(contrast, 1)
            # surroundings: tape lies ON the floor, so a ring around it looks like floor
            ring = (cv2.dilate(mm, k15) > 0) & (mm == 0)
            ring[:max(top - y0, 0)] = False
            fl_ring = floorlike[y0:y1, x0:x1][ring]
            surround = float(fl_ring.mean()) if fl_ring.size else 0.0
            if sharp < 0.08 or surround < 0.1:
                continue          # cannot become the tape: skip the costly shape analysis
            side = 0.0 if 0.03 * W <= x_min and x_max <= 0.97 * W else \
                float(((xs < 0.03 * W) | (xs > 0.97 * W)).mean())
            # 2. perspective: thickness should shrink towards the horizon
            rows, thick, cent, length, ax = self._profile(sy, sx)
            persp = 0.0
            if len(rows) >= 4:
                lo, hi = np.argmax(rows), np.argmin(rows)        # nearest bin, farthest bin
                expect = (rows[lo] - hv) / max(rows[hi] - hv, 1.0)
                near_half = rows >= np.median(rows)
                if expect > 1.15 and near_half.any() and (~near_half).any():  # (both halves non-empty: no NaN)
                    r = (np.median(thick[near_half]) /
                         max(np.median(thick[~near_half]), 1.0))
                    persp = self._perspective(r, math.sqrt(expect))    # halves: compare centres of the two halves
            thick_med = float(np.median(thick)) if len(thick) else 1.0
            elong = length / max(thick_med, 1.0)
            # 3. glare, 4. anchoring, 5. tracking
            glare_frac = float(np.count_nonzero(glare_hi[sy, sx])) / sy.size
            anchor = float(y_max / H)
            track = 0.0
            if self.prev_mask is not None:
                track = float(np.count_nonzero(self.prev_mask[sy, sx])) / sy.size
            vertical = abs(ax[0]) < 0.1   # exactly vertical streak in the image
            extra = self._colour_texture_width(img, hsv, L, mm, ring, (x0, y0, x1, y1), contrast, rows, thick, cent)
            # [P] round 4 cues (see the module docstring)
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            flat = self._flatness(loc[y0:y1, x0:x1], mm, cnts)
            burnt = float(np.count_nonzero(burnt_map[sy, sx])) / sy.size
            step = extra["step"]
            low = float((y_max - top) / max(H - 1 - top, 1))
            on_limit = 0.0
            if limit_rows is not None and limit_conf >= 0.5:
                on_limit = float(np.mean(sy < limit_rows[sx] + 0.06 * H))
            soft = 1.0 if flat is None else _clip((0.9 - flat) / 0.25, 0.0, 1.0)
            # Motion blur softens the tape's border and its flat profile exactly like a reflection's. Only a
            # candidate that CONTINUES the tape of the last frames gets the benefit of the doubt, in proportion
            # to the blur of the frame; a new soft band in a blurred frame stays what it looks like.
            relax = min(1.0, 1.5 * self.blur) if track >= 0.3 else 0.0
            sharp_eff = sharp * (1.0 + relax)
            # burnt-out pixels: the silver tape burns out too (seen on the real runs), but keeps a crisp border;
            # a burnt reflection sits in a soft glow
            crisp = _clip((0.25 - sharp_eff) / 0.1, 0.3, 1.0)
            hand = (1.6 * _clip((sharp_eff - 0.15) / 0.15, -1, 1)
                     + 1.2 * _clip((surround - 0.45) / 0.25, -1, 1)
                     - 2.5 * (side > 0.3)
                     + 1.0 * persp
                     + 1.0 * _clip((anchor - 0.5) / 0.4, -1, 1)
                     + 0.5 * _clip((elong - 2) / 4, -1, 1)
                     + 1.0 * _clip((length / H - 0.2) / 0.2, -1, 1)     # the tape is LONG
                     - 2.0 * max(burnt * crisp * (1.0 - relax), glare_frac * max(soft, 0.25))   # (silver tape)
                     + 0.4 * track
                     - (0.4 if vertical and anchor < 0.8 else 0.0)
                     - 2.0 * _clip((0.3 - step) / 0.2, 0, 1)   # not really brighter than what is around
                     - (0.0 if flat is None else 1.5 * (1.0 - relax) * _clip((0.8 - flat) / 0.2, 0, 1))
                     - (2.0 if on_limit > 0.5 else 0.0))          # lives on the floor/wall boundary
            feats = dict(sharp=round(sharp, 3), persp=round(persp, 2), anchor=round(anchor, 2),
                         elong=round(elong, 1), glare=round(glare_frac, 2), track=round(track, 2),
                         contrast=round(contrast, 1), surround=round(surround, 2),
                         length=round(length / H, 2))
            feats.update(extra, side=round(side, 2), vertical=float(vertical),
                         log_elong=round(math.log(max(elong, 1.0)), 3),
                         flat=None if flat is None else round(flat, 2), burnt=round(burnt, 2), low=round(low, 2),
                         on_limit=round(on_limit, 2), top_row=y_min)
            score = self._learned_score(hand, feats)
            if not math.isfinite(score):
                continue          # a degenerate blob (e.g. one row): never let a NaN reach the pilot
            cands.append(Candidate(j, float(score), feats,
                                   max(cnts, key=cv2.contourArea) + np.array([[[x0, y0]]], np.int32) if cnts else None,
                                   (ys, xs), (rows, thick, cent, length, ax)))
        self._inherit_perspective(cands, parent_of)
        cands.sort(key=lambda k_: -k_.score)
        laps.lap("score")
        # [P] does each of the best candidates move like the floor? (needs the car's motion: ground_motion.py)
        if self.motion_scorer is not None and cands:
            try:
                self.motion_scorer(cands, cand, self.cam._cam, top)
            except Exception as e:      # an extra cue must never stop the detection
                print("ground motion error:", repr(e))
            for k_ in cands[:3]:
                gm = k_.feats.get("ground_motion")
                if gm is not None and k_.feats.get("gm_trusted"):     # (only with a MEASURED car speed)
                    k_.score += -2.5 if gm < c.motion_veto else 0.4 if gm >= 0.8 else 0.0
            cands.sort(key=lambda k_: -k_.score)
            laps.lap("ground_motion")
        self.last_cands = cands

        meas = LineMeasurement(False)
        meas.mask = cand
        meas.loc, meas.img = loc, img          # (integration) kept for the live views
        meas.candidates = cands
        meas.scale = 1 / s
        meas.blur = self.blur
        meas.alternatives, meas.evidence, meas.hypothesis = [], {}, None
        # [P] "a line that starts at the top of the picture is usually a wall or a reflection - not always": a
        # candidate that lives in the upper part of the floor rows, not connected to the car's end of the floor, is
        # only a hypothesis (reported in the alternatives), unless it continues the tape of the last frames.
        best, hypo = None, []
        for k_ in cands:
            if k_.score < c.min_score:
                break
            f_ = k_.feats
            if c.top_start_policy and f_["track"] < 0.3:
                # lives in the top of the floor rows; or comes down from the top edge without reaching the car's
                # end of the picture and is not an outstanding candidate (thin streaks under windows do that)
                hangs = f_["top_row"] <= top + 0.03 * H and f_["low"] < 0.8 and k_.score < c.min_score + c.top_margin
                if f_["low"] < c.top_start_frac or hangs:
                    f_["top_start"] = 1.0
                    hypo.append(k_)
                    continue
            best = k_
            break
        if best is None:
            self.prev_mask = None
            self._search_state(None, None, hypo)
            laps.lap("select")
            self._quality(meas, loc, hsv, edges, glare, top, None, cands, None)
            laps.lap("quality")
            meas.alternatives = self._alternatives(None, cands, set(), (H, W), hypo)
            laps.lap("evidence")
            if hypo:
                meas.hypothesis = "a line that starts at the top of the picture, not connected to the car: " \
                                  "hypothesis only"
            return meas
        self._remember_colour(best, cands, (H, W))
        if best.label < n:
            tape = labels == best.label
        else:
            tape = np.zeros((H, W), bool)
            tape[self._pieces[best.label]] = True
        # tracking memory: slightly dilated mask of the tape
        self.prev_mask = cv2.dilate(tape.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        meas.tape_mask = tape
        laps.lap("select")
        self._quality(meas, loc, hsv, edges, glare, top, tape, cands, best)
        laps.lap("quality")
        meas.contours = [(cc.contour * (1 / s)).astype(np.int32) for cc in cands
                         if cc.score >= c.min_score and cc.contour is not None]

        # centre line: from the bottom of the tape upwards, one point per band of rows,
        # using the run of tape pixels closest to the previous point
        ys, xs = best.pix         # = np.nonzero(tape) ([P3] row-major: ys ascending, xs ascending within a row)
        pts = []
        prev = None
        y_hi, y_lo = ys.max(), ys.min()
        nb = 12
        for i in range(nb):
            r1 = y_hi - i * (y_hi - y_lo + 1) / nb
            r0 = y_hi - (i + 1) * (y_hi - y_lo + 1) / nb
            # rows r0 < y <= r1 ([P3] a slice of the sorted rows instead of two comparisons of every pixel)
            a_, b_ = np.searchsorted(ys, r0, side="right"), np.searchsorted(ys, r1, side="right")
            if b_ - a_ < 5:
                continue
            sel = slice(a_, b_)
            xx = xs[sel]
            # split into runs (the zigzag can cross a band twice)
            order = np.sort(np.unique(xx))
            gaps = np.nonzero(np.diff(order) > 3)[0]
            groups = np.split(order, gaps + 1)
            centres = [gg.mean() for gg in groups]
            cx = min(centres, key=lambda v: abs(v - prev)) if prev is not None else centres[0] \
                if len(centres) == 1 else min(centres, key=lambda v: abs(v - W / 2))
            pts.append((cx, ys[sel].mean()))
            prev = cx
        meas.points_px = [(px / s, py / s) for px, py in pts]
        # does the tape TURN at its far end (zigzag corner) rather than stop? Look around the
        # last centre point in the bright-candidate mask: a corner continues sideways.
        meas.turn_ahead = False
        if pts:
            fx, fy = pts[-1]
            row_lo = np.searchsorted(ys, np.arange(int(fy), min(int(fy) + 15, H) + 1)).tolist()
            rows_w = [int(xs[b_ - 1] - xs[a_]) + 1 for a_, b_ in zip(row_lo[:-1], row_lo[1:]) if b_ > a_]
            w = float(np.median(rows_w)) if rows_w else 5.0
            r0, r1 = int(max(fy - 2 * w, top)), int(min(fy + w, H))
            c0, c1 = int(max(fx - 6 * w, 0)), int(min(fx + 6 * w, W))
            win = cand[r0:r1, c0:c1] > 0
            if win.any():
                cols = np.nonzero(win.any(0))[0] + c0
                meas.turn_ahead = bool(max(fx - cols.min(), cols.max() - fx) > 2.5 * w)
        meas.confidence = float(np.clip((best.score - c.min_score) / 2.0 + 0.4, 0, 1))
        meas.found = len(pts) >= 2

        # image-only values (no calibration needed)
        if len(pts) >= 2:
            near = np.array(pts[:max(2, len(pts) // 2)])
            dx, dy = near[-1] - near[0]
            meas.image_angle_deg = float(math.degrees(math.atan2(dx, -dy)))   # 0 = straight up
            meas.image_offset = float((near[0][0] - W / 2) / (W / 2))       # -1 left .. +1 right

        # auto calibration of the camera height from the known tape width: every floor
        # distance is proportional to the camera height, so measured / true width = scale
        if c.auto_height:
            ws = []
            for (px, py) in pts[:max(3, len(pts) // 2)]:
                row = tape[int(py)]
                cols = np.nonzero(row)[0]
                if cols.size < 3:
                    continue
                Xs, Zs = self.cam.pixel_to_ground(np.array([cols.min(), cols.max() + 1.0]),
                                                  np.array([py, py], float))
                if np.all(np.isfinite(Zs)):
                    ws.append(abs(Xs[1] - Xs[0]))
            if len(ws) >= 2 and meas.found:
                # the horizontal cut of a slanted tape is wider than the tape: correct with
                # the image angle of the near tape (rough, but robust in the median)
                cosang = max(math.cos(math.radians(getattr(meas, "image_angle_deg", 0.0))), 0.3)
                w_meas = float(np.median(ws)) * cosang
                if w_meas > 1e-4:
                    h_new = self.camera.height_m * c.tape_width_m / w_meas
                    self.h_cam = getattr(self, "h_cam", []) + [h_new]
                    h = float(np.median(self.h_cam[-30:]))
                    if 0.02 < h < 2.0:
                        self.camera.height_m = h
                        self.cam = _FrameCamera(self.camera.for_size(W, H))
                        meas.camera_height_m = h

        # metric values from the camera geometry
        if len(pts) >= 2:
            P = np.array(pts)
            X, Z = self.cam.pixel_to_ground(P[:, 0], P[:, 1])
            ok = np.isfinite(Z) & (Z > 0) & (Z < 5)
            if ok.sum() >= 2:
                X, Z = X[ok], Z[ok]
                deg = 2 if ok.sum() >= 5 else 1
                coef = np.polyfit(Z, X, deg)
                poly = np.poly1d(coef)
                slope = float(poly.deriv()(c.z_ref))
                meas.offset_cm = float(poly(c.z_ref)) * 100
                meas.angle_deg = math.degrees(math.atan(slope))
                if deg == 2:
                    meas.curvature = float(poly.deriv(2)(c.z_ref)) / (1 + slope ** 2) ** 1.5
                    meas.radius_m = 1 / abs(meas.curvature) if abs(meas.curvature) > 1e-3 else math.inf
                meas.visible_until_m = float(Z.max())
                meas.points_m = list(zip(X.tolist(), Z.tolist()))

        # trace the tape on the floor: corners, gaps, real end or just leaving the picture
        laps.lap("centre_line")
        meas.gaps_m, meas.end_in_view, meas.path_m = [], None, None
        meas.width_m, meas.width_partial, meas.width_core, meas.width_view_deg = None, False, None, None
        if c.trace and meas.found:
            # [P2] (is the floor beyond the end of the tape visible?): brightness, floor and tape levels
            by, bx = best.pix
            self._bright = (L, float(np.median(bg[by, bx])), float(np.median(L[by, bx])))
            traced = self._trace_path(best, cands, W, H, top)
            if traced is not None:
                path, meas.gaps_m, meas.end_in_view = traced
                meas.path_m = path
                meas.points_m = [tuple(map(float, q)) for q in path]
                uv = self.cam.ground_to_pixel(path[:, 0], path[:, 1])
                meas.points_px = [(float(u) / s, float(v) / s) for u, v in uv]
                meas.visible_until_m = float(path[:, 1].max())
                meas.width_m, meas.width_partial, meas.width_core = self._cross_width(tape, L, path, top)
                meas.width_view_deg = self._width_view_deg
        laps.lap("trace")

        # [P] what else could be the line, and why this one was chosen
        meas.alternatives = self._alternatives(best, cands, getattr(self, "_used", set()), (H, W), hypo)
        rival = next((k_ for k_ in cands if k_ is not best and k_.pix is not None
                      and self.prev_mask[k_.pix].mean() < 0.3), None)
        f = best.feats
        meas.evidence = {
            "ground_motion": f.get("ground_motion"), "gm_ratio": f.get("gm_ratio"),
            "gm_trusted": f.get("gm_trusted"),
            "above_floor_edge": bool(f["on_limit"] > 0.5),
            "top_start": bool(f["low"] < c.top_start_frac or (f["top_row"] <= top + 0.03 * H and f["low"] < 0.8)),
            "width_ok": None, "blur": round(float(self.blur), 2), "score": round(best.score, 2),
            "margin": None if rival is None else round(best.score - rival.score, 2),
            "anchored": bool(f["low"] >= 0.6), "low": f["low"], "step": f["step"], "flat": f["flat"],
            "tracked": bool(f["track"] >= 0.3), "vanish_px": self._vanishing_point(tape, 1 / s),
            "search": self.search,
        }
        self._search_state(best, rival, hypo, meas)

        # horizon self-estimate: where the tape width would become zero
        rows, thick, _, _, _ = best.prof if best.prof is not None else self._profile(ys, xs)
        if len(rows) >= 5 and np.ptp(rows) > 0.25 * H:
            a, b = np.polyfit(rows, thick, 1)
            if a > 0.05:
                v0 = -b / a
                if -0.2 * H < v0 < ys.min():
                    self.h_est.append(float(v0))
        laps.lap("evidence")
        return meas

    def _quality(self, meas, loc, hsv, edges, glare, top, tape, cands, best):
        """[C2] image quality for the gaze controller: meas.clutter, meas.glare_frac (0..1), see image_quality.py.
        [P3] Measured on the full searches; a frame searched only around the line (whose rivals were not scored)
        keeps the numbers of the last full search, at most FULL_EVERY - 1 frames old (the gaze smooths them anyway)."""
        c = self.cfg
        if self.search == "window" and getattr(self, "_last_quality", None) is not None:
            meas.clutter, meas.glare_frac, meas.quality = self._last_quality
            return
        meas.clutter, meas.glare_frac, meas.quality = measure_quality(loc, hsv[..., 1], edges, glare, top,
                                                                      c.contrast_min, c.s_max, tape, cands, best)
        self._last_quality = (meas.clutter, meas.glare_frac, meas.quality)

    # ------------------------------------------------------------------ round 5b [P3]: search window
    def _search_window(self, labels, n, W, H):
        """None = search the whole floor; else, per blob label, does it come near the tape of the last frame?

        At 10 fps, 0.3 m/s, the tape moves a few pixels between two frames; the reflections, chair legs and
        shoes elsewhere on the floor were found, split and scored again on every frame (in the simulator with
        reflections: 17 blobs, half of the detector's time). So while the last frame's line was CLEAR - a strong
        score, no rival close to it, not a "starts at the top" hypothesis - only the blobs that touch a window of
        WINDOW_FRAC x the picture width around it are analysed (the tape itself, its pieces, a glow attached to it,
        the next piece after a hole nearby, the leg after a corner: they touch it or lie close). The whole floor is
        searched again every FULL_EVERY frames, as soon as anything is doubtful or the line is lost, and after a
        big head move (Perception forgets the tracking mask). Off: Param vision_fast."""
        st = getattr(self, "_search_st", None)
        pm = self.prev_mask
        if pm is None or st is None or not st["clear"] or st["age"] >= self.FULL_EVERY - 1 or pm.shape != (H, W):
            return None
        m = max(3, int(round(self.WINDOW_FRAC * W)))
        win = cv2.dilate(pm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (2 * m + 1, 2 * m + 1)))
        return np.bincount(labels[win > 0], minlength=n) > 0

    def _search_state(self, best, rival, hypo, meas=None):
        """[P3] After a frame: may the next one search only around this line? (see _search_window) Only a simple
        line: no hole jumped, not ending inside the picture (the next piece of tape, after a hole or round a corner,
        may lie farther than the window: the simulator's holes were taken for the end of the line)."""
        c = self.cfg
        age = 0 if self.search == "full" else getattr(self, "_search_st", {"age": 0})["age"] + 1
        clear = (best is not None and not hypo and best.score >= c.min_score + self.CLEAR_LEAD
                 and (rival is None or best.score - rival.score >= self.CLEAR_MARGIN)
                 and meas is not None and not getattr(meas, "gaps_m", None) and not getattr(meas, "end_in_view", False)
                 and not getattr(meas, "turn_ahead", False))
        self._search_st = {"clear": bool(clear), "age": age}

    # ------------------------------------------------------------------ round 4 [P] helpers
    @staticmethod
    def _inherit_perspective(cands, parent_of):
        """[P2] A blob that was split (tape + glow, or a corner the row-by-row trace cut short) has the perspective
        evidence of the pieces cut out of it: its own thickness profile across a corner or a glow means nothing.
        Without this, the one-sided cue gave the straight piece cut out of an L-shaped corner +1 and the corner 0,
        so the straight piece won and the trace no longer turned the corner in time (simulator zigzags: the
        cross-track error doubled). Only when the blob is as crisp, glare-free and flat-topped as the piece: a blob
        with a soft glow attached keeps its own (on the real footage it would win over the tape again), and so does
        a blob that itself widens far away (a reflection), or one of which the piece is only a crumb."""
        by_label = {k.label: k for k in cands}
        for child, parent in parent_of.items():
            c, p = by_label.get(child), by_label.get(parent)
            if c is None or p is None:
                continue
            if p.feats["sharp"] < 0.8 * c.feats["sharp"] or p.feats["glare"] > c.feats["glare"] + 0.1 \
                    or (p.feats.get("flat") or 1.0) < 0.8 * (c.feats.get("flat") or 1.0):
                continue          # a soft glow is attached to the piece: the parent is not more of the same tape
            if p.feats["persp"] < -0.2 or c.pix[0].size < 0.25 * p.pix[0].size:
                continue          # the blob itself widens far away (a reflection), or the piece is only a crumb of it
            gain = c.feats["persp"] - p.feats["persp"]
            if gain > 0:
                p.score += gain
                p.feats["persp"] = c.feats["persp"]

    @staticmethod
    def _perspective(r, rexp):
        """Perspective cue, -1 .. 1, from r = thickness of the near half of a band / thickness of its far half and
        rexp = the same ratio expected for a STRAIGHT band on the floor going away from the car (camera model).

        [P2] One-sided: a tape on the floor always gets thinner towards the horizon, a reflection of a vertical
        object (window frame, chair leg) keeps its width or widens. How much thinner is NOT a good test: a bend
        that turns sideways is much thinner far away (its far part is seen edge-on), and with a geometry wrong by
        10 deg (the saved one of the first runs) the expected ratio is wrong by 2-3x. The old two-sided test gave the
        curved tape -1 with the correct geometry (34 deg down: the horizon far above the picture, rexp ~1.3, the
        bend measured ~3). So: thinner by at least the expected amount (capped: never ask for more than ~40 %)
        = +1, same width = 0, wider = negative; only an absurd thinning (a soft comet of light: beyond 4x the
        expected ratio, nothing left at 10x) loses the bonus again (never below 0)."""
        m = math.log(max(r, 0.2))
        e = math.log(max(rexp, 1.0))
        need = float(np.clip(e, 0.12, 0.35))
        p = float(np.clip(m / need, -1.0, 1.0))
        over = m - e - math.log(4.0)
        if over > 0:
            p = min(p, float(np.clip(1.0 - over / math.log(2.5), 0.0, 1.0)))
        return p

    def forget_line(self):
        """The line of this frame was NOT accepted after all (Perception's checks): do not track it."""
        self.prev_mask = None

    @staticmethod
    def _roi_row(top, H, H0, margin=None):
        """[P3] First processed row (processing pixels): ROI_MARGIN rows above `top`, rounded down to a row that
        starts on a whole camera row (300 of 480 rows: every 5th row = every 8th camera row)."""
        margin = TapeDetector.ROI_MARGIN if margin is None else margin
        step = H // math.gcd(int(H), int(H0))
        r0 = max(0, int(top) - margin)
        return (r0 // step) * step if step <= 24 else 0

    @staticmethod
    def _gray_world(img, strength=0.8, means=None):
        """Same white balance as preprocess.gray_world, done by OpenCV in uint8 (10x faster on the Pi).
        means: the B, G, R means to balance (default: those of img)."""
        means = np.array(cv2.mean(img)[:3] if means is None else means[:3], float) + 1e-6
        gain = 1 + strength * (means.mean() / means - 1)
        return cv2.multiply(img, np.array([gain[0], gain[1], gain[2], 1.0]))

    def _measure_blur(self, L, g_peak, top):
        """How blurred is this frame (motion blur at speed, focus)? Width of the STRONGEST brightness steps: on a
        4x smaller copy, a step is a cell whose neighbourhood spans many grey levels; its width in pixels is that
        span divided by the steepest slope found there (a sharp border: 2 px; 12 px of motion blur: about 12 px).
        self.blur = 0 (sharp) .. 1 (about 12 px or more at the processing size), smoothed over frames; a frame with
        no clear step keeps the last value."""
        H, W = L.shape
        Ls = cv2.resize(L[top:], (W // 4, max((H - top) // 4, 1)), interpolation=cv2.INTER_AREA)
        k = np.ones((5, 5), np.uint8)
        span = cv2.subtract(cv2.dilate(Ls, k), cv2.erode(Ls, k)).astype(np.float32)
        gp = cv2.dilate(g_peak[top:][1::4, 1::4][:Ls.shape[0], :Ls.shape[1]], np.ones((3, 3), np.uint8))
        span = span[:gp.shape[0], :gp.shape[1]]
        strong = span >= max(30.0, 0.5 * float(span.max()))
        self.blur_px = None
        if np.count_nonzero(strong) >= 12:
            # (70th percentile, not the median: motion blur has a direction and leaves the borders that run along
            # it sharp)
            width = float(np.percentile(span[strong] / np.maximum(gp[strong], 1.0), 70))
            self.blur_px = width
            b = float(np.clip((width - 2.5) / 10.0, 0.0, 1.0))
            self.blur = 0.5 * self.blur + 0.5 * b
        return self.blur

    @staticmethod
    def _flatness(loc_win, mm, cnts):
        """Brightness profile across a blob: 1 = flat top (an object with a border: the brightness just inside the
        border is already that of the middle), lower = a soft bump that keeps getting brighter towards its middle
        (a reflection). Compared: the mean 'brighter than the floor' in the shoulder (15-40 % of the way in) and in
        the core (60-100 %), holes (wrinkles) filled. None when the blob is too thin to tell."""
        if not cnts:
            return None
        filled = np.zeros_like(mm)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        d = cv2.distanceTransform(filled, cv2.DIST_L2, 3)
        dmax = float(d.max())
        if dmax < 4.0:
            return None
        core = (d >= 0.6 * dmax).astype(np.uint8)
        shoulder = ((d >= 0.15 * dmax) & (d < 0.4 * dmax)).astype(np.uint8)
        if not shoulder.any():
            return None
        lw = loc_win.astype(np.float32)
        return float(cv2.mean(lw, mask=shoulder)[0] / max(cv2.mean(lw, mask=core)[0], 1.0))

    def _vanishing_point(self, tape, scale):
        """Where the two borders of a STRAIGHT piece of tape meet in the picture (full-frame pixels), or None.
        For a tape lying straight on the floor this point is on the horizon: a calibration signal that needs no
        ruler (the camera pitch follows from its row). Only given when both borders are straight lines (residual
        under 1.5 px over at least 25 rows) and clearly converge."""
        rows = np.nonzero(tape.any(1))[0]
        if rows.size < 25:
            return None
        rows = rows[::max(1, rows.size // 40)]
        band = tape[rows]                                  # ([P3] the sampled rows at once)
        left = np.argmax(band, axis=1).astype(float)
        right = (tape.shape[1] - 1 - np.argmax(band[:, ::-1], axis=1)).astype(float)
        inner = (left > 2) & (right < tape.shape[1] - 3)
        if inner.sum() < 12:
            return None
        r, left, right = rows[inner].astype(float), left[inner], right[inner]
        (al, bl), (ar, br) = np.polyfit(r, left, 1), np.polyfit(r, right, 1)
        res = max(float(np.abs(left - (al * r + bl)).mean()), float(np.abs(right - (ar * r + br)).mean()))
        if res > 1.5 or ar - al < 0.03:
            return None
        v0 = (bl - br) / (ar - al)
        return (round(float((al * v0 + bl) * scale), 1), round(float(v0 * scale), 1))

    def _alternatives(self, best, cands, used, shape, hypo=()):
        """Other plausible lines of this frame for the tracking layer (TrackResult.alternatives): candidates that
        are not part of the chosen tape, most plausible first, at most 3, each as a polyline in the car frame."""
        c = self.cfg
        taken = np.zeros(shape, bool)
        if best is not None:
            taken[best.pix] = True
        out = []
        hypo = list(hypo)
        pool = hypo + [k for k in cands if not any(k is h for h in hypo)]
        for k in pool:
            if len(out) >= 3:
                break
            if k is best or k.pix is None or k.label in used or k.score < c.min_score - c.alt_margin:
                continue
            if taken[k.pix].mean() > 0.3:
                continue
            path = self._axis_path(k)
            if path is None:
                continue
            taken[k.pix] = True
            f = k.feats
            why = ("starts at the top of the picture" if f.get("top_start") else
                   "does not move like the floor" if (f.get("ground_motion") is not None
                                                       and f["ground_motion"] < c.motion_veto) else
                   "on the floor limit" if f.get("on_limit", 0) > 0.5 else
                   "second best" if k.score >= c.min_score else "weak")
            out.append({"path_m": [(round(float(x), 3), round(float(z), 3)) for x, z in path],
                        "score": round(float(k.score), 2), "p_tape": f.get("p_tape"), "why": why,
                        "ground_motion": f.get("ground_motion")})
        return out

    def _axis_path(self, cand, bins=8):
        """A blob as a short polyline on the floor (car frame), ordered from the car outwards: centres of slices
        along its main axis."""
        G = self._ground(cand, limit=500)
        if len(G) < 12:
            return None
        m = G.mean(0)
        ev, evec = np.linalg.eigh(np.cov((G - m).T) + 1e-9 * np.eye(2))
        a = (G - m) @ evec[:, 1]
        edges = np.linspace(a.min(), a.max() + 1e-9, bins + 1)
        idx = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, bins - 1)
        pts = [G[idx == i].mean(0) for i in range(bins) if np.count_nonzero(idx == i) >= 3]
        if len(pts) < 2:
            return None
        pts = np.array(pts)
        return pts if np.hypot(*pts[0]) <= np.hypot(*pts[-1]) else pts[::-1]

    # ------------------------------------------------------------------ learning
    def _colour_texture_width(self, img, hsv, L, mm, ring, win, contrast, rows, thick, cent):
        """Features that tell OUR tape from other bright things: colour against the floor next to it (a shoe sole,
        a painted line or a sticker has another colour), texture (tape is uniform), real width on the floor.
        (Masked means in the candidate's window: OpenCV does them in C, cheap on the Pi.)"""
        x0, y0, x1, y1 = win
        ring8 = ring.view(np.uint8)                       # ([P3] no copy: a bool array is bytes of 0 / 1)
        if not ring.any():
            ring8 = 1 - mm
        bgr_in = cv2.mean(img[y0:y1, x0:x1], mask=mm)[:3]
        bgr_fl = cv2.mean(img[y0:y1, x0:x1], mask=ring8)[:3]
        lab = cv2.cvtColor(np.array([[bgr_in, bgr_fl]], np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)
        m_in, sd_in = cv2.meanStdDev(L[y0:y1, x0:x1], mask=mm)
        l_in, l_sd = float(m_in[0, 0]), float(sd_in[0, 0])
        l_fl = cv2.mean(L[y0:y1, x0:x1], mask=ring8)[0]
        sat = cv2.mean(hsv[y0:y1, x0:x1], mask=mm)[1]
        width = 0.0
        if len(rows):
            k = int(np.argmax(rows))                     # the nearest part: best resolution
            u, v, t = float(cent[k][0]), float(rows[k]), float(thick[k])
            X, Z = self.cam.pixel_to_ground(np.array([u - t / 2, u + t / 2]), np.array([v, v]))
            if np.all(np.isfinite(X)) and np.all(np.isfinite(Z)):
                width = abs(float(X[1] - X[0]))
        tape_w = max(self.cfg.tape_width_m, 1e-3)
        return dict(step=round((l_in - l_fl) / max(contrast, 1.0), 3),
                    rel_light=round((l_in - l_fl) / max(l_fl, 8.0), 3), sat=round(sat / 255.0, 3),
                    da=round(lab[0, 1] - lab[1, 1], 2), db=round(lab[0, 2] - lab[1, 2], 2),
                    texture=round(l_sd / max(contrast, 1.0), 3),
                    log_width=round(math.log(max(width, 0.2 * tape_w) / tape_w), 3) if width else 0.0)

    def _learned_score(self, hand, feats):
        """Hand-made score, plus the colour memory, plus (if trained) the classifier's opinion."""
        c = self.cfg
        dist = self.colour.distance(feats) if c.colour_memory else 0.0
        feats["colour_dist"] = round(dist, 2)
        hand = float(hand) - 0.8 * float(np.clip((dist - 2.5) / 2.5, 0.0, 1.0))
        feats["hand"] = round(hand, 3)
        if c.model is None:
            return hand
        logit = c.model.logit(feats)
        feats["p_tape"] = round(1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0))), 3)
        learned = c.min_score + 0.6 * float(np.clip(logit, -8.0, 8.0))   # p = 0.5 sits exactly on the threshold
        w = float(np.clip(c.model_weight, 0.0, 1.0))
        return (1.0 - w) * hand + w * learned

    def _remember_colour(self, best, cands, shape):
        """Learn the tape colour only from unambiguous detections, so it cannot drift onto a reflection: the
        best candidate must be clearly better than any OTHER blob (its own trimmed copies do not count)."""
        c = self.cfg
        if not c.colour_memory or best.score < c.min_score + 1.0 or best.feats.get("glare", 0) > 0.1:
            return
        mine = np.zeros(shape, bool)
        mine[best.pix] = True
        rival = next((k for k in cands[1:] if k.pix is not None and mine[k.pix].mean() < 0.3), None)
        if rival is not None and best.score - rival.score < 1.0:
            return
        self.colour.update(best.feats)

    # ------------------------------------------------------------------ tracing along the tape
    def _ground(self, cand, limit=2500):
        """Floor coordinates (X right, Z ahead, metres) of a candidate's pixels (subsampled)."""
        ys, xs = cand.pix
        if ys.size > limit:
            idx = np.linspace(0, ys.size - 1, limit).astype(int)
            ys, xs = ys[idx], xs[idx]
        X, Z = self.cam.pixel_to_ground(xs.astype(np.float64), ys.astype(np.float64))
        ok = np.isfinite(X) & np.isfinite(Z) & (Z > 0) & (Z < 2.5)
        return np.stack([X[ok], Z[ok]], 1)

    def _trace_path(self, best, cands, W, H, top):
        """Walk along the tape on the floor: from its nearest point, step `step_w` tape widths ahead, re-centre on
        the tape pixels within `radius_w` tape widths, and turn with them (corners). Where the tape stops, look for
        another piece of tape straight ahead within `gap_max_m` (a hole in the tape) and jump to it. Also walks
        backwards from the start, in case the best piece is the one after a hole.

        Returns (points (n, 2) ordered near -> far, gaps [(s_start, s_end)] in metres along the path,
        end_in_view: True = the tape stops inside the picture, False = it leaves the picture), or None."""
        c = self.cfg
        P = self._ground(best)
        if len(P) < 10:
            return None
        z0 = P[:, 1].min()
        # [P] The walk is sized for the tape width. When the geometry is wrong the band measures 2-3x wider in
        # "metres" (first real runs): with a 4.5 cm radius the walk then wandered INSIDE the band, along its
        # wrinkles and its ragged end. Steps and radius grow with the measured width of the band.
        k = self._walk = float(np.clip(self._band_width_m(best) / max(c.tape_width_m, 1e-3), 1.0, 5.0))
        tw = self._unit()
        start = P[P[:, 1] < z0 + 1.0 * tw].mean(0)
        near = P[np.hypot(*(P - start).T) < 3.0 * tw]
        cov = np.cov((near - near.mean(0)).T) if len(near) >= 5 else np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        d0 = evec[:, 1] if ev[1] > 1.5 * ev[0] else np.array([0.0, 1.0])
        if d0[1] < 0 or (abs(d0[1]) < 1e-3 and (near.mean(0) - start) @ d0 < 0):
            d0 = -d0
        if abs(d0[1]) < 0.5:
            # [P3] a band running sideways (more than 60 deg off the car's axis: the leg after a sharp corner, along
            # the bottom of the picture): "ahead" by the sign of a tiny Z slope was a coin toss, and half the time
            # the path pointed back the way the line does not go. Near -> far = from the end nearer the car.
            proj = P @ d0
            if math.hypot(*P[int(np.argmax(proj))]) < math.hypot(*P[int(np.argmin(proj))]):
                d0 = -d0
        # Other candidates: pieces of tape after a hole must be SEPARATE blobs (not overlapping the best one);
        # a bigger blob that contains the best one (the best was cut out of it, e.g. a corner the row-by-row
        # trace could not follow) may extend it where it stops, if it is as crisp and glare-free.
        mine = np.zeros((H, W), bool)
        mine[best.pix] = True
        glare_max = max(0.5, best.feats.get("glare", 0.0) + 0.3)     # (a white tape can itself look like glare)
        others, parents = [], []
        for k in cands:
            if k is best or k.pix is None or k.feats.get("glare", 0.0) > glare_max:
                continue
            inside = float(mine[k.pix].mean())
            if inside < 0.1 and k.score >= c.gap_min_score and self._same_tape(k, best):
                others.append(k)
            elif (k.pix[0].size > 1.05 * best.pix[0].size and (inside > 0.3 or self._contains(k, best, (H, W)))
                  and k.feats.get("sharp", 0) >= 0.8 * best.feats.get("sharp", 0)
                  # [P2] compared on what they look like: without the perspective cue (a blob that turns a corner
                  # has no meaningful one, the straight piece cut out of it gets up to +1) nor the tracking bonus
                  # (the bigger blob reaches where the line was not seen yet)
                  and self._looks(k) >= self._looks(best) - 1.5):
                parents.append(k)
        extra = np.vstack([self._ground(k) for k in parents]) if parents else None
        used = self._used = {best.label}
        self._vertices, self._view = 0, (W, H, top)
        # [P2] does the tape come in at the bottom of the picture? (then its arrival at a vertex may be short)
        (_, v_start), = self.cam.ground_to_pixel(np.array([start[0]]), np.array([start[1]]))
        self._from_bottom = bool(np.isfinite(v_start) and v_start > 0.93 * H)
        fwd, gaps_f, why = self._march(start, d0, P, others, used, extra)
        back, gaps_b, _ = self._march(start, -d0, P, others, used, extra)
        pts = np.array(back[::-1] + [tuple(start)] + fwd)
        if len(pts) < 3:
            return None
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        gaps = []
        for a, b in gaps_b + gaps_f:
            ia = int(np.argmin(np.hypot(*(pts - a).T)))
            ib = int(np.argmin(np.hypot(*(pts - b).T)))
            gaps.append((round(float(min(s[ia], s[ib])), 3), round(float(max(s[ia], s[ib])), 3)))
        # does the tape end inside the picture, or does it continue out of it?
        inside = why == "no tape" and self._ends_in_view(pts[-1], pts[-1] - pts[-2])
        if inside and self._bright_beyond(pts[-1], pts[-1] - pts[-2]):
            inside = False      # [P2] the tape runs into a bright glow: its end is not seen, it may go on in there
        return pts, sorted(gaps), bool(inside)

    @staticmethod
    def _looks(k):
        """A candidate's score without the perspective cue and the tracking bonus (see the hand score)."""
        return k.score - k.feats.get("persp", 0.0) - 0.4 * k.feats.get("track", 0.0)

    @staticmethod
    def _contains(k, best, shape):
        """[P2] Does blob k contain most of `best` (best was cut out of it)? An L-shaped blob round a corner can be
        more than 3x the straight piece cut out of it: "30 % of k inside best" missed it, the walk then had no way
        round the corner (simulator, 90 deg corner after a hole)."""
        m = np.zeros(shape, bool)
        m[k.pix] = True
        return bool(m[best.pix].mean() > 0.8)

    def _bright_beyond(self, end, d_end):
        """[P2] Is the floor just past the tip of the tape (0.7-1.8 tape widths on, straight on and 30 deg either
        side) brighter than half-way between the floor next to the tape and the tape? Then the tape may go on into
        a glow of reflected light that swallows its contrast (simulator: an s-curve crossing a soft reflection was
        cut where the glow starts; five such frames in a row stopped the car, "end of line"). A real end is followed
        by plain floor. (Not aside: a corner the walk did not take is still reported as an end, as before - the
        tracking layer relies on that for its corner manoeuvre.)"""
        if getattr(self, "_bright", None) is None:
            return False
        L, l_floor, l_tape = self._bright
        if l_tape - l_floor < 10:
            return False
        tw = self._unit()
        d = np.asarray(d_end, float) / max(float(np.hypot(*d_end)), 1e-6)
        H, W = L.shape
        thr = 0.5 * (l_floor + l_tape)
        r = np.linspace(0.7, 1.8, 6) * tw
        for a in np.radians([0.0, -30.0, 30.0]):
            e = np.array([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)])
            Q = np.asarray(end, float) + r[:, None] * e
            uv = self.cam.ground_to_pixel(Q[:, 0], Q[:, 1])
            ok = np.all(np.isfinite(uv), axis=1)
            u, v = np.round(uv[ok, 0]).astype(int), np.round(uv[ok, 1]).astype(int)
            inside = (u >= 0) & (u < W) & (v >= getattr(self, "_r0", 0)) & (v < H)   # ([P3] processed rows only)
            if inside.sum() >= 4 and np.median(L[v[inside], u[inside]]) > thr:
                return True
        return False

    def _ends_in_view(self, end, d_end):
        """Would the tape, going on 1.2 tape widths past `end` in direction `d_end`, still be inside the picture (on
        the floor, nearer than 1 m)? If so and there is no tape there, the tape really ends in view."""
        W, H, top = self._view
        d_end = np.asarray(d_end, float) / max(float(np.hypot(*d_end)), 1e-6)
        probe = np.asarray(end, float) + 1.2 * self._unit() * d_end
        (u, v), = self.cam.ground_to_pixel(np.array([probe[0]]), np.array([probe[1]]))
        return bool(np.isfinite(u) and np.isfinite(v) and 0.03 * W < u < 0.97 * W
                    and top + 0.04 * H < v < 0.96 * H and probe[1] < 1.0)   # farther: too few pixels to be sure;
        #                                   ([P2] the bottom edge too: a sliver of tape along it may go on just below)

    def _cross_width(self, tape, L, path, top, half_w=2.4, step_w=0.04, gap_w=0.2):
        """[P2] Width of the tape ON THE FLOOR, measured across it: at each inner point of the traced path, a cut
        along the floor normal of the path is projected into the picture. Along the cut, the band is the run of
        samples brighter than half-way between the floor (the darker part of the cut) and the selected tape pixels
        (creases up to gap_w tape widths bridged; the cut spans +-half_w tape widths). Returns (median band width
        of the nearer half of the cuts in metres or None, partial, median width of the selected pixels alone or
        None).

        Why not a horizontal run of the selected pixels, as before: on a bend, or on a tape crossing the picture
        sideways, a row of pixels cuts the band at a slant (the old slant correction used the IMAGE angle; the slant
        that matters is the one on the floor); the selected blob is often only a sliver of the wide, wrinkled tape
        (cut along its creases); and a band that leaves the picture by its side or its corner (the car turning,
        frames 27-30 of session 104325) only shows part of its width. All three measured "a 1-2 cm wide band" with
        the correct geometry, and were vetoed once it was trusted. `partial` = fewer than two cuts end on the floor
        on both sides (the band runs out of the picture or above the floor limit): the width is then only a lower
        bound, never proof of a too-thin band. The selected pixels alone are a lower bound of the band (proof of a
        too-WIDE band, without counting a glow attached to the tape)."""
        self._width_view_deg = None
        H, W = tape.shape
        P = np.asarray(path, float)
        if len(P) < 3:
            return None, False, None
        s_along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        n_s = int(round(half_w / step_w))
        gap = int(round(gap_w / step_w))
        tw = self._unit()                              # (x the walk scale: a band 2-3x too wide, a wrong geometry)
        offs = np.arange(-n_s, n_s + 1) * step_w * tw
        bands, cores, cuts, views = [], [], [], []
        # inner points only (the two ends of the path: the tape's own end, or the picture's), nearest first, until
        # the nearer half of them gave a whole cut (best resolution, and about half the cost)
        w1 = float(self.cfg.tape_width_m)              # (the end caps: one tape width, not scaled)
        inner = [i for i in range(1, len(P) - 1)
                 if s_along[i] >= 0.4 * w1 and s_along[-1] - s_along[i] >= 0.4 * w1]
        need = max(2, (len(inner) + 1) // 2)
        # [P3] every cut projected in one call (the loop below usually stops after half of them)
        idx = np.array(inner, int)
        dd = P[idx + 1] - P[idx - 1] if len(inner) else np.zeros((0, 2))
        nds = np.hypot(dd[:, 0], dd[:, 1])
        normal = np.stack([-dd[:, 1], dd[:, 0]], 1) / np.maximum(nds, 1e-12)[:, None]
        Qs = P[idx][:, None, :] + offs[None, :, None] * normal[:, None, :]
        uvs = self.cam.ground_to_pixel(Qs[..., 0].ravel(), Qs[..., 1].ravel()).reshape(len(inner), offs.size, 2) \
            if len(inner) else None
        if len(inner):
            # (the samples of every cut at once: rounded pixels, inside the floor part, on the tape, brightness)
            fin = np.all(np.isfinite(uvs), axis=(1, 2))
            U = np.round(np.nan_to_num(uvs[..., 0])).astype(int)
            V_ = np.round(np.nan_to_num(uvs[..., 1])).astype(int)
            INS = (U >= 1) & (U < W - 1) & (V_ >= max(top, 0) + 1) & (V_ < H - 1)
            Uc, Vc = np.where(INS, U, 0), np.where(INS, V_, 0)
            ONT = INS & tape[Vc, Uc]
            LV = np.where(INS, L[Vc, Uc], 0).astype(np.float32)
            n_in = INS.sum(1)
        for n_i, i in enumerate(inner):
            if len(cuts) - sum(cuts) >= need:
                break
            if nds[n_i] < 1e-6:
                continue
            if not fin[n_i]:
                continue
            inside = INS[n_i]
            if n_in[n_i] < 10:
                continue
            on_t = ONT[n_i]
            lo, hi = self._run(on_t, n_s, gap)
            if lo is None:
                continue
            lv = LV[n_i]
            l_tape = float(np.median(lv[lo:hi + 1][on_t[lo:hi + 1]]))
            l_floor = float(np.percentile(lv[inside], 20))
            band = on_t | (inside & (lv >= 0.5 * (l_tape + l_floor)))
            blo, bhi = self._run(band, lo, gap)
            cores.append((hi - lo + 1) * step_w * tw)
            bands.append((bhi - blo + 1) * step_w * tw)
            views.append(math.degrees(math.atan2(self.cam.height_m, max(float(np.hypot(*P[i])), 1e-3))))
            cuts.append(bool(blo == 0 or bhi == offs.size - 1 or not inside[blo - 1] or not inside[bhi + 1]))
        if not bands:
            return None, False, None
        bands, cores, cuts = np.array(bands), np.array(cores), np.array(cuts)
        self._width_view_deg = float(np.median(views[:need]))      # how steeply the cuts were seen (Perception)
        core = float(np.median(cores[:need])) if len(cores) >= 2 else None
        if np.count_nonzero(~cuts) >= 2:
            return float(np.median(bands[~cuts][:need])), False, core
        return (float(np.median(bands[:need])) if len(bands) >= 2 else None), True, core

    @staticmethod
    def _run(on, c, gap):
        """The run of True samples around index c (or the nearest True one), bridging holes of up to `gap`
        samples: (first, last) index, or (None, None)."""
        if not on[c]:
            idx = np.flatnonzero(on)
            if idx.size == 0 or abs(int(idx[np.argmin(np.abs(idx - c))]) - c) > gap:
                return None, None
            c = int(idx[np.argmin(np.abs(idx - c))])
        idx = np.flatnonzero(on)
        k = int(np.searchsorted(idx, c))
        lo = hi = k
        while lo > 0 and idx[lo] - idx[lo - 1] <= gap + 1:
            lo -= 1
        while hi < idx.size - 1 and idx[hi + 1] - idx[hi] <= gap + 1:
            hi += 1
        return int(idx[lo]), int(idx[hi])

    def _band_width_m(self, cand):
        """Width of a blob on the floor (metres, with the current camera model) at its widest place: the biggest
        circle that fits inside it (distance transform), its horizontal diameter put on the floor. 0 if unknown."""
        ys, xs = cand.pix
        x0, y0 = int(xs.min()), int(ys.min())
        m = np.zeros((int(ys.max()) - y0 + 3, int(xs.max()) - x0 + 3), np.uint8)
        m[ys - y0 + 1, xs - x0 + 1] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))       # (wrinkles)
        d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        _, r, _, (cx, cy) = cv2.minMaxLoc(d)
        u, v = cx + x0 - 1, cy + y0 - 1
        X, Z = self.cam.pixel_to_ground(np.array([u - r, u + r], float), np.array([v, v], float))
        return abs(float(X[1] - X[0])) if np.all(np.isfinite(X)) else 0.0

    def _march(self, p, d, pool, others, used, extra=None):
        c = self.cfg
        p, d = np.asarray(p, float), np.asarray(d, float)
        pts, gaps, length, trail = [], [], 0.0, [p]
        trail_xy, nt = np.empty((128, 2)), 1         # [P3] the trail as an array too (the U-turn test, every step)
        trail_xy[0] = p
        cos_max_turn = math.cos(math.radians(75))
        vertex_at, vertex_len, vertex_why = None, 0.0, None   # [P2] right after the last sharp vertex taken
        leg_min = 3.0 * c.tape_width_m     # (times the walk scale) a zigzag leg, not a crease of a wide band

        def stop(why):
            # a sharp vertex is only kept when the walk really went on along the exit leg: at least 3 tape widths,
            # or until the leg leaves the picture
            if vertex_at is not None and length - vertex_len < leg_min * getattr(self, "_walk", 1.0) and not (
                    len(pts) - vertex_at >= 1 and not self._ends_in_view(pts[-1], d)):
                del pts[vertex_at - 1:]
                return pts, gaps, vertex_why        # (the walk ends at the vertex, as without this search)
            return pts, gaps, why

        tw = self._unit()
        grid = None
        while length < c.path_max_m:
            k = getattr(self, "_walk", 1.0)
            q = p + c.step_w * tw * d
            # [P3] only the pool points in the grid cells around q (a cell is the search radius): the same points,
            # in the same order, as testing the whole pool (2500+ points, up to 80 steps per walk)
            if grid is None or grid[0] is not pool:
                grid = (pool, _PointGrid(pool, c.radius_w * tw))
            sub = grid[1].near(q)
            pts_near = pool[sub]
            sel = (np.hypot(*(pts_near - q).T) < c.radius_w * tw) & ((pts_near - p) @ d > 0.2 * tw)
            why = None
            n_sel = np.count_nonzero(sel)
            if n_sel >= 3:
                nxt = pts_near[sel].sum(0) / n_sel          # (= .mean(0), bit for bit, without its overhead)
                step = nxt - p
                n = math.hypot(float(step[0]), float(step[1]))
                if n < 0.16 * tw:
                    why = "no tape"
                elif step @ d < cos_max_turn * n:
                    why = "turned back"
                elif len(trail) > 4 and float(np.min(np.hypot(*(trail_xy[:nt - 3] - nxt).T))) < 0.5 * tw:
                    why = "turned back"     # [P2] back onto its own track: a U-turn round the tip of a wide band
                else:
                    p, d, length = nxt, step / n, length + n
                    pts.append(tuple(p))
                    trail.append(p)
                    if nt == len(trail_xy):
                        trail_xy = np.vstack([trail_xy, np.empty_like(trail_xy)])
                    trail_xy[nt], nt = p, nt + 1
                    continue
            if extra is not None:   # the bigger blob around the best one continues here (a corner; [P2] also when
                #                     the step came out too short or turned back: retry with it)
                pool, extra = np.vstack([pool, extra]), None
                continue
            if why is None:
                # where the tape stops, aim the search along the last ~2 tape widths (the very last step is noisy)
                back = next((q for q in reversed(trail) if math.hypot(*(p - q)) >= 2.0 * tw), trail[0])
                dg = p - back
                dg = dg / math.hypot(*dg) if math.hypot(*dg) > 0.4 * tw else d
                jump = self._gap_ahead(p, dg, others, used) if len(gaps) < self.MAX_JUMPS else None
                if jump is not None and jump[2][1] <= self.MAX_JUMP_Z:
                    cand, G, entry = jump
                    used.add(cand.label)
                    pool = np.vstack([pool, G])
                    n = math.hypot(*(entry - p))
                    gaps.append((p.copy(), entry.copy()))
                    d = (entry - p) / max(n, 1e-6)
                    p, length = entry, length + n
                    pts.append(tuple(p))
                    trail.append(p)
                    if nt == len(trail_xy):
                        trail_xy = np.vstack([trail_xy, np.empty_like(trail_xy)])
                    trail_xy[nt], nt = p, nt + 1
                    continue
                why = "no tape"
            # [P2] a sharp vertex of the same tape (zigzag)? Its exit leg is right next to the arrival leg
            arrived = length - vertex_len if vertex_at is not None else length
            # (the arrival must be a leg, 2 tape widths, not a crease of a wide band - unless it comes in at the
            #  bottom of the picture: the vertex is near the car, the picture shows no more of the arrival leg)
            need_in = (1.0 if vertex_at is None and getattr(self, "_from_bottom", False) else 2.0) * c.tape_width_m * k
            if self._vertices >= self.MAX_VERTICES or arrived < need_in:
                return stop(why)
            # (the exit leg may be a separate piece of the same tape: cut from the corner along a crease)
            near = [o for o in others if o.label not in used and len(self._ground_of(o))
                    and float(np.min(np.hypot(*(self._ground_of(o) - p).T))) < 2.5 * c.tape_width_m * k]
            turn = self._vertex_exit(p, d, np.vstack([pool] + [o._ground for o in near]) if near else pool, trail, k)
            if turn is None:
                return stop(why)
            used.update(o.label for o in near)
            entry, d, pool = turn
            self._vertices += 1
            length += math.hypot(*(entry - p))
            p = entry
            pts.append(tuple(p))
            trail = [p]
            trail_xy[0], nt = p, 1
            vertex_at, vertex_len, vertex_why = len(pts), length, why
        return stop("far")

    def _vertex_exit(self, p, d, pool, trail, k):
        """[P2] The walk stopped at p, heading d: is this a SHARP vertex of the same tape (a 120 deg zigzag) rather
        than its end? The walk cannot turn more than 75 deg in one step and only looks ahead, so on the simulator's
        120 deg zigzag it reported the tape ENDING at the vertex (end_in_view: the car stopped, "end of line").
        Look around the vertex in a ring of 0.9 - 2.5 tape widths, among the tape's OWN floor points (the blob the
        walk follows: a reflection elsewhere in the picture is not in it), leaving out the band of the arrival leg:
        what is left must be one tape-wide leg (not a wide glow, not a few stray pixels) pointing neither straight
        on (the walk would have followed it) nor straight back. Returns (entry point on the exit leg, its
        direction, the pool without the arrival leg - so the walk cannot come back along it) or None."""
        w = self.cfg.tape_width_m * k
        dist = np.hypot(*(pool - p).T)
        arrival = np.array(trail[-10:]) if len(trail) >= 3 else np.array([p - 4.0 * w * d, p])
        # (the walk may run off-centre) [P3] measured only for the points that can be that close: the arrival leg
        # lies within reach_ of p
        reach_ = float(np.max(np.hypot(*(arrival - p).T))) + 1.0 * w
        close_ = np.flatnonzero(dist <= reach_ + 1e-9)
        on_arrival = np.zeros(len(pool), bool)
        on_arrival[close_] = self._dist_to_polyline(pool[close_], arrival) < 1.0 * w
        # [P3] the arrival direction is that of the last ~2 tape widths of the walk, not of its very last step: in
        # the filled outer corner of a wide vertex the last step veers towards the corner (the whole tape is a
        # candidate since the reflection-proof floor level; before, its middle was missing) and the exit leg then
        # looked like "straight back". And the ring from 0.9 tape widths out; if what is left there is too wide,
        # from 1.6 out (the corner fill lies close to the vertex, the exit leg goes on beyond).
        back = next((q for q in reversed(trail) if math.hypot(*(p - q)) >= 2.0 * w), trail[0] if trail else p)
        dl = np.asarray(p, float) - np.asarray(back, float)
        nl = math.hypot(*dl)
        d = dl / nl if nl > 0.5 * w else d
        for inner in (0.9, 1.6):
            ring = (dist > inner * w) & (dist < 2.5 * w)
            n_ring = int(np.count_nonzero(ring))
            if n_ring < 8:
                return None
            exit_pts = pool[ring & ~on_arrival]
            if len(exit_pts) < 8 or len(exit_pts) < 0.1 * n_ring:
                return None
            e = exit_pts.mean(0) - p
            ne = math.hypot(*e)
            if ne < 0.5 * w:
                return None
            e = e / ne
            if e @ d > math.cos(math.radians(30)) or -(e @ d) > math.cos(math.radians(20)):
                return None
            lat = (exit_pts - p) @ np.array([-e[1], e[0]])
            if np.percentile(lat, 90) - np.percentile(lat, 10) <= 1.8 * w:
                return exit_pts.mean(0), e, pool[~on_arrival]
        return None                       # a wide blob, not a tape leg

    @staticmethod
    def _dist_to_polyline(X, T):
        """Distance of points X (n, 2) to the polyline T (m, 2)."""
        best = np.hypot(*(X - T[-1]).T)
        for a, b in zip(T[:-1], T[1:]):
            ab = b - a
            L2 = float(ab @ ab)
            if L2 < 1e-12:
                continue
            t = np.clip(((X - a) @ ab) / L2, 0.0, 1.0)
            best = np.minimum(best, np.hypot(*(X - a - t[:, None] * ab).T))
        return best

    @staticmethod
    def _same_tape(k, best):
        """Could this blob be more of the same tape (after a hole)? Same width on the floor, same colour and
        brightness against the floor, not a streak of constant width (reflections of chair and table legs line up with the
        tape surprisingly often, but their width does not shrink with distance: perspective)."""
        f, b = k.feats, best.feats
        if f.get("persp", 0.0) < -0.2:
            return False
        if b.get("log_width", 0.0) and f.get("log_width", 0.0) and abs(f["log_width"] - b["log_width"]) > 0.55:
            return False
        if abs(f.get("da", 0.0) - b.get("da", 0.0)) > 7 or abs(f.get("db", 0.0) - b.get("db", 0.0)) > 7:
            return False
        rl_k, rl_b = f.get("rel_light", 0.0), b.get("rel_light", 0.0)
        if rl_b > 0.05 and not (0.45 * rl_b <= rl_k <= 2.2 * rl_b):
            return False
        return f.get("sharp", 0.0) >= 0.6 * b.get("sharp", 0.0)

    def _unit(self):
        """[P2] The length unit of the trace: one tape width (tape_width_m, from the Param tape_width_cm) times the
        walk scale (a band that measures 2-3x too wide with a wrong geometry). Nothing in the trace assumes a 5 cm
        tape: the team's tape is 3 cm."""
        return float(self.cfg.tape_width_m) * float(getattr(self, "_walk", 1.0))

    def _ground_of(self, cand):
        """A candidate's floor points (subsampled), computed once."""
        if not hasattr(cand, "_ground"):
            cand._ground = self._ground(cand, limit=800)
        return cand._ground

    def _gap_ahead(self, p, d, others, used):
        """The nearest other candidate lying straight ahead within gap_max_m (a cone that widens a little)."""
        c = self.cfg
        tw = float(c.tape_width_m)      # (one tape width, NOT times the walk scale: as tuned on the real runs)
        best = None
        for k in others:
            if k.label in used:
                continue
            if not hasattr(k, "_ground"):
                k._ground = self._ground(k, limit=800)
            G = k._ground
            if len(G) < 5:
                continue
            rel = G - p
            along = rel @ d
            lat = np.abs(rel @ np.array([-d[1], d[0]]))
            sel = (along > 0.1 * tw) & (along < c.gap_max_m) & (lat < 0.6 * tw + 0.35 * along)
            if sel.sum() < 3:
                continue
            a_min = float(along[sel].min())
            if best is None or a_min < best[0]:
                entry = G[sel & (along < a_min + 0.8 * tw)].mean(0)
                best = (a_min, k, G, entry)
        return None if best is None else best[1:]


def draw_tape(frame, m: LineMeasurement, show_candidates=False):
    from .line_detector import put_text
    if show_candidates and getattr(m, "candidates", None):
        sc = m.scale
        for cnd in m.candidates[:8]:
            if cnd.contour is None:
                continue
            col = (0, 255, 0) if cnd.score >= 0.9 else (0, 0, 255)
            cc = (cnd.contour * sc).astype(np.int32)
            cv2.drawContours(frame, [cc], -1, col, 1)
            x, y = cc[:, 0, 0].min(), cc[:, 0, 1].min()
            put_text(frame, f"{cnd.score:.1f}", (int(x), int(y) + 12), col, 0.4)
    if getattr(m, "contours", None):
        overlay = frame.copy()
        cv2.drawContours(overlay, m.contours[:1], -1, (0, 255, 0), -1)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    if m.points_px:
        pts = np.array(m.points_px, np.int32)
        cv2.polylines(frame, [pts], False, (0, 255, 255), 3)
    return frame

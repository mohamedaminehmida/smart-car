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
    step_m: float = 0.03
    radius_m: float = 0.045
    path_max_m: float = 1.4
    # --- learning ------------------------------------------------------------------------------
    model: object = None              # TapeClassifier (car/tape_model.py) or None = hand-made score only
    model_weight: float = 0.7         # 0 = hand-made score, 1 = learned score only
    colour_memory: bool = True        # remember the tape colour while driving


@dataclass
class Candidate:
    label: int
    score: float
    feats: dict
    contour: np.ndarray
    pix: Optional[tuple] = None       # (rows, cols) of its pixels at the processing resolution


class TapeDetector:
    MAX_JUMPS = 3           # holes jumped along one line
    MAX_JUMP_Z = 1.2        # m: farther away a "piece after a hole" is too few pixels to trust

    def __init__(self, camera: CameraModel, cfg: Optional[TapeConfig] = None):
        self.camera = camera
        self.cfg = cfg or TapeConfig()
        self.prev_mask = None
        self.h_est = []            # horizon estimates from confident detections
        self.last_cands: List[Candidate] = []
        from .tape_model import TapeColourMemory
        self.colour = TapeColourMemory()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _floor_level(L, top, blocks_x=8, blocks_y=6, pct=25):
        H, W = L.shape
        y0 = top
        ys = np.linspace(y0, H, blocks_y + 1).astype(int)
        xs = np.linspace(0, W, blocks_x + 1).astype(int)
        grid = np.zeros((blocks_y, blocks_x), np.float32)
        for i in range(blocks_y):
            for j in range(blocks_x):
                # each block also looks at its neighbours (window 3x wider) for stability
                xa, xb = xs[max(j - 1, 0)], xs[min(j + 2, blocks_x)]
                grid[i, j] = np.percentile(L[ys[i]:ys[i + 1], xa:xb], pct)
        bg = np.zeros((H, W), np.float32)
        bg[y0:] = cv2.resize(grid, (W, H - y0), interpolation=cv2.INTER_LINEAR)
        return bg

    def horizon_row(self, H):
        c = self.cfg
        if c.horizon is not None:
            return c.horizon * H
        return self.cam.horizon_v()

    @staticmethod
    def _profile(ys, xs, nb=8):
        """Thickness profile along the main axis: (mean row, thickness) per bin."""
        P = np.stack([xs, ys], 1).astype(np.float64)
        m = P.mean(0)
        cov = np.cov((P - m).T) + 1e-6 * np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        ax = evec[:, 1]
        perp = np.array([-ax[1], ax[0]])
        a = (P - m) @ ax
        p = (P - m) @ perp
        # vectorised per-bin statistics (one sort instead of one per bin)
        span = a.max() - a.min() + 1e-9
        bi = np.clip(((a - a.min()) / span * nb).astype(int), 0, nb - 1)
        order = np.lexsort((p, bi))
        ps = p[order]
        counts = np.bincount(bi, minlength=nb)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        sy = np.bincount(bi, weights=P[:, 1], minlength=nb)
        sx = np.bincount(bi, weights=P[:, 0], minlength=nb)
        rows, thick, cent = [], [], []
        for i in range(nb):
            cnt = counts[i]
            if cnt < 8:
                continue
            st = starts[i]
            rows.append(sy[i] / cnt)
            thick.append(ps[st + int(0.95 * (cnt - 1))] - ps[st + int(0.05 * (cnt - 1))] + 1)
            cent.append((sx[i] / cnt, sy[i] / cnt))
        length = a.max() - a.min()
        return np.array(rows), np.array(thick), np.array(cent), length, ax

    @staticmethod
    def _trace_from_bottom(comp, hv, g_peak, min_rows=12):
        """Follow a tape from the bottom row upwards. Expected width at row v:
        k * (v - horizon), k learned on the first rows. Wider runs (glow attached) are
        trimmed on their blurred side; the trace stops when the tape is lost."""
        H, W = comp.shape
        ys = np.nonzero(comp.any(1))[0]
        if ys.size < min_rows:
            return None
        out = np.zeros_like(comp)
        prev_c, k, widths, misses = None, None, [], 0
        for v in range(ys.max(), ys.min() - 1, -1):
            row = comp[v]
            on = np.r_[0, row.astype(np.int8), 0]
            st, en = np.nonzero(np.diff(on) == 1)[0], np.nonzero(np.diff(on) == -1)[0]
            if st.size == 0:
                misses += 1
                if misses > 4:
                    break
                continue
            centres = (st + en) / 2
            i = int(np.argmin(np.abs(centres - prev_c))) if prev_c is not None else int(np.argmax(en - st))
            a, b = int(st[i]), int(en[i])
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
        return out if out.sum() > 0 else None

    # ------------------------------------------------------------------ main
    def detect(self, frame) -> LineMeasurement:
        c = self.cfg
        self._pieces = {}          # sub-blobs created by splitting merged candidates
        H0, W0 = frame.shape[:2]
        s = c.proc_height / H0
        img = cv2.resize(frame, (max(8, int(W0 * s)), c.proc_height), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        self.cam = self.camera.for_size(W, H)
        if c.white_balance:
            img = gray_world(img)
        L = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)          # brightness (faster than Lab)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        glare = glare_map(img, hsv)

        # floor = below the horizon (estimated from previous detections if not calibrated)
        hv = self.horizon_row(H)
        if c.horizon is None and len(self.h_est) >= 5:
            hv = float(np.median(self.h_est[-30:]))
        top = int(np.clip(hv + c.horizon_margin * H, 0, H - 10))

        # local FLOOR brightness = 25th percentile in blocks (the floor is the darker part:
        # the tape and the reflections can cover up to 3/4 of a block without biasing it)
        bg = self._floor_level(L, top)
        loc = L.astype(np.int16) - bg.astype(np.int16)
        cand = (loc > c.contrast_min) & (hsv[..., 1] < c.s_max)
        cand[:top] = False

        Lf = L.astype(np.float32)
        g = np.hypot(cv2.Sobel(Lf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lf, cv2.CV_32F, 0, 1, ksize=3)) / 8
        # cut the mask along SHARP edges: the tape keeps a crisp border even where it
        # crosses a reflection glow, so it gets separated from the (blurred) glow
        edges = cv2.Canny(cv2.GaussianBlur(L, (3, 3), 0), 40, 90)
        cand &= cv2.dilate(edges, np.ones((2, 2), np.uint8)) == 0
        cand = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        g_peak = cv2.dilate(g, np.ones((5, 5), np.uint8))       # strongest edge nearby
        floorlike = ((np.abs(loc) < 18) & (hsv[..., 1] < 70)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        min_area = c.min_area_frac * W * H
        # candidate list; a large blob may be "tape + glow" merged: the tape is the
        # uniformly brighter part -> also try its upper brightness class (Otsu split)
        labels = labels.astype(np.int32)
        next_label = n
        comp_ids = []
        for j in range(1, n):
            if stats[j, 4] < min_area:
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
            traced = self._trace_from_bottom(labels == j, hv, g_peak) if len(comp_ids) < 60 else None
            if traced is not None and traced.sum() >= min_area:
                ys_t, xs_t = np.nonzero(traced)
                comp_ids.append(("split", j, (0, 0), traced))
        cands = []
        for cid in comp_ids:
            if isinstance(cid, tuple):
                _, parent, (x, y), piece = cid
                ys, xs = np.nonzero(piece)
                ys, xs = ys + y, xs + x
                j = next_label
                next_label += 1
                full = np.zeros((H, W), bool)
                full[ys, xs] = True
                self._pieces[j] = full
            else:
                j = cid
                x, y, bw, bh, area = stats[j]
                ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == j)
                ys, xs = ys + y, xs + x
            contrast = float(np.median(loc[ys, xs]))
            # work in a small window around the candidate (much faster than full-image ops)
            m8 = 9
            x0, x1 = max(int(xs.min()) - m8, 0), min(int(xs.max()) + m8 + 1, W)
            y0, y1 = max(int(ys.min()) - m8, 0), min(int(ys.max()) + m8 + 1, H)
            mm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            mm[ys - y0, xs - x0] = 1
            # 1. edge sharpness (border pixels not on the image border / horizon cut)
            border = cv2.morphologyEx(mm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            rows_abs = np.arange(y0, y1)[:, None]
            cols_abs = np.arange(x0, x1)[None, :]
            border &= (rows_abs >= top + 2) & (rows_abs < H - 2) & (cols_abs >= 2) & (cols_abs < W - 2)
            if border.sum() < 10:
                continue
            sharp = float(np.percentile(g_peak[y0:y1, x0:x1][border], 50)) / max(contrast, 1)
            # surroundings: tape lies ON the floor, so a ring around it looks like floor
            ring = (cv2.dilate(mm, np.ones((15, 15), np.uint8)) > 0) & (mm == 0) & (rows_abs >= top)
            surround = float(floorlike[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0
            if sharp < 0.08 or surround < 0.1:
                continue          # cannot become the tape: skip the costly shape analysis
            side = float(((xs < 0.03 * W) | (xs > 0.97 * W)).mean())
            # 2. perspective: thickness should shrink towards the horizon
            rows, thick, cent, length, ax = self._profile(ys, xs)
            persp = 0.0
            if len(rows) >= 4:
                lo, hi = np.argmax(rows), np.argmin(rows)        # nearest bin, farthest bin
                expect = (rows[lo] - hv) / max(rows[hi] - hv, 1.0)
                near_half = rows >= np.median(rows)
                if expect > 1.4 and near_half.any() and (~near_half).any():   # (both halves non-empty: no NaN)
                    r = (np.median(thick[near_half]) /
                         max(np.median(thick[~near_half]), 1.0))
                    rexp = math.sqrt(expect)    # halves: compare centres of the two halves
                    persp = float(np.clip(1 - abs(math.log(max(r, 0.2)) - math.log(rexp)) / math.log(rexp), -1, 1))
            thick_med = float(np.median(thick)) if len(thick) else 1.0
            elong = length / max(thick_med, 1.0)
            # 3. glare, 4. anchoring, 5. tracking
            glare_frac = float((glare[ys, xs] > 0.5).mean())
            anchor = float(ys.max() / H)
            track = 0.0
            if self.prev_mask is not None:
                track = float(self.prev_mask[ys, xs].mean())
            vertical = abs(ax[0]) < 0.1   # exactly vertical streak in the image
            extra = self._colour_texture_width(img, hsv, L, mm, ring, (x0, y0, x1, y1), contrast, rows, thick, cent)
            hand = (1.6 * np.clip((sharp - 0.15) / 0.15, -1, 1)
                     + 1.2 * np.clip((surround - 0.45) / 0.25, -1, 1)
                     - 2.5 * (side > 0.3)
                     + 1.0 * persp
                     + 1.0 * np.clip((anchor - 0.5) / 0.4, -1, 1)
                     + 0.5 * np.clip((elong - 2) / 4, -1, 1)
                     + 1.0 * np.clip((length / H - 0.2) / 0.2, -1, 1)     # the tape is LONG
                     - 2.0 * glare_frac
                     + 0.4 * track
                     - (0.4 if vertical and anchor < 0.8 else 0.0))
            feats = dict(sharp=round(sharp, 3), persp=round(persp, 2), anchor=round(anchor, 2),
                         elong=round(elong, 1), glare=round(glare_frac, 2), track=round(track, 2),
                         contrast=round(contrast, 1), surround=round(surround, 2),
                         length=round(length / H, 2))
            feats.update(extra, side=round(side, 2), vertical=float(vertical),
                         log_elong=round(math.log(max(elong, 1.0)), 3))
            score = self._learned_score(hand, feats)
            if not math.isfinite(score):
                continue          # a degenerate blob (e.g. one row): never let a NaN reach the pilot
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x0, y0))
            cands.append(Candidate(j, float(score), feats, max(cnts, key=cv2.contourArea) if cnts else None,
                                   (ys, xs)))
        cands.sort(key=lambda k_: -k_.score)
        self.last_cands = cands

        meas = LineMeasurement(False)
        meas.mask = cand
        meas.loc, meas.img = loc, img          # (integration) kept for the live views
        meas.candidates = cands
        meas.scale = 1 / s
        if not cands or cands[0].score < c.min_score:
            self.prev_mask = None
            self._quality(meas, loc, hsv, edges, glare, top, None, cands, None)
            return meas
        best = cands[0]
        self._remember_colour(best, cands, (H, W))
        tape = (labels == best.label) if best.label < n else self._pieces[best.label]
        # tracking memory: slightly dilated mask of the tape
        self.prev_mask = cv2.dilate(tape.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        meas.tape_mask = tape
        self._quality(meas, loc, hsv, edges, glare, top, tape, cands, best)
        meas.contours = [(cc.contour * (1 / s)).astype(np.int32) for cc in cands
                         if cc.score >= c.min_score and cc.contour is not None]

        # centre line: from the bottom of the tape upwards, one point per band of rows,
        # using the run of tape pixels closest to the previous point
        ys, xs = np.nonzero(tape)
        pts = []
        prev = None
        y_hi, y_lo = ys.max(), ys.min()
        nb = 12
        for i in range(nb):
            r1 = y_hi - i * (y_hi - y_lo + 1) / nb
            r0 = y_hi - (i + 1) * (y_hi - y_lo + 1) / nb
            sel = (ys <= r1) & (ys > r0)
            if sel.sum() < 5:
                continue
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
            rows_w = [np.ptp(xs[ys == r]) + 1 for r in range(int(fy), min(int(fy) + 15, H)) if (ys == r).any()]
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
                        self.cam = self.camera.for_size(W, H)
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
        meas.gaps_m, meas.end_in_view, meas.path_m = [], None, None
        if c.trace and meas.found:
            traced = self._trace_path(best, cands, W, H, top)
            if traced is not None:
                path, meas.gaps_m, meas.end_in_view = traced
                meas.path_m = path
                meas.points_m = [tuple(map(float, q)) for q in path]
                uv = self.cam.ground_to_pixel(path[:, 0], path[:, 1])
                meas.points_px = [(float(u) / s, float(v) / s) for u, v in uv]
                meas.visible_until_m = float(path[:, 1].max())

        # horizon self-estimate: where the tape width would become zero
        rows, thick, _, _, _ = self._profile(ys, xs)
        if len(rows) >= 5 and np.ptp(rows) > 0.25 * H:
            a, b = np.polyfit(rows, thick, 1)
            if a > 0.05:
                v0 = -b / a
                if -0.2 * H < v0 < ys.min():
                    self.h_est.append(float(v0))
        return meas

    def _quality(self, meas, loc, hsv, edges, glare, top, tape, cands, best):
        """[C2] image quality for the gaze controller: meas.clutter, meas.glare_frac (0..1), see image_quality.py."""
        c = self.cfg
        meas.clutter, meas.glare_frac, meas.quality = measure_quality(loc, hsv[..., 1], edges, glare, top,
                                                                      c.contrast_min, c.s_max, tape, cands, best)

    # ------------------------------------------------------------------ learning
    def _colour_texture_width(self, img, hsv, L, mm, ring, win, contrast, rows, thick, cent):
        """Features that tell OUR tape from other bright things: colour against the floor next to it (a shoe sole,
        a painted line or a sticker has another colour), texture (tape is uniform), real width on the floor.
        (Masked means in the candidate's window: OpenCV does them in C, cheap on the Pi.)"""
        x0, y0, x1, y1 = win
        ring8 = ring.astype(np.uint8)
        if not ring8.any():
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
        return dict(rel_light=round((l_in - l_fl) / max(l_fl, 8.0), 3), sat=round(sat / 255.0, 3),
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
        """Walk along the tape on the floor: from its nearest point, step `step_m` ahead, re-centre on the tape
        pixels within `radius_m`, and turn with them (corners). Where the tape stops, look for another piece of
        tape straight ahead within `gap_max_m` (a hole in the tape) and jump to it. Also walks backwards from the
        start, in case the best piece is the one after a hole.

        Returns (points (n, 2) ordered near -> far, gaps [(s_start, s_end)] in metres along the path,
        end_in_view: True = the tape stops inside the picture, False = it leaves the picture), or None."""
        c = self.cfg
        P = self._ground(best)
        if len(P) < 10:
            return None
        z0 = P[:, 1].min()
        start = P[P[:, 1] < z0 + 0.05].mean(0)
        near = P[np.hypot(*(P - start).T) < 0.15]
        cov = np.cov((near - near.mean(0)).T) if len(near) >= 5 else np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        d0 = evec[:, 1] if ev[1] > 1.5 * ev[0] else np.array([0.0, 1.0])
        if d0[1] < 0 or (abs(d0[1]) < 1e-3 and (near.mean(0) - start) @ d0 < 0):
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
            elif (k.pix[0].size > 1.05 * best.pix[0].size and inside > 0.3
                  and k.feats.get("sharp", 0) >= 0.8 * best.feats.get("sharp", 0)
                  and k.score >= best.score - 1.5):
                parents.append(k)
        extra = np.vstack([self._ground(k) for k in parents]) if parents else None
        used = {best.label}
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
        end, d_end = pts[-1], pts[-1] - pts[-2]
        d_end = d_end / max(np.hypot(*d_end), 1e-6)
        probe = end + 0.06 * d_end
        (u, v), = self.cam.ground_to_pixel(np.array([probe[0]]), np.array([probe[1]]))
        inside = (why == "no tape" and np.isfinite(u) and np.isfinite(v) and 0.03 * W < u < 0.97 * W
                  and top + 0.04 * H < v < H and probe[1] < 1.0)     # farther: too few pixels to be sure
        return pts, sorted(gaps), bool(inside)

    def _march(self, p, d, pool, others, used, extra=None):
        c = self.cfg
        p, d = np.asarray(p, float), np.asarray(d, float)
        pts, gaps, length, trail = [], [], 0.0, [p]
        cos_max_turn = math.cos(math.radians(75))
        while length < c.path_max_m:
            q = p + c.step_m * d
            rel = pool - p
            sel = (np.hypot(*(pool - q).T) < c.radius_m) & (rel @ d > 0.01)
            if sel.sum() >= 3:
                nxt = pool[sel].mean(0)
                step = nxt - p
                n = math.hypot(*step)
                if n < 0.008:
                    return pts, gaps, "no tape"
                nd = step / n
                if nd @ d < cos_max_turn:
                    return pts, gaps, "turned back"
                p, d, length = nxt, nd, length + n
                pts.append(tuple(p))
                trail.append(p)
                continue
            if extra is not None:          # the bigger blob around the best one continues here (a corner)
                pool, extra = np.vstack([pool, extra]), None
                continue
            # where the tape stops, aim the search along the last ~10 cm (the very last step is noisy)
            back = next((q for q in reversed(trail) if math.hypot(*(p - q)) >= 0.10), trail[0])
            dg = p - back
            dg = dg / math.hypot(*dg) if math.hypot(*dg) > 0.02 else d
            jump = self._gap_ahead(p, dg, others, used) if len(gaps) < self.MAX_JUMPS else None
            if jump is None or jump[2][1] > self.MAX_JUMP_Z:
                return pts, gaps, "no tape"
            cand, G, entry = jump
            used.add(cand.label)
            pool = np.vstack([pool, G])
            n = math.hypot(*(entry - p))
            gaps.append((p.copy(), entry.copy()))
            d = (entry - p) / max(n, 1e-6)
            p, length = entry, length + n
            pts.append(tuple(p))
            trail.append(p)
        return pts, gaps, "far"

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

    def _gap_ahead(self, p, d, others, used):
        """The nearest other candidate lying straight ahead within gap_max_m (a cone that widens a little)."""
        c = self.cfg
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
            sel = (along > 0.005) & (along < c.gap_max_m) & (lat < 0.03 + 0.35 * along)
            if sel.sum() < 3:
                continue
            a_min = float(along[sel].min())
            if best is None or a_min < best[0]:
                entry = G[sel & (along < a_min + 0.04)].mean(0)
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

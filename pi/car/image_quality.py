"""How clean is the floor picture? Two cheap numbers from the tape detector's own intermediate images.

Written for the "autopilot v3" round (November 2026, engineer C2), so the camera head can react to reflections.

  * glare_frac (0..1): part of the floor area (below the horizon) that is burnt out: very bright and colourless
    (preprocess.glare_map > 0.5), not counting the tape itself. Ceiling lights and windows on the glossy floor.
  * clutter (0..1): "the picture is full of bright things that are not the tape". On our floor, reflections show
    up as MANY scattered bright blobs and short streaks pointing in all directions, crisp edges everywhere, a lot of
    bright area away from the tape, and other candidates that score almost as well as the tape. Each cue becomes
    0..1 and they are blended:
        count      separate bright blobs besides the tape
        edges      sharp-edge pixels (the detector's Canny edges) away from the tape: a clean floor has none
        area       bright area away from the tape (fraction of the floor); big SOFT ceiling reflections show up
                   mostly here, and the detector copes with those, so this cue has a small weight
        directions short elongated blobs whose directions disagree (a real line, even curved, is one direction)
        ambiguity  the best rival scores close to the tape (small margin), or no tape but several candidates
    The weights were set on simulated scenes (tests/sim_world.py, see tests/test_gaze.py): clean floor 0-0.06,
    another line or a shoe sole beside the tape 0.1-0.3, soft ceiling reflections (render(glare=True)) 0.25-0.4,
    scattered reflections (scattered_reflections, 15-50 of them) 0.5-0.7. No real frames were available: check
    them on the car (the camera card shows the filtered clutter and glare, also in manual mode).

Why it matters: when clutter or glare is high, the detector is more likely to pick a reflection, and the far part of
the picture is the worst (reflections of the ceiling lie far away on the floor). The gaze controller (car/gaze.py)
then tilts the camera down to look at the line from closer, and asks the pilot to slow down.

Cost: it reuses what the detector already computed (brightness above the local floor, saturation, Canny edges, glare
map), on every 2nd row and column; blobs are counted with cv2.connectedComponents (no stats) + numpy bincount. About
0.6 ms per frame on the dev container (median, tests/test_gaze.py), so about 2 ms on the Pi (the whole tape
detection takes about 33 ms on the dev container).
"""
import math

import cv2
import numpy as np

# blending of the cues (sum = 1)
W_COUNT, W_EDGES, W_AREA, W_DIRS, W_AMBIG = 0.30, 0.25, 0.15, 0.15, 0.15
COUNT_FULL = 12          # this many blobs besides the tape = full "count" cue
EDGE_FULL = 0.02         # this fraction of the floor pixels on sharp edges away from the tape = full "edges" cue
AREA_FULL = 0.15         # this fraction of the floor bright away from the tape = full "area" cue
MIN_BLOB = 3             # px of the half-size mask (about 12 px at processing size): smaller = noise
SEG_ELONG = 2.5          # a blob at least this elongated counts as a "segment" (it has a direction)
MARGIN_FULL = 1.5        # score margin of the tape over its best rival above which there is no ambiguity
_TAPE_RING = np.ones((7, 7), np.uint8)


def measure(loc, sat, edges, glare, top, contrast_min, s_max, tape=None, cands=(), best=None):
    """(clutter, glare_frac, details) for one frame of the tape detector, all at its processing resolution.

    loc: brightness minus the local floor level (int16), sat: HSV saturation, edges: Canny edges (0 / 255),
    glare: 0..1 glare map, top: first floor row, contrast_min / s_max: the detector's candidate thresholds,
    tape: bool mask of the selected tape (None when no tape was accepted), cands: the scored candidates (best
    first), best: the accepted candidate or None."""
    H, W = loc.shape[:2]
    top = int(min(max(top, 0), H - 2))
    # Everything is counted on every 2nd row and column of the floor (4x fewer pixels: these are statistics).
    sub = (slice(top, None, 2), slice(None, None, 2))
    hs, ws = len(range(top, H, 2)), len(range(0, W, 2))
    floor_px = float(max(hs * ws, 1))

    # --- what belongs to the tape (with its border): excluded from everything below ------------------------
    near_tape = None
    if tape is not None and best is not None and best.pix is not None and best.pix[0].size:
        ys, xs = best.pix
        y0, y1 = max(int(ys.min()) - 4, top), min(int(ys.max()) + 5, H)
        x0, x1 = max(int(xs.min()) - 4, 0), min(int(xs.max()) + 5, W)
        ring = np.zeros((H, W), np.uint8)
        ring[y0:y1, x0:x1] = cv2.dilate(tape[y0:y1, x0:x1].astype(np.uint8), _TAPE_RING)
        near_tape = ring[sub] > 0

    def away(mask):
        return mask if near_tape is None else mask & ~near_tape

    # --- burnt-out floor --------------------------------------------------------------------------------------
    glare_frac = np.count_nonzero(away(glare[sub] > 0.5)) / floor_px
    # --- sharp edges away from the tape -------------------------------------------------------------------------
    edge_frac = np.count_nonzero(away(edges[sub] > 0)) / floor_px

    # --- bright blobs (brighter than the local floor, not coloured) ----------------------------------------------
    bright = away((loc[sub] > contrast_min) & (sat[sub] < s_max))
    area_out = np.count_nonzero(bright) / floor_px
    half = bright.astype(np.uint8)
    n, lab = cv2.connectedComponents(half, connectivity=8)
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs]
    cnt = np.bincount(ids, minlength=n).astype(np.float64)
    blob = cnt >= MIN_BLOB
    blob[0] = False
    n_blobs = int(blob.sum())

    # --- directions of the elongated blobs (second moments, vectorised over all blobs) -------------------------
    spread, n_seg = 0.0, 0
    if n_blobs >= 3:
        xs, ys = xs.astype(np.float64), ys.astype(np.float64)
        c = np.maximum(cnt, 1.0)
        mx, my = np.bincount(ids, xs, n) / c, np.bincount(ids, ys, n) / c
        a = np.bincount(ids, xs * xs, n) / c - mx * mx
        b = np.bincount(ids, ys * ys, n) / c - my * my
        d = np.bincount(ids, xs * ys, n) / c - mx * my
        root = np.sqrt(((a - b) / 2) ** 2 + d * d)
        l1, l2 = (a + b) / 2 + root, np.maximum((a + b) / 2 - root, 1.0 / 12)   # (a 1-px wide line: 1/12)
        seg = blob & (np.sqrt(np.maximum(l1, 0.0) / l2) >= SEG_ELONG)
        n_seg = int(seg.sum())
        if n_seg >= 3:
            theta2 = np.arctan2(2 * d[seg], a[seg] - b[seg])     # twice the blob direction (no sign to a direction)
            w = np.sqrt(cnt[seg])
            r = math.hypot(float((w * np.cos(theta2)).sum()), float((w * np.sin(theta2)).sum()))
            spread = 1.0 - r / float(w.sum())

    # --- ambiguity: how close the best rival comes to the tape ----------------------------------------------------
    ambig = 0.0
    if best is not None and best.pix is not None:
        mine = np.zeros((H, W), bool)
        mine[best.pix] = True
        rival = next((k for k in cands if k is not best and k.pix is not None and mine[k.pix].mean() < 0.3), None)
        if rival is not None:
            ambig = float(np.clip(1.0 - (best.score - rival.score) / MARGIN_FULL, 0.0, 1.0))
    elif len(cands) >= 2:
        ambig = 1.0                                         # several candidates, none convincing
    elif len(cands) == 1:
        ambig = 0.5

    extra = n_blobs - (1 if near_tape is None and n_blobs else 0)   # no tape found: one blob may be the tape
    cues = dict(count=min(extra / COUNT_FULL, 1.0), edges=min(edge_frac / EDGE_FULL, 1.0),
                area=min(area_out / AREA_FULL, 1.0), dirs=spread * min(n_seg / 4.0, 1.0), ambig=ambig)
    clutter = float(np.clip(W_COUNT * cues["count"] + W_EDGES * cues["edges"] + W_AREA * cues["area"]
                            + W_DIRS * cues["dirs"] + W_AMBIG * cues["ambig"], 0.0, 1.0))
    details = {k: round(float(v), 3) for k, v in cues.items()}
    details.update(blobs=n_blobs, segments=n_seg, edge_frac=round(float(edge_frac), 4),
                   area_out=round(float(area_out), 4))
    return clutter, float(glare_frac), details

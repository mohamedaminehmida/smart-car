"""Arrow sign on an obstacle: which side to pass on (obstacle mode "go around", car/maneuvers.py).

A block arrow (a shaft and a triangular head) of one tone on a sheet of the opposite tone: black on white (the
simulator's sign, the usual printed sign) or white on black. Only LEFT / RIGHT arrows are reported.

No learning, a few image-processing steps of the course (threshold, connected components, shape measurements):
  1. dark (or bright) blobs of the region of interest, each clearly different from what surrounds it;
  2. shape test on the blob's column profile h(x) = how many of its pixels each column holds:
       * the head's base is the tallest column (about the whole height of the blob);
       * one end is the TIP (the profile falls to nothing), the other end is the SHAFT (a constant, lower height);
       * the blob is symmetric about its horizontal axis and fills 30-65 % of its bounding box.
     A square, a bar, a triangle alone, a cross or a round stain fail at least one of these.
  3. the arrow points to the side of its tip.

One frame is never trusted: ArrowVote keeps the answers of several frames (the head looks at the obstacle from
several tilts) and only gives a direction that clearly wins.
"""
from typing import Optional

import cv2
import numpy as np

PROC_W = 320                  # the region of interest is reduced to at most this width
MIN_LEN_PX = 16               # shortest arrow (processing pixels)
MIN_CONTRAST = 45.0           # grey levels between the arrow and the sheet around it


def _shape(blob):
    """Arrow test on a binary blob cut to its bounding box. Returns (direction, score 0..1) or None."""
    h, w = blob.shape
    if w < MIN_LEN_PX or h < 6 or not 1.15 <= w / float(h) <= 3.6:
        return None
    cols = blob.sum(0).astype(np.float32) / h              # 0..1 column heights
    rows = blob.sum(1).astype(np.float32)
    fill = float(blob.sum()) / (w * h)
    if not 0.28 <= fill <= 0.68:
        return None
    if float(cols.max()) < 0.82:
        return None
    ys = np.arange(h, dtype=np.float32)
    cy = float((rows * ys).sum() / max(float(rows.sum()), 1.0))
    if abs(cy - (h - 1) / 2.0) > 0.13 * h:                 # symmetric about the horizontal axis
        return None
    k = max(2, int(round(0.12 * w)))
    end_l, end_r = float(cols[:k].mean()), float(cols[-k:].mean())
    tip_left = end_l < end_r
    prof = cols if tip_left else cols[::-1]                 # tip first
    tip, shaft_end = (end_l, end_r) if tip_left else (end_r, end_l)
    if tip > 0.36 or not 0.16 <= shaft_end <= 0.70 or shaft_end - tip < 0.08:
        return None
    peak = int(np.argmax(prof >= 0.82))                     # first full-height column from the tip: the head's base
    if not 0.22 * w <= peak <= 0.72 * w:
        return None
    head, shaft = prof[:peak + 1], prof[max(int(0.70 * w), peak + 2):]      # the last 30 %: always the shaft
    if len(shaft) < 3:
        return None
    # the head grows from the tip to its base; the shaft is flat and clearly lower than the base
    grow = float(np.mean(np.diff(head) >= -0.06)) if len(head) > 2 else 0.0
    flat = float(np.std(shaft))
    if grow < 0.85 or flat > 0.10 or float(np.median(shaft)) > 0.72:
        return None
    score = 0.4 + 0.25 * min((shaft_end - tip) / 0.3, 1.0) + 0.2 * (1.0 - flat / 0.10) + 0.15 * grow
    return ("left" if tip_left else "right"), float(min(score, 1.0))


def find_arrow(frame, roi=None) -> Optional[dict]:
    """The best LEFT / RIGHT arrow of the frame (BGR), or None.
    roi: (x0, y0, x1, y1) in frame pixels (the obstacle's box): only this part is searched.
    Returns {"dir": "left" | "right", "score": 0..1, "box": (x0, y0, x1, y1) frame pixels, "polarity"}."""
    if frame is None:
        return None
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = (0, 0, W, H) if roi is None else roi
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 - x0 < 24 or y1 - y0 < 16:
        return None
    sub = frame[y0:y1, x0:x1]
    scale = min(1.0, PROC_W / float(sub.shape[1]))
    if scale < 1.0:
        sub = cv2.resize(sub, (int(sub.shape[1] * scale), int(sub.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    grey = cv2.GaussianBlur(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    best = None
    for polarity, img in (("dark", grey), ("bright", 255 - grey)):
        lo, hi = np.percentile(img, (2, 98))
        if hi - lo < MIN_CONTRAST:
            continue
        mask = (img < lo + 0.35 * (hi - lo)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            if bw < MIN_LEN_PX or area < 60:
                continue
            if bx <= 0 or by <= 0 or bx + bw >= img.shape[1] or by + bh >= img.shape[0]:
                continue                                    # cut by the edge of the region: not a whole arrow
            blob = (lab[by:by + bh, bx:bx + bw] == i)
            got = _shape(blob)
            if got is None:
                continue
            # the sheet around the arrow: clearly the other tone, on every side
            m = max(2, int(0.12 * bh))
            X0, Y0, X1, Y1 = max(bx - m, 0), max(by - m, 0), min(bx + bw + m, img.shape[1]), min(by + bh + m, img.shape[0])
            ring = np.ones((Y1 - Y0, X1 - X0), bool)
            ring[by - Y0:by - Y0 + bh, bx - X0:bx - X0 + bw] = False
            around = img[Y0:Y1, X0:X1][ring]
            inside = float(img[by:by + bh, bx:bx + bw][blob].mean())
            if around.size < 20 or float(np.percentile(around, 25)) - inside < MIN_CONTRAST:
                continue
            direction, score = got
            if best is None or score > best["score"]:
                best = {"dir": direction, "score": round(score, 2), "polarity": polarity,
                        "box": (int(x0 + bx / scale), int(y0 + by / scale),
                                int(x0 + (bx + bw) / scale), int(y0 + (by + bh) / scale))}
    return best


class ArrowVote:
    """Answers of several frames -> one decision. A direction wins with at least `need` frames and twice the
    frames of the other direction."""

    def __init__(self, need=2):
        self.need = need
        self.reset()

    def reset(self):
        self.votes = {"left": 0, "right": 0}
        self.frames = 0
        self.best = None

    def add(self, found):
        """found: the result of find_arrow for one NEW frame (None = no arrow in that frame)."""
        self.frames += 1
        if found:
            self.votes[found["dir"]] += 1
            if self.best is None or found["score"] > self.best["score"]:
                self.best = found

    def decision(self):
        l, r = self.votes["left"], self.votes["right"]
        if l >= self.need and l >= 2 * r:
            return "left"
        if r >= self.need and r >= 2 * l:
            return "right"
        return None

    def as_dict(self):
        return {"left": self.votes["left"], "right": self.votes["right"], "frames": self.frames,
                "decision": self.decision()}

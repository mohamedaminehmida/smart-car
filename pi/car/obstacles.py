"""Obstacles in front of the car, seen by the camera (Aymen KHECHINE, pillar 1, November 2026).

Ported from the perception package (obstacle_detector.py) for the Pi:
  * smaller image (320 px wide), run every few frames, no optical flow (CPU);
  * the obstacle colour can be LEARNED from examples (ObstacleColour, tools/obstacle_colour.py) instead of the
    fixed "cardboard brown" range: a per-pixel Bayes classifier on hue / saturation histograms of obstacle pixels
    and floor pixels. 2 x 30 x 32 numbers: nothing for the Pi's memory.

For every obstacle the camera geometry gives its distance (where its base touches the floor), its lateral
position and width, and its height. A floor stain or a reflection has no height and is dropped; a reflection of
the box on the glossy floor is cut off (it is darker than the box, with a sharp step at the contact line).
The distance sensor (car/ranging.py) then confirms or denies what the camera reports.
"""
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .preprocess import glare_map

PROC_W = 320
DEFAULT_COLOUR_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "models", "obstacle_colour.npz")


@dataclass
class ObstacleConfig:
    card_h: Tuple[int, int] = (5, 25)      # cardboard colour (OpenCV HSV, H 0-180)
    card_s: Tuple[int, int] = (70, 230)
    card_v: Tuple[int, int] = (50, 235)
    min_sharpness: float = 0.12            # blurred blobs (reflections of lights) are rejected
    min_width_m: float = 0.04
    min_area_frac: float = 0.002
    min_height_m: float = 0.06             # lower things are ignored: a flat stain 15-30 cm deep "looks" 3-6 cm
                                           # high to one camera (the distance sensor settles the rest)
    max_range_m: float = 2.0
    max_depth_m: float = 0.6
    base_jump_px: int = 3


@dataclass
class Obstacle:
    kind: str
    distance_m: float
    x_m: float
    width_m: float
    height_m: float
    box_px: Tuple[int, int, int, int]      # in the FULL frame
    flags: List[str] = field(default_factory=list)

    @property
    def x_left(self):
        return self.x_m - self.width_m / 2

    @property
    def x_right(self):
        return self.x_m + self.width_m / 2

    def as_dict(self):
        return {"kind": self.kind, "distance_cm": round(self.distance_m * 100), "x_cm": round(self.x_m * 100),
                "width_cm": round(self.width_m * 100), "height_cm": round(self.height_m * 100), "flags": self.flags}


class ObstacleColour:
    """Learned obstacle colour: P(obstacle | hue, saturation) from two histograms (Bayes, equal priors)."""

    BINS, RANGES = [30, 32], [0, 180, 0, 256]

    def __init__(self, obj_hist, floor_hist):
        self.obj = obj_hist.astype(np.float32)
        self.floor = floor_hist.astype(np.float32)
        ratio = self.obj / (self.obj + self.floor + 1e-6)
        ratio[(self.obj + self.floor) < 1e-4] = 0.0          # colours never seen: not an obstacle
        self.lut = (np.clip(ratio, 0, 1) * 255).astype(np.float32)

    @classmethod
    def learn(cls, hsv_images, obj_masks, floor_masks):
        def hist(masks):
            h = np.zeros(cls.BINS, np.float32)
            for img, m in zip(hsv_images, masks):
                h += cv2.calcHist([img], [0, 1], m.astype(np.uint8), cls.BINS, cls.RANGES)
            h = cv2.GaussianBlur(h, (3, 3), 0)
            return h / max(float(h.sum()), 1.0)
        return cls(hist(obj_masks), hist(floor_masks))

    def mask(self, hsv, thr=0.6):
        prob = cv2.calcBackProject([hsv], [0, 1], self.lut, self.RANGES, 1)
        return ((prob > thr * 255) & (hsv[..., 2] > 40)).astype(np.uint8) * 255

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, obj=self.obj, floor=self.floor)

    @classmethod
    def load(cls, path=DEFAULT_COLOUR_PATH):
        try:
            d = np.load(path)
            return cls(d["obj"], d["floor"])
        except (OSError, KeyError, ValueError):
            return None


class ObstacleDetector:
    def __init__(self, camera, cfg: Optional[ObstacleConfig] = None, colour: Optional[ObstacleColour] = None):
        self.camera = camera
        self.cfg = cfg or ObstacleConfig()
        self.colour = colour
        self._size = None
        self.hist = {}            # rough tracking: base position -> distances (for the closing speed)
        self._upright_seen = None  # [P3] (distance m, time) of the last obstacle known to stand upright
        self._now = None

    def _mask(self, img, hsv):
        c = self.cfg
        if self.colour is not None:
            m = self.colour.mask(hsv)
        else:
            m = cv2.inRange(hsv, (c.card_h[0], c.card_s[0], c.card_v[0]), (c.card_h[1], c.card_s[1], c.card_v[1]))
        m[glare_map(img, hsv) > 0.4] = 0
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    def detect(self, frame, now=None) -> List[Obstacle]:
        """now: the frame's time (s), for the memory of upright obstacles (see _measure); None = no memory."""
        c = self.cfg
        self._now = now
        H0, W0 = frame.shape[:2]
        s = PROC_W / W0
        img = cv2.resize(frame, (PROC_W, max(8, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        if self._size != (W, H):
            self.cam = self.camera.for_size(W, H)
            self._size = (W, H)
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
        mask = self._mask(img, hsv)
        V = hsv[..., 2].astype(np.float32)
        g = cv2.magnitude(cv2.Sobel(V, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(V, cv2.CV_32F, 0, 1, ksize=3)) / 8
        g_peak = cv2.dilate(g, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for j in range(1, n):
            if stats[j, cv2.CC_STAT_AREA] < c.min_area_frac * W * H:
                continue
            # ([P3] the tests below on the blob's bounding box + 6 px, not on the whole picture: the same numbers)
            bx, by, bww, bhh = (int(v) for v in stats[j, :4])
            x0, y0, x1, y1 = max(bx - 6, 0), max(by - 6, 0), min(bx + bww + 6, W), min(by + bhh + 6, H)
            win = (labels[y0:y1, x0:x1] == j).astype(np.uint8) * 255
            border = cv2.morphologyEx(win, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            border[:max(2 - y0, 0)], border[max(H - 2 - y0, 0):] = False, False
            border[:, :max(2 - x0, 0)], border[:, max(W - 2 - x0, 0):] = False, False
            ring = (cv2.dilate(win, np.ones((9, 9), np.uint8)) > 0) & (win == 0)
            if border.sum() < 8 or not ring.any():
                continue
            Vw = V[y0:y1, x0:x1]
            contrast = abs(float(np.median(Vw[win > 0])) - float(np.median(Vw[ring]))) + 10
            if float(np.percentile(g_peak[y0:y1, x0:x1][border], 50)) / contrast < c.min_sharpness:
                continue
            kind = "cardboard_box" if self.colour is None else "learned_obstacle"
            cnts, _ = cv2.findContours(win, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            blob = np.zeros((H, W), np.uint8)
            blob[y0:y1, x0:x1] = win
            (_, _), (rw, rh), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
            if stats[j, cv2.CC_STAT_AREA] / max(rw * rh, 1) < 0.7:
                kind = "object"                      # not box-shaped (shoe, bag...): still an obstacle
            blob, mirrored = _cut_reflection(blob, V)
            o = self._measure(blob, kind)
            if o is None or o.width_m < c.min_width_m:
                continue
            if mirrored:
                o.flags.append("reflection_removed")
            x, y, bw, bh = o.box_px
            o.box_px = (int(x / s), int(y / s), int(bw / s), int(bh / s))
            out.append(o)
        return sorted(out, key=lambda o: o.distance_m)

    UPRIGHT_MEMORY_S = 3.0    # [P3] an upright obstacle seen this recently, ...
    UPRIGHT_MEMORY_M = 0.2    # ... within this distance, explains a blob whose sides and top are cut
    UPRIGHT_ROWS = 8          # [P3] rows of each side needed to tell an upright face from a flat patch ...
    UPRIGHT_RMS_PX = 1.2      # ... whose sides must lie this close to lines through the vertical vanishing point

    def _upright_sides(self, sub, x, y):
        """[P3] Are the left and right sides of this blob (sub: its bounding box) vertical lines in the world? In the
        picture a vertical line passes through the vertical vanishing point (the image of the direction "down"); the
        sides of a flat patch only do so if they happen to point at the car's foot. Both sides must, over at least
        UPRIGHT_ROWS rows (the cut top row and the base rows left out), within UPRIGHT_RMS_PX. None = cannot tell
        (a side cut by the picture's edge)."""
        cam = self.cam
        d = cam.R() @ np.array([0.0, -1.0, 0.0])           # "down" in camera axes
        if d[2] <= 1e-6:
            return False                                    # camera not looking down: no vanishing point below
        vp = (cam.fx * d[0] / d[2] + cam.cx, cam.fy * d[1] / d[2] + cam.cy)
        rows = np.nonzero(sub.any(1))[0]
        rows = rows[(rows + y > 1) & (rows < rows.max() - 1)]
        if rows.size < self.UPRIGHT_ROWS:
            return False
        band = sub[rows]
        left = np.argmax(band, axis=1).astype(float) + x
        right = (sub.shape[1] - 1 - np.argmax(band[:, ::-1], axis=1)).astype(float) + x
        W = self._size[0]
        if left.min() <= 1 or right.max() >= W - 2:
            return None                                     # a side cut by the picture's edge is not a side
        v = rows.astype(float) + y
        return bool(_side_residual(left, v, vp) <= self.UPRIGHT_RMS_PX
                    and _side_residual(right, v, vp) <= self.UPRIGHT_RMS_PX)

    def _measure(self, blob, kind):
        c, cam = self.cfg, self.cam
        H, W = blob.shape
        x, y, bw, bh = cv2.boundingRect(blob)
        sub = blob[y:y + bh, x:x + bw] > 0
        has = sub.any(0)
        if has.sum() < 3:
            return None
        cols = np.arange(x, x + bw)[has]
        bottom = (y + bh - 1 - np.argmax(sub[::-1], axis=0))[has]
        top = (y + np.argmax(sub, axis=0))[has]
        # true floor-contact points: below them (towards the vertical vanishing point) lies floor, not the object
        vn_v = cam.cy + cam.fy / math.tan(math.radians(cam.pitch_deg)) if cam.pitch_deg > 1 else 1e9
        du, dv = cam.cx - cols, vn_v - bottom
        nrm = np.hypot(du, dv) + 1e-9
        tu = np.clip(np.round(cols + 3 * du / nrm).astype(int), 0, W - 1)
        tv = np.clip(np.round(bottom + 3 * dv / nrm).astype(int), 0, H - 1)
        contact = blob[tv, tu] == 0
        if contact.sum() >= 3:
            cols, bottom, top = cols[contact], bottom[contact], top[contact]
        flags = ["base_hidden"] if bottom.max() >= H - 2 else []
        Xb, Zb = cam.pixel_to_ground(cols.astype(float), bottom.astype(float) + 0.5)
        ok = np.isfinite(Zb) & (Zb > 0)
        if ok.sum() < 3:
            return None
        cols, top, bottom, Xb, Zb = cols[ok], top[ok], bottom[ok], Xb[ok], Zb[ok]
        dist = float(Zb.min())
        if dist > c.max_range_m:
            return None
        base = Zb <= dist + c.max_depth_m
        cols, top, bottom, Xb, Zb = cols[base], top[base], bottom[base], Xb[base], Zb[base]
        i = int(np.argmin(Zb))
        lo = hi = i
        while lo > 0 and abs(int(bottom[lo - 1]) - int(bottom[lo])) <= c.base_jump_px and cols[lo] - cols[lo - 1] <= 2:
            lo -= 1
        while hi < len(cols) - 1 and abs(int(bottom[hi + 1]) - int(bottom[hi])) <= c.base_jump_px \
                and cols[hi + 1] - cols[hi] <= 2:
            hi += 1
        x_left, x_right = float(Xb[lo:hi + 1].min()), float(Xb[lo:hi + 1].max())
        if cols[hi] - cols[lo] < 0.4 * bw:          # irregular object: full blob width at its nearest distance
            rl, rr = cam.ray(float(x), float(bottom[i])), cam.ray(float(x + bw - 1), float(bottom[i]))
            x_left, x_right = float(rl[0] / rl[2] * dist), float(rr[0] / rr[2] * dist)
        height = float(cam.height_at(float(cols[i]), float(top[i]), dist))
        cut = top.min() <= 1
        if height < c.min_height_m:
            # flat: a stain, a sticker, tape - unless the top of the picture cuts it ([P3], round 5b): then only its
            # lower part is seen and the height is a LOWER bound (the steep Auto view sees ~45 cm of floor: a box
            # 35 cm ahead shows 3-4 cm of its front, and was ignored until the car touched it). Then the shape
            # decides: the two sides of an upright face are vertical lines, which all point at the vertical
            # vanishing point (the picture of the point under the camera); the sides of a flat patch follow its
            # outline on the floor.
            upright = self._upright_sides(sub, x, y) if cut else False
            if upright is None:
                # its sides are cut by the picture too (the box fills the width: the car is close): it is the
                # upright obstacle seen a moment ago if one stood at about this distance
                last, now = self._upright_seen, self._now
                upright = bool(last is not None and now is not None and 0.0 <= now - last[1] < self.UPRIGHT_MEMORY_S
                               and abs(last[0] - dist) < self.UPRIGHT_MEMORY_M)
                if upright:
                    flags.append("remembered")
            if not upright:
                return None
            flags.append("height_lower_bound")
        if self._now is not None and "base_hidden" not in flags:
            # (a remembered one too: the blob is still there; not one whose base is below the picture: its distance
            # is that of the picture's bottom edge, not of the obstacle)
            self._upright_seen = (dist, self._now)
        if cut:
            flags.append("top_cut")
        return Obstacle(kind, dist, (x_left + x_right) / 2, x_right - x_left, height, (x, y, bw, bh), flags)


def _side_residual(us, vs, vp):
    """RMS distance (px) of edge points (us, vs) from the line through their lowest point and the point vp."""
    k = int(np.argmax(vs))
    d = np.array([vp[0] - us[k], vp[1] - vs[k]], float)
    n = float(np.hypot(*d))
    if not np.isfinite(n) or n < 1e-6:
        return math.inf
    d /= n
    return float(np.sqrt(np.mean(((us - us[k]) * d[1] - (vs - vs[k]) * d[0]) ** 2)))


def _cut_reflection(blob, V, step_min=12.0, dark_ratio=0.85):
    """On a glossy floor an object and its mirror image form one blob; the reflection is darker, with an abrupt
    step at the contact line. Cut there if everything below is clearly darker than everything above."""
    x, y, bw, bh = cv2.boundingRect(blob)
    if bh < 14:
        return blob, False
    sub = blob[y:y + bh, x:x + bw] > 0
    vals = np.where(sub, V[y:y + bh, x:x + bw], np.nan)
    with np.errstate(all="ignore"):
        prof = np.nanmean(vals, axis=1)
    prof = np.nan_to_num(prof, nan=float(np.nanmean(prof)))
    best, best_step = None, step_min
    for vc in range(int(0.3 * bh), int(0.9 * bh)):
        step = prof[max(0, vc - 3):vc].mean() - prof[vc:vc + 3].mean()
        if step > best_step and prof[vc:].mean() < dark_ratio * prof[:vc].mean():
            best, best_step = vc, step
    if best is None:
        return blob, False
    out = blob.copy()
    out[y + best:] = 0
    return out, True


def lateral_gap(o: Obstacle, path_m, corridor_half_m):
    """How far (m) the obstacle is from the corridor the car will sweep along the line (<= 0: it is in the way).
    path_m: the traced line (X, Z) in the camera frame, or None (then straight ahead)."""
    if path_m is not None and len(path_m) >= 2:
        P = np.asarray(path_m, np.float64)
        i = int(np.argmin(np.abs(P[:, 1] - o.distance_m)))
        x_line = float(P[i, 0]) if abs(P[i, 1] - o.distance_m) < 0.25 else float(P[-1, 0])
    else:
        x_line = 0.0
    return max(o.x_left - (x_line + corridor_half_m), (x_line - corridor_half_m) - o.x_right)

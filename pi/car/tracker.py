"""White-line detection on the full camera frame (no cropping).

Pipeline: resize -> grey + blur -> threshold (Otsu with a floor, or manual) ->
reject coloured pixels -> morphology -> pick the best connected component ->
sample it in horizontal bands. Bottom bands give the lateral offset, upper bands
give look-ahead and heading, so the steering can anticipate curves.
"""
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

PROC_W = 320
MIN_BAND_PIXELS = 10


@dataclass
class TrackResult:
    found: bool = False
    reason: str = "no frame"
    err: float = 0.0          # blended lateral error, -1 (left) .. +1 (right)
    err_near: float = 0.0
    err_far: float = 0.0
    heading_deg: float = 0.0  # + when the line leans right further ahead
    conf: float = 0.0
    points: list = field(default_factory=list)  # (x, y) band centres, bottom first
    thr: int = 0
    white_frac: float = 0.0
    ts: float = 0.0
    frame_id: int = -1
    size: tuple = (PROC_W, 240)
    debug: dict = field(default_factory=dict)
    # --- metric measurements (bird's-eye detector only; metres / degrees) -------------------
    metric: bool = False
    offset_m: float = 0.0        # + = line on the right of the car axis, at z_ref
    curvature: float = 0.0       # 1/m, + = bends right
    visible_m: float = 0.0       # how far ahead the line is seen
    junction_m: Optional[float] = None
    junction_branches: Optional[dict] = None
    coef: Optional[tuple] = None  # X(Z) polynomial in the car frame at capture time
    z_span: tuple = (0.0, 0.0)
    turn_ahead: bool = False     # the line turns at its far end (a corner), it does not stop
    points_m: list = field(default_factory=list)   # (X, Z) on the floor
    points_px: list = field(default_factory=list)  # same points in the camera image
    # --- traced tape (tape detector): the line as an ordered polyline, which can turn a corner -----------
    path_m: list = field(default_factory=list)     # (X, Z) ordered from the car outwards, along the tape
    gaps_m: list = field(default_factory=list)     # holes in the tape that were jumped: (s_start, s_end) m
    end_in_view: Optional[bool] = None             # True: the tape stops inside the picture (a real end?)
                                                   # False: it continues out of the picture; None: unknown
    obstacle: Optional[dict] = None                # nearest obstacle seen by the camera (car/obstacles.py)
    # --- camera pose at capture + image quality (shared contract, Nov 2026) -------------------------------
    cam_yaw_deg: float = 0.0                       # where the camera looked when this frame was taken
    cam_pitch_deg: float = 0.0                     # (from the servo history; geometry already accounts for it)
    clutter: float = 0.0                           # 0..1: many scattered bright blobs (glare, reflections)
    glare_frac: float = 0.0                        # fraction of the floor area that is burnt-out glare
    # --- round 4 shared contract: [P] fills, [T] uses (docs/CONTRACTS_ROUND4.md) -----------------------------
    alternatives: list = field(default_factory=list)   # other plausible lines of this frame, most plausible first:
                                                   # {"path_m": [(X, Z)...] car frame, "score", "p_tape", "why"}
    evidence: dict = field(default_factory=dict)   # why the chosen line was accepted: ground_motion 0..1 / None,
                                                   # above_floor_edge, top_start, width_ok, blur, ... (perception.py)
    floor_limit_v: Optional[float] = None          # image row (full-frame px) above which the picture is not floor
    blur: float = 0.0                              # 0 sharp .. 1 heavy motion blur
    # --- [M] obstacle mode "go around" (car/maneuvers.py): arrow sign searched while Vision.arrow_scan is set ----
    arrow: Optional[dict] = None                   # {"dir": "left" | "right", "score", "box"} (car/arrows.py)
    arrow_checked: bool = False                    # this frame was searched for an arrow


class LineTracker:
    def __init__(self):
        self._last_x = None
        self._last_seen = 0.0
        self._kernels = {}

    def _kernel(self, n):
        n = max(1, int(n)) | 1
        if n not in self._kernels:
            self._kernels[n] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
        return self._kernels[n]

    def process(self, frame, cfg, ts=None, frame_id=0, floor_limit=None):
        """floor_limit: None, or (row fraction 0..1 at the middle column, slope in rows per column) of the
        estimated end of the floor ([P] car/floor_model.py): what is above it (walls, windows) is ignored."""
        ts = time.time() if ts is None else ts
        h0, w0 = frame.shape[:2]
        pw, ph = PROC_W, int(round(h0 * PROC_W / w0))
        small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]

        if cfg["thr_mode"] == "manual":
            thr = int(cfg["thr_value"])
        else:
            otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = max(int(otsu), int(cfg["thr_floor"]))
        raw = ((blur > thr) & (blur <= int(cfg["thr_max"])) & (sat < int(cfg["sat_max"]))).astype(np.uint8) * 255
        skip = int(ph * int(cfg["roi_top"]) / 100)
        if skip:
            raw[:skip] = 0
        if floor_limit is not None:
            rows = floor_limit[0] * ph + floor_limit[1] * (np.arange(pw) - pw / 2.0)
            if rows.max() > 0:
                raw[np.arange(ph)[:, None] < rows[None, :]] = 0
        mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self._kernel(cfg["morph_open"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel(cfg["morph_close"]))

        res = TrackResult(ts=ts, frame_id=frame_id, size=(pw, ph), thr=thr)
        res.white_frac = float(np.count_nonzero(mask)) / (pw * ph)
        res.debug = {"small": small, "blur": blur, "raw": raw, "mask": mask,
                     "comp": np.zeros_like(mask)}

        if res.white_frac > 0.45:
            res.reason = "too bright / no contrast"
            return res

        comp = self._pick_component(mask, cfg, pw, ph, ts)
        if comp is None:
            res.reason = "no line in view"
            return res
        res.debug["comp"] = comp.astype(np.uint8) * 255

        points = self._band_points(comp, int(cfg["bands"]), pw, ph)
        if not points:
            res.reason = "line too thin"
            return res

        half = pw / 2.0
        norm = [(x - half) / half for x, _ in points]
        n = len(points)
        res.err_near = float(np.mean(norm[:2]))
        far_idx = int(round(float(cfg["lookahead"]) * (n - 1)))
        res.err_far = float(norm[far_idx])
        la = float(cfg["lookahead"])
        res.err = (1 - la) * res.err_near + la * res.err_far
        if n >= 2:
            xs = np.array([p[0] for p in points])
            ys = np.array([p[1] for p in points])
            w = np.linspace(1.0, 0.4, n)
            slope = np.polyfit(ys, xs, 1, w=w)[0]  # dx per dy; up the image dy < 0
            res.heading_deg = float(math.degrees(math.atan(-slope)))
        area = float(np.count_nonzero(comp)) / (pw * ph)
        res.conf = 0.5 * min(1.0, n / (0.6 * int(cfg["bands"]))) + 0.5 * min(1.0, area / 0.03)
        res.points = points
        res.found = True
        res.reason = "ok"
        self._last_x = points[0][0]
        self._last_seen = ts
        return res

    @staticmethod
    def suggest_levels(blur):
        """Learn the tape brightness from the patch right under the camera (bottom centre).

        Returns (lo, hi, median) with lo/hi the brightness band that keeps the tape and drops
        both the dark floor and brighter glare, or None if that patch does not look like tape.
        """
        h, w = blur.shape
        patch = np.ascontiguousarray(blur[int(h * 0.80):, int(w * 0.35):int(w * 0.65)])
        # The patch may hold floor on either side of the tape: keep only its bright class.
        cut, _ = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = patch[patch > cut].astype(np.float32)
        if bright.size < 0.2 * patch.size:
            return None
        med, sd = float(np.median(bright)), float(bright.std())
        if med < 90:
            return None
        lo = int(max(0, med - max(22.0, 2.5 * sd)))
        hi = int(min(255, med + max(28.0, 3.0 * sd)))
        return lo, hi, int(med)

    def _pick_component(self, mask, cfg, pw, ph, ts):
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = float(cfg["min_area"]) * pw * ph
        best, best_score = None, 0.0
        recent = self._last_x is not None and ts - self._last_seen < 0.6
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < min_area or max(w, h) < 0.15 * ph:
                continue
            score = float(area)
            if y + h >= 0.85 * ph:
                score *= 1.3  # touches the bottom: it is under the car
            if recent:
                score *= 1.0 + 1.5 * math.exp(-abs(cents[i][0] - self._last_x) / (0.2 * pw))
            if score > best_score:
                best, best_score = i, score
        return None if best is None else labels == best

    @staticmethod
    def _band_points(comp, n_bands, pw, ph):
        edges = np.linspace(ph, 0, n_bands + 1).astype(int)
        xs = np.arange(pw)
        points = []
        for i in range(n_bands):
            y0, y1 = edges[i + 1], edges[i]
            col = comp[y0:y1].sum(axis=0)
            total = int(col.sum())
            if total >= MIN_BAND_PIXELS:
                points.append((float((col * xs).sum()) / total, (y0 + y1) / 2.0))
        return points


# --- rendering for the live "what the car sees" views -------------------------

def _label(img, text, org=(6, 16), color=(255, 255, 255), scale=0.45):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (org[0] - 3, org[1] - th - 3), (org[0] + tw + 3, org[1] + 4), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _draw_result(img, res, sx, sy):
    h, w = img.shape[:2]
    cv2.line(img, (w // 2, 0), (w // 2, h), (255, 220, 0), 1, cv2.LINE_AA)
    if res.found:
        pts = np.array([(int(x * sx), int(y * sy)) for x, y in res.points], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 220, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, tuple(p), 5, (0, 220, 255), -1, cv2.LINE_AA)
        tx = int((res.err * (w / 2)) + w / 2)
        cv2.arrowedLine(img, (w // 2, h - 14), (tx, h - 14), (255, 0, 255), 3, cv2.LINE_AA, tipLength=0.25)
    else:
        _label(img, "LINE LOST - " + res.reason, (10, h - 12), (80, 80, 255), 0.55)


def render_overlay(frame, res):
    out = frame.copy()
    if res.debug.get("comp") is not None:
        comp = cv2.resize(res.debug["comp"], (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
        green = np.zeros_like(out)
        green[:] = (60, 230, 90)
        sel = comp > 0
        out[sel] = (0.45 * out[sel] + 0.55 * green[sel]).astype(np.uint8)
    sx, sy = out.shape[1] / res.size[0], out.shape[0] / res.size[1]
    _draw_result(out, res, sx, sy)
    return out


def render_mask(res):
    m = cv2.cvtColor(res.debug.get("mask", np.zeros((240, PROC_W), np.uint8)), cv2.COLOR_GRAY2BGR)
    big = cv2.resize(m, (640, int(640 * res.size[1] / res.size[0])), interpolation=cv2.INTER_NEAREST)
    sx = big.shape[1] / res.size[0]
    _draw_result(big, res, sx, sx)
    _label(big, f"THRESHOLD {res.thr}  white {res.white_frac * 100:.1f}%")
    return big


def render_pipeline(res):
    """2x3 grid showing every stage, so the vision can be debugged live."""
    d = res.debug
    if "small" not in d:
        return np.zeros((480, 960, 3), np.uint8)
    small = d["small"].copy()
    tiles = [
        ("1 CAMERA", small),
        ("2 GREY + BLUR", cv2.cvtColor(d["blur"], cv2.COLOR_GRAY2BGR)),
        (f"3 THRESHOLD {res.thr}", cv2.cvtColor(d["raw"], cv2.COLOR_GRAY2BGR)),
        ("4 CLEANED", cv2.cvtColor(d["mask"], cv2.COLOR_GRAY2BGR)),
        ("5 SELECTED LINE", cv2.cvtColor(d["comp"], cv2.COLOR_GRAY2BGR)),
    ]
    final = small.copy()
    sel = d["comp"] > 0
    final[sel] = (0.45 * final[sel] + 0.55 * np.array((60, 230, 90))).astype(np.uint8)
    _draw_result(final, res, 1.0, 1.0)
    tiles.append((f"6 RESULT  err {res.err:+.2f}", final))
    for t in tiles[4:5]:
        _draw_result(t[1], res, 1.0, 1.0)
    for name, img in tiles:
        _label(img, name)
    rows = [np.hstack([t[1] for t in tiles[0:3]]), np.hstack([t[1] for t in tiles[3:6]])]
    return np.vstack(rows)

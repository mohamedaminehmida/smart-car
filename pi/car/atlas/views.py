"""ATLAS: the TrackResult the rest of the car expects, and the pictures for the console."""
import math

import cv2
import numpy as np

from ..tracker import TrackResult
from .engine import AtlasEngine
from .vision import PH, PW


def to_result(snap, ts, frame_id, cam_full, min_len=0.10):
    """AtlasSnap -> TrackResult (metric, car/camera frame at the time of the frame)."""
    res = TrackResult(ts=ts, frame_id=frame_id)
    res.metric = True
    res.size = (cam_full.width, cam_full.height)
    res.debug = {"atlas": snap}
    info = snap.info
    res.white_frac = float(info.get("tape_frac", 0.0))
    res.glare_frac = float(info.get("burnt", 0.0))
    res.blur = float(np.clip(1.0 - info.get("sharp", 1.0) / 0.6, 0.0, 1.0))
    path = snap.path
    if path is None or len(path) < 3:
        res.found, res.reason = False, "no tape on the floor map"
        return res
    pose, shift = snap.pose, snap.shift
    i0 = AtlasEngine.car_index(path, pose, shift)
    W = path.pts[i0:]
    kind = path.kind[i0:]
    conf = path.conf[i0:]
    s = path.s[i0:] - path.s[i0]
    sn, cs = math.sin(pose[2]), math.cos(pose[2])
    dx, dz = W[:, 0] - pose[0], W[:, 1] - pose[1]
    P = np.stack([dx * cs - dz * sn, dx * sn + dz * cs - shift], 1)       # camera frame: X right, Z ahead of the nose
    seen = kind < 2
    seen_len = float(s[seen][-1]) if seen.any() else 0.0
    if len(P) < 2 or seen_len < min_len:
        res.found, res.reason = False, "the line on the map ends at the car"
        return res
    Ps = P[seen]
    res.found, res.reason = True, "ok"
    res.path_m = [(float(a), float(b)) for a, b in Ps]
    res.points_m = res.path_m[::3]
    uv = cam_full.ground_to_pixel(Ps[::3, 0], Ps[::3, 1])
    dep = cam_full.ground_depth(Ps[::3, 0], Ps[::3, 1])
    res.points_px = [(float(u), float(v)) for (u, v), d in zip(uv, dep)
                     if d > 0.03 and 0 <= u < cam_full.width and 0 <= v < cam_full.height]
    near = s <= 0.30
    res.conf = float(np.clip(np.mean(conf[near]) if near.any() else conf[0], 0.0, 1.0))
    k = min(len(P) - 1, 4)
    res.offset_m = float(P[0, 0])
    res.heading_deg = float(math.degrees(math.atan2(P[k, 0] - P[0, 0], max(P[k, 1] - P[0, 1], 1e-3))))
    res.err = res.err_near = float(np.clip(res.offset_m / 0.12, -1.0, 1.0))
    j = min(len(P) - 1, 10)
    res.err_far = float(np.clip(P[j, 0] / 0.12, -1.0, 1.0))
    res.visible_m = float(np.max(Ps[:, 1]))
    res.z_span = (float(Ps[0, 1]), float(np.max(Ps[:, 1])))
    if len(Ps) >= 6:
        d = np.diff(Ps, axis=0)
        ang = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        res.curvature = float((ang[-1] - ang[0]) / max(float(s[seen][-1]), 0.05))
    res.end_in_view = path.end == "end"
    res.evidence = {"score": round(path.strength, 3), "width_m": round(float(snap.tape_m), 3), "blur": round(res.blur, 2),
                    "quality": info.get("quality"), "seen_cm": round(seen_len * 100)}
    return res


# ---------------------------------------------------------------------------------------------------------- views
def _put(img, text, org, col=(255, 255, 255), scale=0.45):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def overlay(frame, res, engine):
    """Camera picture + what ATLAS believes: tape likeness (green tint), the path (green = seen, orange = hole,
    red = predicted), projected back into this picture."""
    img = frame.copy()
    h, w = img.shape[:2]
    snap = res.debug.get("atlas")
    p = engine.p_last
    if p is not None:
        m = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        tint = np.zeros_like(img)
        tint[..., 1] = 255
        a = (np.clip(m, 0, 1) * 0.35)[..., None]
        img = (img * (1 - a) + tint * a).astype(np.uint8)
    cam = res.debug.get("cam")
    if snap is not None and snap.path is not None and cam is not None:
        cam = cam.for_size(w, h)
        path, pose, shift = snap.path, snap.pose, snap.shift
        sn, cs = math.sin(pose[2]), math.cos(pose[2])
        dx, dz = path.pts[:, 0] - pose[0], path.pts[:, 1] - pose[1]
        X, Z = dx * cs - dz * sn, dx * sn + dz * cs - shift
        uv = cam.ground_to_pixel(X, Z)
        dep = cam.ground_depth(X, Z)
        prev = None
        for (u, v), d, kd in zip(uv, dep, path.kind):
            ok = d > 0.03 and -50 < u < w + 50 and cam.horizon_v() < v < h + 50
            pt = (int(u), int(v)) if ok else None
            if pt is not None and prev is not None:
                col = (60, 230, 60) if kd == 0 else ((0, 165, 255) if kd == 1 else (60, 60, 255))
                cv2.line(img, prev, pt, col, 3, cv2.LINE_AA)
            prev = pt
    txt = "ATLAS  " + ("line %.0f cm  conf %.2f" % (res.visible_m * 100, res.conf) if res.found else res.reason)
    _put(img, txt, (8, h - 12), (60, 230, 60) if res.found else (60, 60, 255), 0.5)
    if snap is not None and snap.head_reason:
        _put(img, "head: " + snap.head_reason, (8, h - 30), (255, 220, 120))
    return img


def mask(res, engine):
    p = engine.p_last
    if p is None:
        return np.zeros((480, 640, 3), np.uint8)
    m = cv2.resize((np.clip(p, 0, 1) * 255).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    img = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    _put(img, "tape likeness (%s)" % engine.vision.net.info.get("name", "model" if engine.vision.net.trained
                                                                else "hand-made prior"), (8, 20))
    return img


def topview(res, engine, size=480, span_m=2.4):
    """The floor map (ATLAS's memory), car at the bottom centre pointing up: bright = tape evidence, dark blue =
    seen and no tape, black = never seen."""
    mem = engine.mem
    snap = res.debug.get("atlas")
    img = np.zeros((size, size, 3), np.uint8)
    if snap is None:
        return img
    pose, shift = snap.pose, snap.shift
    k = size / span_m                                    # pixels per metre
    # view pixel (col, row) -> pilot frame (X right, Z ahead): X = (col - size/2)/k, Z = (size*0.88 - row)/k
    A = np.array([[1 / k, 0, -size / 2 / k], [0, -1 / k, size * 0.88 / k], [0, 0, 1]])
    sn, cs = math.sin(pose[2]), math.cos(pose[2])
    Tw = np.array([[cs, sn, pose[0]], [-sn, cs, pose[1]], [0, 0, 1]])       # pilot -> world
    c = mem.cell
    G = np.array([[1 / c, 0, -mem.x0 / c - 0.5], [0, 1 / c, -mem.z0 / c - 0.5], [0, 0, 1]])   # world -> grid
    M = G @ Tw @ A
    L = cv2.warpPerspective(mem.L, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    sw = cv2.warpPerspective(mem.seen_w, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    pos = np.clip(L / 5.0, 0, 1)
    img[..., 0] = np.clip(60 * (sw > 0.05) + 195 * pos, 0, 255)
    img[..., 1] = np.clip(25 * (sw > 0.05) + 230 * pos, 0, 255)
    img[..., 2] = np.clip(230 * pos, 0, 255)

    def px(P):
        return (int(size / 2 + P[0] * k), int(size * 0.88 - P[1] * k))

    path = snap.path
    if path is not None:
        dx, dz = path.pts[:, 0] - pose[0], path.pts[:, 1] - pose[1]
        P = np.stack([dx * cs - dz * sn, dx * sn + dz * cs], 1)
        for a, b, kd in zip(P[:-1], P[1:], path.kind[1:]):
            col = (60, 230, 60) if kd == 0 else ((0, 165, 255) if kd == 1 else (60, 60, 255))
            cv2.line(img, px(a), px(b), col, 2, cv2.LINE_AA)
    # the car (rear axle at the origin, nose `shift` ahead) and the camera's view
    cv2.rectangle(img, px((-0.075, shift + 0.04)), px((0.075, -0.05)), (200, 200, 200), 1)
    cam = res.debug.get("cam")
    if cam is not None:
        cs_ = cam.for_size(PW, PH)
        vt = max(cs_.horizon_v() + 8, 2)
        corners = [(2, PH - 2), (PW - 2, PH - 2), (PW - 2, vt), (2, vt)]
        pts = []
        for u, v in corners:
            X, Z = cs_.pixel_to_ground(np.array(float(u)), np.array(float(v)))
            if not (np.isfinite(X) and np.isfinite(Z)):
                pts = []
                break
            r = math.hypot(X, Z)
            f = min(1.0, 1.6 / max(r, 1e-3))
            pts.append(px((float(X) * f, float(Z) * f + shift)))
        if len(pts) == 4:
            cv2.polylines(img, [np.array(pts, np.int32)], True, (255, 220, 120), 1, cv2.LINE_AA)
    for r in (0.5, 1.0, 1.5):
        cv2.circle(img, px((0, shift)), int(r * k), (70, 70, 70), 1, cv2.LINE_AA)
    _put(img, "ATLAS floor map (rings every 50 cm)", (8, 18))
    if snap.head_reason:
        _put(img, "head: " + snap.head_reason, (8, 36), (255, 220, 120))
    ms = snap.ms
    _put(img, "vision %.0f  map %.0f  path %.0f  head %.0f ms" % (ms.get("vision", 0), ms.get("map", 0), ms.get("path", 0),
                                                                 ms.get("head", 0)), (8, size - 10), (180, 180, 180), 0.4)
    out = np.zeros((480, 640, 3), np.uint8)
    out[:, 80:560] = cv2.resize(img, (480, 480)) if size != 480 else img
    return out

"""Replay a recorded autopilot session through the CURRENT perception (and, optionally, a pilot), offline.

    python tools/replay.py tests/data/real/sessions/20261118-104325_hybrid_s90               # session's detector
    python tools/replay.py SESSION --detector tape --set tape_contrast=18 --video out.mp4      # try a change
    python tools/replay.py SESSION --detector tape,simple --pilot hybrid                      # + open loop pilot
    python tools/replay.py --all                                  # every session + screenshots, summary table
    python tools/replay.py --all --detector tape --json summary.json --out /tmp/replay

Why: on the track nobody can see why the car followed a window reflection; at the desk we can replay the same
frames as many times as we like. The replay uses the session's OWN settings (meta.json "config", with --set
overrides), each frame at its recorded time, measured with the head pose the car had then (pan / tilt from
telemetry.jsonl -> perception.pose_at, as on the car). It compares what the detector finds with the hand labels
(tests/data/real/labels.json, see tests/data/real/README.md) and writes:
  * <out>/<session>_<detector>.jsonl   one line per frame: detection, candidates, alternatives / evidence when
                                        present, label verdict (on the tape? on a reflection? error in px / cm)
  * a summary (printed, and --json): tape detection recall / precision, false lines by kind (reflection, window,
    wall, object, floor), centre-line error in pixels and in cm (with the session's camera model: only as good as
    that calibration), jumps between frames, vision time per frame
  * --video FILE (or --videos with --all): side-by-side panels, recorded (left: overlay.mp4 when the session has
    one, else the raw frame + the recorded telemetry) vs new overlay (right), the hand labels drawn on both
  * --pilot MODEL: open loop: the recorded wheel commands are fed to the model (observe) and the replayed
    detections to update(); prints what it would have commanded next to what the car did (steering, speed).
    It is open loop: the car's real path does not change with the new commands.

Labels drawn: green = tape centre ("yes"), yellow = tape partly visible, magenta = reflection, cyan = window light,
orange = wall / floor edge, red = objects. Detection: the detector's own overlay (right) plus its line in blue.
Dev container: ~10-30 s per session for the tape detector (no video), well under a minute with the video.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PI = os.path.dirname(HERE)
sys.path.insert(0, PI)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from car.camera_pose import ServoHistory, servo_to_pose  # noqa: E402
from car.session_log import video_file  # noqa: E402
from car.config import SPEC, Config  # noqa: E402
from car.perception import Perception  # noqa: E402
from car.tracker import TrackResult  # noqa: E402

REAL = os.path.join(PI, "tests", "data", "real")
LABELS = os.path.join(REAL, "labels.json")
DETECTORS = ("tape", "simple", "birdseye")
ON_TAPE_TOL_PX = 12          # a detection point is "on the tape" within half the tape width + this
ON_TAPE_FRAC = 0.6           # a detection is "on the tape" when this fraction of its points are
DISTRACTOR_FRAC = 0.3        # an off-tape detection is blamed on the distractor holding this fraction of it
JUMP_PX = 60                 # near end of the detection moved this much more than the tape did: a jump
DEFAULT_HALF_WIDTH_PX = 40.0
CAND_FEATS = ("sharp", "persp", "anchor", "elong", "glare", "track", "contrast", "surround", "length", "side",
              "vertical")


# ================================================================================ loading
def read_jsonl(path):
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_video(path, step=1, limit=None):
    """Frames of a video as a list (index -> frame, None for the skipped ones when step > 1)."""
    cap = cv2.VideoCapture(path)
    frames = []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            frames.append(f if ok else None)
        else:
            frames.append(None)
        i += 1
        if limit is not None and i >= limit:
            break
    cap.release()
    return frames


def load_session(folder, step=1):
    """Everything replay needs from a session folder."""
    meta = read_json(os.path.join(folder, "meta.json"), {}) or {}
    summary = read_json(os.path.join(folder, "summary.json"), {}) or {}
    fps = float(meta.get("fps") or summary.get("fps") or 10)
    t0 = meta.get("video_t0_s", summary.get("video_t0_s"))
    raw = video_file(folder, "raw")             # raw.avi (round 4) or raw.mp4 (older sessions)
    frames = read_video(raw, step) if raw else []
    return {"name": os.path.basename(os.path.normpath(folder)), "folder": folder, "meta": meta, "summary": summary,
            "fps": fps, "video_t0_s": float(t0) if t0 is not None else 0.0,
            "telemetry": read_jsonl(os.path.join(folder, "telemetry.jsonl")),
            "events": read_jsonl(os.path.join(folder, "events.jsonl")),
            "detector_log": read_jsonl(os.path.join(folder, "detector.jsonl")),
            "frames": frames, "epoch": float(meta.get("start_epoch") or 0.0)}


def parse_value(text):
    """--set values: JSON when it parses (numbers, true/false, quoted strings), else the plain text."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def make_config(base=None, overrides=None, detector=None):
    """A Config with the session's settings (unknown keys ignored, missing ones at their defaults)."""
    cfg = Config(os.path.join(PI, "__no_such_config__.json"))
    for k, v in (base or {}).items():
        if k in SPEC:
            cfg.set(k, v)
    for k, v in (overrides or {}).items():
        if k not in SPEC:
            raise SystemExit(f"--set {k}: no such setting")
        cfg.set(k, v)
    if detector:
        cfg.set("vision_mode", detector)
    cfg.dirty = False
    return cfg


def load_labels(path=LABELS):
    return read_json(path, {"sessions": {}, "screenshots": {}}) or {"sessions": {}, "screenshots": {}}


# ================================================================================ head pose from telemetry
def servo_history(session):
    """The head angles recorded in the telemetry, as the car's ServoHistory (absolute times)."""
    hist = ServoHistory(keep_s=1e9)
    for row in session["telemetry"]:
        if row.get("pan") is not None and row.get("tilt") is not None and row.get("t") is not None:
            hist.record(session["epoch"] + float(row["t"]), float(row["pan"]), float(row["tilt"]))
    return hist


def install_pose(perception, cfg, hist):
    """perception.pose_at as on the car (core._camera_pose_at): servo angles at capture time minus the lag."""
    def pose_at(ts):
        a = hist.at(ts, float(cfg["cam_servo_lag_s"]))
        return None if a is None else servo_to_pose(cfg, *a)
    perception.pose_at = pose_at


# ================================================================================ what a detection looks like in px
def line_px(perception, res, w, h):
    """The detected line as an image polyline (full-frame pixels, near -> far), whatever the detector."""
    if res is None or not res.found:
        return np.zeros((0, 2))
    pts = None
    if res.metric:
        path = getattr(res, "path_m", None) or []
        if len(path) >= 2:
            try:
                cam = perception.view_camera(res, w, h)
                P = np.asarray(path, float)
                front = cam.ground_depth(P[:, 0], P[:, 1]) > 0.02
                if front.sum() >= 2:
                    pts = cam.ground_to_pixel(P[front, 0], P[front, 1])
            except Exception:
                pts = None
        if pts is None and res.points_px:
            pts = np.asarray(res.points_px, float)
    else:
        if res.points:
            sx = w / float(res.size[0])
            sy = h / float(res.size[1])
            pts = np.asarray(res.points, float) * (sx, sy)
    if pts is None:
        return np.zeros((0, 2))
    pts = np.asarray(pts, float).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return pts


def alternatives_px(perception, res, w, h):
    """TrackResult.alternatives (round-4 contract, [P]) as image polylines, when the detector provides them."""
    out = []
    for alt in getattr(res, "alternatives", None) or []:
        try:
            path = np.asarray(alt.get("path_m") or [], float)
            if len(path) < 2:
                continue
            cam = perception.view_camera(res, w, h)
            front = cam.ground_depth(path[:, 0], path[:, 1]) > 0.02
            uv = cam.ground_to_pixel(path[front, 0], path[front, 1])
            out.append({"px": np.round(uv, 1).tolist(), "score": alt.get("score"), "p_tape": alt.get("p_tape"),
                        "why": alt.get("why")})
        except Exception:
            continue
    return out


def candidates(res, n=6):
    """The tape detector's candidates (score + key features + bbox in full-frame px)."""
    m = (res.debug or {}).get("m")
    out = []
    for c in list(getattr(m, "candidates", []) or [])[:n]:
        bbox = None
        if c.contour is not None:
            x, y, bw, bh = cv2.boundingRect(c.contour)
            s = float(getattr(m, "scale", 1.0))
            bbox = [round(x * s), round(y * s), round((x + bw) * s), round((y + bh) * s)]
        out.append({"score": round(float(c.score), 2), "bbox": bbox,
                    "f": {k: c.feats[k] for k in CAND_FEATS if k in c.feats}})
    return out


# ================================================================================ geometry helpers for metrics
def _seg_dist(p, a, b):
    """Distance from points p (N,2) to segment a-b, and the parameter of the closest point."""
    ab = b - a
    L2 = float(ab @ ab)
    t = np.zeros(len(p)) if L2 < 1e-9 else np.clip(((p - a) @ ab) / L2, 0, 1)
    q = a + t[:, None] * ab
    return np.hypot(*(p - q).T), t


def polyline_distance(points, poly):
    """Distance of each point to a polyline, and the index (float, along the vertices) of the closest spot."""
    points = np.asarray(points, float).reshape(-1, 2)
    poly = np.asarray(poly, float).reshape(-1, 2)
    if len(points) == 0 or len(poly) == 0:
        return np.zeros(len(points)), np.zeros(len(points))
    if len(poly) == 1:
        return np.hypot(*(points - poly[0]).T), np.zeros(len(points))
    best = np.full(len(points), np.inf)
    where = np.zeros(len(points))
    for i in range(len(poly) - 1):
        d, t = _seg_dist(points, poly[i], poly[i + 1])
        better = d < best
        best[better] = d[better]
        where[better] = i + t[better]
    return best, where


def resample(poly, step=8.0):
    poly = np.asarray(poly, float).reshape(-1, 2)
    if len(poly) < 2:
        return poly
    seg = np.hypot(*np.diff(poly, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return poly[:1]
    ss = np.arange(0, s[-1] + 1e-6, step)
    return np.stack([np.interp(ss, s, poly[:, 0]), np.interp(ss, s, poly[:, 1])], 1)


def half_widths(lab, where):
    """Half the labelled tape width at polyline positions `where` (interpolated; default when unknown)."""
    w = lab.get("width_px") or []
    idx = [i for i, v in enumerate(w) if v]
    if not idx:
        return np.full(len(where), DEFAULT_HALF_WIDTH_PX)
    return np.interp(where, idx, [w[i] / 2.0 for i in idx])


def point_in_poly(points, poly):
    cnt = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0 for x, y in points], bool)


def label_scaled(lab, sx, sy):
    """A label in other pixel units (screenshots are labelled at their native resolution)."""
    if sx == 1.0 and sy == 1.0:
        return lab
    out = dict(lab)
    sc = np.array([sx, sy])
    out["center"] = (np.asarray(lab.get("center") or [], float).reshape(-1, 2) * sc).tolist()
    out["width_px"] = [None if v is None else v * (sx + sy) / 2 for v in (lab.get("width_px") or [])]
    out["distractors"] = [dict(d, poly=(np.asarray(d["poly"], float) * sc).tolist()) for d in lab.get("distractors", [])]
    if lab.get("floor_boundary"):
        out["floor_boundary"] = (np.asarray(lab["floor_boundary"], float) * sc).tolist()
        out["floor_limit_v"] = [v * sy for v in lab["floor_limit_v"]]
    return out


# ================================================================================ judging one frame
def judge(det, lab, w, h, cam=None, floor_limit_v=None):
    """Compare one detection (image polyline) with the hand label. Returns a dict of verdicts (JSON-able).

    found / gt: was a line reported / is the tape there ("yes", "partly", "no")
    on_tape: the reported line lies on the tape (>= 60 % of its points within half the tape width + 12 px)
    false_kind: for a line that is not on the tape: reflection / window / wall / object (the distractor polygon
        holding most of it) or "floor" (nothing labelled there: e.g. the floor edge, a joint)
    err_px: median distance of the line's points (those level with the labelled tape) to the labelled centre
    err_cm: the same on the floor (session camera model), points nearer than 1.5 m
    coverage: fraction of the labelled centre line that the detection covers (how much of the tape was seen)
    """
    out = {"gt": lab.get("tape", "no"), "found": bool(len(det) >= 2), "skip": bool(lab.get("uncertain"))}
    centre = np.asarray(lab.get("center") or [], float).reshape(-1, 2)
    if out["found"]:
        det = np.asarray(det, float)
        inside = (det[:, 0] >= -2) & (det[:, 0] <= w + 1) & (det[:, 1] >= -2) & (det[:, 1] <= h + 1)
        d_in = det[inside] if inside.sum() >= 2 else det
        on_frac = 0.0
        if out["gt"] != "no" and len(centre) >= 2:
            d, where = polyline_distance(d_in, centre)
            hw = half_widths(lab, where)
            on = d <= hw + ON_TAPE_TOL_PX
            on_frac = float(on.mean())
            ylo, yhi = centre[:, 1].min() - 8, centre[:, 1].max() + 8
            level = (d_in[:, 1] >= ylo) & (d_in[:, 1] <= yhi)
            dd = d[level] if level.any() else d
            out["err_px"] = round(float(np.median(dd)), 1)
            # how much of the labelled tape the detection covers
            samp = resample(centre, 6.0)
            dl, wl = polyline_distance(samp, resample(d_in, 4.0))
            _, wpos = polyline_distance(samp, centre)
            out["coverage"] = round(float((dl <= half_widths(lab, wpos) + ON_TAPE_TOL_PX).mean()), 2)
            if cam is not None:
                out["err_cm"] = floor_error_cm(cam, d_in[level] if level.any() else d_in, centre)
        out["on_frac"] = round(on_frac, 2)
        out["on_tape"] = bool(on_frac >= ON_TAPE_FRAC)
        if not out["on_tape"]:
            kind, best = "floor", 0.0
            for dist in lab.get("distractors", []):
                f = float(point_in_poly(d_in, dist["poly"]).mean())
                if f > best:
                    kind, best = dist["kind"], f
            out["false_kind"] = kind if best >= DISTRACTOR_FRAC else "floor"
        near = d_in[np.argmax(d_in[:, 1])]
        out["near_px"] = [round(float(near[0]), 1), round(float(near[1]), 1)]
    if len(centre) >= 1:
        near = centre[np.argmax(centre[:, 1])]
        out["label_near_px"] = [round(float(near[0]), 1), round(float(near[1]), 1)]
    if floor_limit_v is not None:
        lim = lab.get("floor_limit_v")
        if lim:
            out["floor_limit_err_px"] = round(float(max(0.0, lim[0] - floor_limit_v, floor_limit_v - lim[1])), 1)
        elif lab.get("view") == "floor":
            out["floor_limit_err_px"] = None          # no edge visible: any limit inside the floor is a mistake
            out["floor_limit_cut_px"] = round(float(max(0.0, floor_limit_v)), 1)
    return out


def floor_error_cm(cam, det_px, centre_px):
    """Median floor distance (cm) of detected points to the labelled centre line, both mapped to the floor."""
    try:
        cX, cZ = cam.pixel_to_ground(*resample(centre_px, 4.0).T)
        dX, dZ = cam.pixel_to_ground(*np.asarray(det_px, float).T)
    except Exception:
        return None
    ok_c = np.isfinite(cZ) & (cZ > 0.02) & (cZ < 1.5)
    ok_d = np.isfinite(dZ) & (dZ > 0.02) & (dZ < 1.5)
    if ok_c.sum() < 2 or ok_d.sum() < 1:
        return None
    d, _ = polyline_distance(np.stack([dX[ok_d], dZ[ok_d]], 1), np.stack([cX[ok_c], cZ[ok_c]], 1))
    return round(float(np.median(d)) * 100, 1)


# ================================================================================ summaries
def summarize(rows):
    """Metrics over judged frames (rows: dicts with a "judge" entry and "proc_ms")."""
    ev = [r for r in rows if r.get("judge") and not r["judge"]["skip"]]
    j = [r["judge"] for r in ev]
    yes = [x for x in j if x["gt"] == "yes"]
    tape = [x for x in j if x["gt"] in ("yes", "partly")]
    det = [x for x in j if x["found"]]
    on = [x for x in det if x.get("on_tape")]
    false = [x for x in det if not x.get("on_tape")]
    kinds = {}
    for x in false:
        kinds[x["false_kind"]] = kinds.get(x["false_kind"], 0) + 1
    err = [x["err_px"] for x in on if x.get("err_px") is not None]
    cm = [x["err_cm"] for x in on if x.get("err_cm") is not None]
    cov = [x["coverage"] for x in yes if x["found"] and x.get("coverage") is not None and x.get("on_tape")]
    blur_yes = [r["judge"] for r in ev if r["judge"]["gt"] == "yes" and r.get("label_blur")]
    sharp_yes = [r["judge"] for r in ev if r["judge"]["gt"] == "yes" and not r.get("label_blur")]

    def rate(a, b):
        return None if not b else round(a / b, 3)

    jumps = 0
    prev = None
    for r in ev:
        x = r["judge"]
        if prev is not None and x["found"] and prev["found"] and r.get("frame", 0) - prev.get("_frame", -9) <= 2:
            dd = abs(x["near_px"][0] - prev["near_px"][0])
            dl = abs(x["label_near_px"][0] - prev["label_near_px"][0]) \
                if x.get("label_near_px") and prev.get("label_near_px") else 0.0
            if dd - dl > JUMP_PX:
                jumps += 1
        prev = dict(x, _frame=r.get("frame", 0))
    fl = [x["floor_limit_err_px"] for x in j if x.get("floor_limit_err_px") is not None]
    proc = [r["proc_ms"] for r in rows if r.get("proc_ms") is not None]
    return {
        "frames": len(rows), "judged": len(ev), "tape_yes": len(yes), "tape_partly": len(tape) - len(yes),
        "tape_no": len(j) - len(tape), "detections": len(det), "on_tape": len(on),
        "recall_yes": rate(sum(1 for x in yes if x.get("on_tape")), len(yes)),
        "recall_any": rate(sum(1 for x in tape if x.get("on_tape")), len(tape)),
        "recall_blur": rate(sum(1 for x in blur_yes if x.get("on_tape")), len(blur_yes)),
        "recall_sharp": rate(sum(1 for x in sharp_yes if x.get("on_tape")), len(sharp_yes)),
        "precision": rate(len(on), len(det)),
        "false_lines": len(false), "false_by_kind": dict(sorted(kinds.items())),
        "false_on_no_tape": sum(1 for x in false if x["gt"] == "no"),
        "err_px_median": None if not err else round(float(np.median(err)), 1),
        "err_px_p90": None if not err else round(float(np.percentile(err, 90)), 1),
        "err_cm_median": None if not cm else round(float(np.median(cm)), 1),
        "coverage_median": None if not cov else round(float(np.median(cov)), 2),
        "jumps": jumps,
        "floor_limit_err_px_mean": None if not fl else round(float(np.mean(fl)), 1),
        "proc_ms_mean": None if not proc else round(float(np.mean(proc)), 1),
        "proc_ms_p95": None if not proc else round(float(np.percentile(proc, 95)), 1),
    }


def merge_summaries(rows_by_run):
    allrows = []
    for rows in rows_by_run:
        allrows.extend(rows)
    return summarize(allrows)


# ================================================================================ replaying one session
def _jsonable_res(res, perception, w, h, det_px):
    d = {"found": bool(res.found), "reason": res.reason, "conf": round(float(res.conf), 3),
         "err": round(float(res.err), 3), "heading": round(float(res.heading_deg), 1),
         "line_px": np.round(det_px, 1).tolist(),
         "cam_yaw": round(float(res.cam_yaw_deg), 2), "cam_pitch": round(float(res.cam_pitch_deg), 2),
         "clutter": round(float(getattr(res, "clutter", 0.0)), 3), "glare": round(float(getattr(res, "glare_frac", 0.0)), 3)}
    if res.metric and res.found:
        d.update(offset_cm=round(res.offset_m * 100, 1), curv=round(float(res.curvature), 3),
                 visible_cm=round(res.visible_m * 100, 1), end_in_view=getattr(res, "end_in_view", None))
    if res.debug.get("tape"):
        d["cands"] = candidates(res)
    for key in ("floor_limit_v", "blur"):
        v = getattr(res, key, None)
        if v is not None:
            d[key] = round(float(v), 3)
    ev = getattr(res, "evidence", None)
    if ev:
        d["evidence"] = ev
    alts = alternatives_px(perception, res, w, h)
    if alts:
        d["alternatives"] = alts
    return d


def replay_frames(frames, times, cfg, detector, session=None, labels=None, scale=None, keep_results=False):
    """Run `detector` on frames (list, None = skipped) at `times` (absolute seconds). Returns per-frame rows."""
    per = Perception(cfg)
    hist = servo_history(session) if session else None
    if hist is not None and hist.t:
        install_pose(per, cfg, hist)
    rows, results = [], []
    for k, frame in enumerate(frames):
        if frame is None:
            continue
        h, w = frame.shape[:2]
        ts = times[k]
        t0 = time.perf_counter()
        try:
            res = per.process(frame, ts, k)
        except Exception as e:          # a detector bug is a result too (as in the car's vision thread)
            res = TrackResult(ts=ts, frame_id=k, reason=f"vision error: {e!r}")
            res.debug = {}
        proc = (time.perf_counter() - t0) * 1000
        det = line_px(per, res, w, h)
        row = {"frame": k, "ts": round(ts, 3), "proc_ms": round(proc, 2), "det": _jsonable_res(res, per, w, h, det)}
        lab = (labels or {}).get(str(k))
        if lab is not None:
            if scale is not None:
                lab = label_scaled(lab, *scale)
            cam = res.debug.get("cam") if res.debug else None
            cam = cam.for_size(w, h) if cam is not None else None
            row["judge"] = judge(det, lab, w, h, cam, getattr(res, "floor_limit_v", None))
            row["label_blur"] = bool(lab.get("blur"))
        rows.append(row)
        if keep_results:
            results.append((k, frame, res, det))
    return rows, results, per


def session_times(session):
    return [session["epoch"] + session["video_t0_s"] + k / session["fps"] for k in range(len(session["frames"]))]


# ================================================================================ open-loop pilot
def open_loop(session, results, cfg, model):
    """Feed the replayed detections + recorded wheel commands to a pilot, at the recorded telemetry times."""
    from car.controller import SteeringController
    from car.pilots import ModelBank
    if model == "simple" or model == "pid":
        pilot = SteeringController()
    else:
        cfg.set("auto_model", model)
        pilot = ModelBank()
        pilot.select(cfg, None)
    pilot.reset()
    by_ts = sorted(((r.ts, r) for _, _, r, _ in results), key=lambda x: x[0])
    rows, last_t, i, cur = [], None, 0, None
    for tel in session["telemetry"]:
        t = tel.get("t")
        if t is None or t < 0 or tel.get("mode") != "auto":
            continue
        now = session["epoch"] + float(t)
        dt = 0.05 if last_t is None else min(max(now - last_t, 1e-3), 0.1)
        last_t = now
        while i < len(by_ts) and by_ts[i][0] <= now:
            cur = by_ts[i][1]
            i += 1
        fresh = cur if cur is not None and now - cur.ts < 0.5 else None
        try:
            out = pilot.update(fresh, cfg, now, dt, False)
        except Exception as e:
            rows.append({"t": t, "error": repr(e)})
            continue
        wl, wr = (tel.get("wheels") or [0.0, 0.0])[:2]
        if hasattr(pilot, "observe"):
            pilot.observe(now, dt, cfg, wl or 0.0, wr or 0.0, tel.get("steer") or 0.0)
        row = {"t": t, "steer_rec": tel.get("steer"), "speed_rec": tel.get("speed"), "state_rec": tel.get("state"),
               "steer_new": round(float(out.steer), 3), "speed_new": round(float(out.speed), 1),
               "state_new": out.state, "stop": bool(out.stop)}
        trk = getattr(pilot, "tracking", None)          # [T] smart tracking: what the layer did on this tick
        if trk is not None:
            row.update(frame=None if fresh is None else fresh.frame_id, map=trk.map.status,
                       recovery=trk.recovery.phase, line_used=trk.hyp.used, rivals=len(trk.hyp.hyps),
                       head_yaw=(trk.head_request or {}).get("yaw_deg"))
        rows.append(row)
    return rows


def open_loop_summary(rows):
    ok = [r for r in rows if "error" not in r and r.get("steer_rec") is not None]
    if not ok:
        return {}
    ds = [abs(r["steer_new"] - r["steer_rec"]) for r in ok]
    return {"ticks": len(ok), "steer_diff_mean": round(float(np.mean(ds)), 3),
            "steer_sign_disagree": sum(1 for r in ok if r["steer_new"] * r["steer_rec"] < -0.01),
            "speed_rec_mean": round(float(np.mean([r["speed_rec"] or 0 for r in ok])), 1),
            "speed_new_mean": round(float(np.mean([r["speed_new"] for r in ok])), 1),
            "would_stop_at": next((r["t"] for r in ok if r["stop"]), None),
            "states_new": sorted({r["state_new"] for r in ok}),
            # [T] lost-line recovery phases and line candidates other than the detector's choice that went to the map
            "recovery": sorted({r["recovery"] for r in ok if r.get("recovery")}),
            "alternatives_used": sum(1 for r in ok if r.get("line_used") not in (None, "chosen")
                                     and r.get("map") in ("accepted", "relock"))}


# ================================================================================ drawing
LAB_COLOURS = {"reflection": (255, 0, 255), "window": (255, 255, 0), "wall": (0, 140, 255), "object": (0, 0, 255)}


def draw_labels(img, lab, scale=1.0):
    if not lab:
        return img
    for d in lab.get("distractors", []):
        cv2.polylines(img, [np.int32(np.asarray(d["poly"], float) * scale)], True, LAB_COLOURS.get(d["kind"], (200,) * 3),
                      1, cv2.LINE_AA)
    if lab.get("floor_boundary"):
        cv2.polylines(img, [np.int32(np.asarray(lab["floor_boundary"], float) * scale)], False, (0, 165, 255), 2)
    c = np.asarray(lab.get("center") or [], float).reshape(-1, 2)
    if len(c) >= 2:
        cv2.polylines(img, [np.int32(c * scale)], False, (0, 255, 0) if lab["tape"] == "yes" else (0, 255, 255), 2,
                      cv2.LINE_AA)
    return img


def _text(img, txt, org, col=(255, 255, 255), size=0.5):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, size, col, 1, cv2.LINE_AA)


def recorded_panel(frame, tel, lab):
    """Left panel when there is no overlay.mp4: the raw frame, what the car reported, the labels."""
    img = draw_labels(frame.copy(), lab)
    if tel:
        d = tel.get("det") or {}
        h, w = img.shape[:2]
        if d.get("found"):
            # the recorded detection as an arrow: lateral error at the bottom, heading up the picture
            x0 = w / 2 * (1 + float(d.get("err") or 0.0))
            ang = math.radians(float(d.get("heading") or 0.0))
            x1, y1 = x0 + 160 * math.sin(ang), h - 20 - 160 * math.cos(ang)
            cv2.arrowedLine(img, (int(x0), h - 20), (int(x1), int(y1)), (255, 120, 0), 3, cv2.LINE_AA, tipLength=0.15)
        _text(img, f"REC t {tel.get('t', 0):+.2f}s {str(tel.get('state', '')).upper()} speed {tel.get('speed') or 0:.0f}% "
                   f"steer {tel.get('steer') or 0:+.2f}", (8, 20))
        _text(img, f"det {'found' if d.get('found') else 'none'} conf {d.get('conf') or 0:.2f} "
                   f"err {d.get('err') or 0:+.2f} head {d.get('heading') or 0:+.0f}", (8, 42))
    return img


def new_panel(per, frame, res, det, lab, row):
    try:
        img = per.render("overlay", frame, res)
        img = frame.copy() if img is frame else img.copy()
    except Exception:
        img = frame.copy()
    if img.shape[:2] != frame.shape[:2]:
        img = cv2.resize(img, (frame.shape[1], frame.shape[0]))
    draw_labels(img, lab)
    if len(det) >= 2:
        cv2.polylines(img, [np.int32(det)], False, (255, 80, 0), 2, cv2.LINE_AA)
    j = row.get("judge") or {}
    verdict = "" if not j else ("ON TAPE" if j.get("on_tape") else
                                (f"FALSE ({j.get('false_kind')})" if j.get("found") else
                                 ("MISSED" if j.get("gt") == "yes" else "none")))
    _text(img, f"NEW {per.cfg['vision_mode']}  {verdict}  err {j.get('err_px', '-')} px  {row.get('proc_ms', 0):.0f} ms",
          (8, 20), (120, 255, 120) if j.get("on_tape") else (120, 160, 255))
    return img


def write_video(path, session, results, per, rows, labels, fps=10):
    by_frame = {r["frame"]: r for r in rows}
    ov = video_file(session["folder"], "overlay")
    overlay = read_video(ov) if ov else []
    det_log = session.get("detector_log") or []
    det_t = np.array([float(r.get("t", 0.0)) for r in det_log]) if det_log else np.zeros(0)
    tel = session["telemetry"]
    tel_t = np.array([float(r.get("t", 0.0)) for r in tel]) if tel else np.zeros(0)
    vw = None
    for k, frame, res, det in results:
        t_rel = session["video_t0_s"] + k / session["fps"]
        trow = tel[int(np.argmin(np.abs(tel_t - t_rel)))] if len(tel_t) else None
        lab = (labels or {}).get(str(k))
        left = overlay[k].copy() if k < len(overlay) and overlay[k] is not None else None
        left = recorded_panel(frame, trow, lab) if left is None else draw_labels(left, lab)
        if len(det_t):          # the line the car's detector chose then (detector.jsonl, round 4 recordings)
            drow = det_log[int(np.argmin(np.abs(det_t - t_rel)))]
            if drow.get("line") and abs(float(drow.get("t", 0.0)) - t_rel) < 0.08:
                cv2.polylines(left, [np.int32(drow["line"])], False, (0, 140, 255), 2, cv2.LINE_AA)
        right = new_panel(per, frame, res, det, lab, by_frame.get(k, {}))
        img = np.hstack([left, right])
        _text(img, f"{session['name']}  frame {k}", (8, img.shape[0] - 10), (255, 255, 255), 0.45)
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        vw.write(img)
    if vw is not None:
        vw.release()


# ================================================================================ high level
def run_session(folder, detector=None, overrides=None, labels=None, step=1, out=None, video=None, pilot=None,
                quiet=False):
    """Replay one session. detector None = the session's own `vision_mode`. Returns (summary, rows, extra)."""
    session = load_session(folder, step)
    base = (session["meta"] or {}).get("config") or {}
    cfg = make_config(base, overrides, detector)
    det_name = cfg["vision_mode"]
    lab_all = load_labels() if labels is None else labels
    labs = ((lab_all.get("sessions") or {}).get(session["name"]) or {}).get("frames")
    keep = bool(video or pilot)
    rows, results, per = replay_frames(session["frames"], session_times(session), cfg, det_name, session, labs,
                                       keep_results=keep)
    summ = summarize(rows) if labs else {"frames": len(rows), "judged": 0}
    summ.update(session=session["name"], detector=det_name)
    extra = {}
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"{session['name']}_{det_name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    if video:
        write_video(video, session, results, per, rows, labs, int(round(session["fps"])))
        extra["video"] = video
    if pilot:
        ol = open_loop(session, results, make_config(base, overrides, detector), pilot)
        extra["open_loop"] = ol
        extra["open_loop_summary"] = open_loop_summary(ol)
    return summ, rows, extra


def run_screenshots(detector, overrides=None, labels=None, base_cfg=None, out=None, names=None):
    """The screenshots (another camera): each one is cropped to its picture, scaled to 480 rows, run alone."""
    lab_all = load_labels() if labels is None else labels
    shots = lab_all.get("screenshots") or {}
    rows = []
    for fn, lab in sorted(shots.items()):
        if names and fn not in names:
            continue
        img = cv2.imread(os.path.join(REAL, "screenshots", fn))
        if img is None:
            continue
        x0, y0, x1, y1 = lab["crop"]
        crop = img[y0:y1, x0:x1]
        s = 480.0 / crop.shape[0]
        frame = cv2.resize(crop, (int(round(crop.shape[1] * s)), 480), interpolation=cv2.INTER_AREA)
        cfg = make_config(base_cfg, overrides, detector)
        r, results, per = replay_frames([frame], [time.time()], cfg, detector, None, {"0": lab}, scale=(s, s),
                                        keep_results=bool(out))
        for row in r:
            row["shot"] = fn
        rows.extend(r)
        if out and results:
            os.makedirs(out, exist_ok=True)
            k, fr, res, det = results[0]
            cv2.imwrite(os.path.join(out, f"{fn[:-4]}_{detector}.jpg"),
                        new_panel(per, fr, res, det, label_scaled(lab, s, s), r[0]))
    summ = summarize(rows)
    summ.update(session="screenshots", detector=detector)
    return summ, rows


def session_folders(root=None):
    root = root or os.path.join(REAL, "sessions")
    return sorted(p for p in glob.glob(os.path.join(root, "*")) if video_file(p, "raw"))


COLS = (("session", 28), ("detector", 8), ("judged", 6), ("recall_yes", 10), ("recall_any", 10), ("precision", 9),
        ("false_lines", 11), ("err_px_median", 13), ("err_cm_median", 13), ("jumps", 5), ("proc_ms_mean", 12))


def table(summaries):
    head = " ".join(f"{name:>{w}}" for name, w in COLS)
    lines = [head, "-" * len(head)]
    for s in summaries:
        lines.append(" ".join(f"{str('-' if s.get(name) is None else s.get(name))[:w]:>{w}}" for name, w in COLS))
        if s.get("false_by_kind"):
            lines.append(f"{'':>29}false lines by kind: {s['false_by_kind']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay recorded sessions through the current perception.")
    ap.add_argument("session", nargs="?", help="session folder (with raw.avi or raw.mp4, meta.json, telemetry.jsonl)")
    ap.add_argument("--all", action="store_true", help="every session in tests/data/real/sessions + the screenshots")
    ap.add_argument("--sessions", default=None, help="folder of sessions for --all (default: the real test data)")
    ap.add_argument("--detector", default=None,
                    help="tape | simple | birdseye, comma-separated for several; default: the session's own "
                         "(--all: tape,simple)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting (repeatable)")
    ap.add_argument("--step", type=int, default=1, help="replay one frame in N (faster, tracking less faithful)")
    ap.add_argument("--labels", default=LABELS, help="labels.json")
    ap.add_argument("--out", default=None, help="folder for the per-frame JSONL files (and screenshot pictures)")
    ap.add_argument("--video", default=None, help="side-by-side video of the (single) session")
    ap.add_argument("--videos", default=None, help="--all: folder for one side-by-side video per session")
    ap.add_argument("--pilot", default=None, help="open-loop pilot: simple | pursuit | stanley | predictive | hybrid |"
                                                  " cautious")
    ap.add_argument("--json", default=None, help="write the summaries to this JSON file")
    ap.add_argument("--no-shots", action="store_true", help="--all: skip the screenshots")
    a = ap.parse_args(argv)

    overrides = {}
    for kv in a.set:
        if "=" not in kv:
            raise SystemExit(f"--set {kv}: expected KEY=VALUE")
        k, v = kv.split("=", 1)
        overrides[k.strip()] = parse_value(v.strip())
    labels = load_labels(a.labels)
    t_start = time.time()
    summaries, extras = [], {}
    if a.all:
        dets = (a.detector or "tape,simple").split(",")
        folders = session_folders(a.sessions)
        per_det = {d: [] for d in dets}
        base_cfg = None
        for folder in folders:
            for d in dets:
                video = os.path.join(a.videos, f"{os.path.basename(folder)}_{d}.mp4") if a.videos else None
                if video:
                    os.makedirs(a.videos, exist_ok=True)
                s, rows, extra = run_session(folder, d, overrides, labels, a.step, a.out, video, a.pilot)
                summaries.append(s)
                per_det[d].append(rows)
                if extra.get("open_loop_summary"):
                    extras[f"{s['session']}_{d}"] = extra["open_loop_summary"]
            if base_cfg is None:
                base_cfg = (read_json(os.path.join(folder, "meta.json"), {}) or {}).get("config")
        if not a.no_shots:
            for d in dets:
                s, rows = run_screenshots(d, overrides, labels, base_cfg, a.out)
                summaries.append(s)
        for d in dets:
            tot = merge_summaries(per_det[d])
            tot.update(session="ALL SESSIONS", detector=d)
            summaries.append(tot)
    elif a.session:
        dets = a.detector.split(",") if a.detector else [None]
        for d in dets:
            video = a.video if len(dets) == 1 else (a.video and a.video.replace(".mp4", f"_{d}.mp4"))
            s, rows, extra = run_session(a.session, d, overrides, labels, a.step, a.out, video, a.pilot)
            summaries.append(s)
            if extra.get("open_loop"):
                extras[f"{s['session']}_{s['detector']}"] = extra["open_loop_summary"]
                print(f"open loop ({a.pilot}) on {s['detector']}:")
                for r in extra["open_loop"][::4]:
                    if "error" in r:
                        print(f"  t {r['t']:+6.2f}  error {r['error']}")
                        continue
                    print(f"  t {r['t']:+6.2f}  rec {r['state_rec']:>7} steer {r['steer_rec']:+.2f} speed "
                          f"{r['speed_rec']:5.1f}   new {r['state_new']:>7} steer {r['steer_new']:+.2f} speed "
                          f"{r['speed_new']:5.1f}{'  STOP' if r['stop'] else ''}")
    else:
        ap.error("give a session folder or --all")
    print(table(summaries))
    if extras:
        print("open loop:", json.dumps(extras, indent=1))
    print(f"({time.time() - t_start:.1f} s)")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"summaries": summaries, "open_loop": extras, "overrides": overrides}, f, indent=1)
    return summaries


if __name__ == "__main__":
    main()

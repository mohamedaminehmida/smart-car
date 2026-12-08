"""Open-loop replay of recorded runs through the ATLAS perception (car/atlas/), to see how it behaves on the REAL floor.

    python3 tools/atlas_replay.py SESSION_DIR [SESSION_DIR ...] [--out DIR] [--video] [--every N] [--set key=value]
    python3 tools/atlas_replay.py /path/to/sessions/* --out /tmp/atlas_replay --set cam_pitch_deg+=3

What it does, per session (a folder with raw.avi, meta.json, telemetry.jsonl; a folder that only holds a folder of
the same name is entered):
  * the car's settings at the time (meta.json "config", via tools/replay.make_config) with auto_model = atlas and the
    --set overrides (key=value sets, key+=value / key-=value shift a number);
  * a Perception (the car's own: camera model of the head pose, floor limit, then AtlasEngine.process) wired to
      - an Odometry fed with every telemetry row (wheels [L, R] %, steer) up to the frame's time, as on the car
        (--vodo also feeds the recorded visual-odometry speed, as the car's pilots do);
      - the recorded servo history (tools/replay.servo_history) for the head pose and engine._head_moving;
  * every raw.avi frame in time order (frame k at start_epoch + video_t0_s + k / fps). A frame that repeats the
    previous one (the recorder writes at a fixed rate and repeats the last picture when none is new) is not fed
    again: its row copies the previous result and is marked "repeat".
  * open loop: the head and the wheels did what the OLD pilot commanded. ATLAS's own head planner still runs, but its
    commands are not executed, so its "the head is settling" penalty (HeadPlanner.settling) is switched off by default
    (--keep-settle keeps it). The head motion that really happened still counts (engine._head_moving).

Writes in --out (default ./atlas_replay_out):
  <session>/frames.jsonl     one row per video frame (found, seen length, conf, tape_frac, quality, width, ms, ...)
  <session>/summary.json     per-session numbers (detection vs the frame labels, false lines, width, timing, ...)
  <session>/sheet_XX.jpg     contact sheets: [camera overlay | floor map] every --every frames
  <session>/atlas.mp4        with --video: the same two views side by side, every frame
  all_summary.json           every session + the totals (when several sessions were given)

Labels: tools/atlas_data/labels.json {session: {"tape": [[a, b], ...], "none": [[a, b], ...]}} (inclusive frame
ranges of raw.avi; "none" = no tape anywhere in the picture). On "none" frames a path is split into
  memory   the path was there when the stretch started and is still within --mem-s seconds and --mem-m metres
  stale    the same path, kept longer than that
  new      a path that appeared after the stretch started: a false line
and "in_view" says whether the path's seen points project into this very picture (where the label says there is
no tape).
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PI = os.path.dirname(HERE)
sys.path.insert(0, PI)
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import replay as rp  # noqa: E402  (tools/replay.py: session loading, config, servo history)
from car.atlas import views as atlas_views  # noqa: E402
from car.atlas.engine import CAM_DELAY_S, pose_at  # noqa: E402
from car.atlas.vision import PH, PW  # noqa: E402
from car.config import SPEC  # noqa: E402
from car.linemap import Odometry  # noqa: E402
from car.perception import Perception  # noqa: E402

LABELS = os.path.join(HERE, "atlas_data", "labels.json")
REPEAT_DIFF = 1.0          # mean absolute difference (grey levels) under which a frame repeats the previous one
TILE_W, TILE_H = 320, 240  # contact sheet: camera tile; the map tile is TILE_H x TILE_H
SHEET_COLS, SHEET_ROWS = 2, 6


# ================================================================================ inputs
def session_dir(path):
    """The folder that holds raw.avi (a folder that only wraps a folder of the same name is entered)."""
    path = os.path.normpath(path)
    if rp.video_file(path, "raw"):
        return path
    inner = os.path.join(path, os.path.basename(path))
    if rp.video_file(inner, "raw"):
        return inner
    return None


def parse_sets(items, base):
    """--set key=value / key+=value / key-=value -> overrides dict (relative ones use the session's value)."""
    out = {}
    for kv in items:
        if "=" not in kv:
            raise SystemExit(f"--set {kv}: expected KEY=VALUE")
        k, v = kv.split("=", 1)
        k = k.strip()
        rel = 0
        if k.endswith("+"):
            k, rel = k[:-1].strip(), 1
        elif k.endswith("-"):
            k, rel = k[:-1].strip(), -1
        if k not in SPEC:
            raise SystemExit(f"--set {k}: no such setting")
        val = rp.parse_value(v.strip())
        if rel:
            cur = base.get(k, SPEC[k].default)
            val = float(cur) + rel * float(val)
        out[k] = val
    return out


def load_frame_labels(path, name):
    d = (rp.read_json(path, {}) or {}).get(name) or {}
    lab = {}
    for kind in ("tape", "none"):
        for a, b in d.get(kind) or []:
            for k in range(int(a), int(b) + 1):
                lab[k] = kind
    stretches = [(int(a), int(b)) for a, b in d.get("none") or []]
    return lab, stretches, bool(d)


# ================================================================================ per-frame measurements
def path_in_view(res, cam, p):
    """Seen path points ahead of the car that project into this picture, and the share of them on tape-like pixels."""
    if not res.found or not getattr(res, "path_m", None):
        return 0, None
    P = np.asarray(res.path_m, float)
    uv = cam.ground_to_pixel(P[:, 0], P[:, 1])
    dep = cam.ground_depth(P[:, 0], P[:, 1])
    ok = (dep > 0.03) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= max(cam.horizon_v(), 0)) \
        & (uv[:, 1] < cam.height)
    n = int(ok.sum())
    if not n or p is None:
        return n, None
    u = np.clip((uv[ok, 0] * PW / cam.width).astype(int), 0, PW - 1)
    v = np.clip((uv[ok, 1] * PH / cam.height).astype(int), 0, PH - 1)
    return n, round(float(np.mean(p[v, u] > 0.5)), 2)


def path_across(res, cam, p, rows_frac=(0.85, 0.7)):
    """Where the path crosses the tape in the picture: (u_path - u_run_centre) / run_width on low rows of the
    tape-likeness image (0 = on the tape's centre line, +-0.5 = on its edge, None = not measurable). The median
    over the rows where both the path and a run of tape-like pixels are present."""
    if not res.found or not getattr(res, "path_m", None) or p is None:
        return None
    P = np.asarray(res.path_m, float)
    if len(P) < 2:
        return None
    c = cam.for_size(PW, PH)
    uv = c.ground_to_pixel(P[:, 0], P[:, 1])
    dep = c.ground_depth(P[:, 0], P[:, 1])
    ok = (dep > 0.03) & np.all(np.isfinite(uv), axis=1)
    uv = uv[ok]
    if len(uv) < 2:
        return None
    out = []
    for f in rows_frac:
        r = int(PH * f)
        v = r + 0.5
        # the path's column on this row (first crossing along the path)
        u = None
        for a, b in zip(uv[:-1], uv[1:]):
            if (a[1] - v) * (b[1] - v) <= 0 and abs(b[1] - a[1]) > 1e-6:
                u = a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
                break
        if u is None or not (0 <= u < PW):
            continue
        runs = [(a, b) for a, b in _runs(p[r] > 0.5) if b - a >= 2]
        if not runs:
            continue
        a, b = min(runs, key=lambda x: 0 if x[0] <= u <= x[1] + 1 else min(abs(u - x[0]), abs(u - x[1] - 1)))
        if not (a - 3 <= u <= b + 4):
            continue
        out.append((u - (a + b + 1) / 2.0) / (b + 1 - a))
    return None if not out else round(float(np.median(out)), 3)


def _runs(row):
    """(start, end) of the runs of True in a 1-D bool array."""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def image_width_cm(p, cam):
    """Tape width (cm) measured in this single picture with the camera model (independent of the map): the widest
    run of tape-like pixels on two low rows, the cut corrected for the tape's direction on the floor."""
    if p is None:
        return None
    c = cam.for_size(PW, PH)
    rows = (int(PH * 0.88), int(PH * 0.72))
    found = []
    for r in rows:
        runs = [(a, b) for a, b in _runs(p[r] > 0.5) if b - a >= 2 and a > 0 and b < PW - 1]
        if not runs:
            return None
        a, b = max(runs, key=lambda x: x[1] - x[0])
        # (CameraModel: pixel i spans [i, i + 1]; the run's edges are a and b + 1)
        X, Z = c.pixel_to_ground(np.array([float(a), b + 1.0, (a + b + 1) / 2.0]), np.array([r + 0.5] * 3))
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Z))):
            return None
        found.append((X, Z))
    (X0, Z0), (X1, Z1) = found
    cut = math.hypot(X0[1] - X0[0], Z0[1] - Z0[0])
    tx, tz = X1[2] - X0[2], Z1[2] - Z0[2]
    tn = math.hypot(tx, tz)
    if tn < 0.01:
        return None
    cx, cz = (X0[1] - X0[0]) / max(cut, 1e-9), (Z0[1] - Z0[0]) / max(cut, 1e-9)
    sin_a = abs(cx * tz - cz * tx) / tn          # angle between the cut and the tape's direction
    if sin_a < 0.5:
        return None
    return round(cut * sin_a * 100, 2)


def old_detector_index(session):
    rows = session.get("detector_log") or []
    t = np.array([float(r.get("t", 0.0)) for r in rows]) if rows else np.zeros(0)
    return rows, t


# ================================================================================ drawing
def _put(img, text, org, col=(255, 255, 255), scale=0.45):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def views(frame, res, engine):
    ov = atlas_views.overlay(frame, res, engine)
    tv = atlas_views.topview(res, engine)[:, 80:560]           # the map itself (480 x 480)
    return ov, tv


def tile(ov, tv, row):
    a = cv2.resize(ov, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(tv, (TILE_H, TILE_H), interpolation=cv2.INTER_AREA)
    img = np.hstack([a, b])
    lab = row.get("label") or "-"
    col = (120, 255, 120) if lab == "tape" else ((120, 120, 255) if lab == "none" else (220, 220, 220))
    _put(img, f"#{row['frame']} {lab.upper()}{' rep' if row.get('repeat') else ''}  old:{'Y' if row.get('old_found') else 'n'}",
         (4, 14), col, 0.42)
    w = row.get("width_cm")
    _put(img, f"q{row.get('quality', 0):.2f} w{'-' if w is None else '%.1f' % w} d{row.get('odo_s', 0):.2f}m",
         (TILE_W + 4, TILE_H - 22), (230, 230, 230), 0.38)
    return img


def write_sheets(tiles, folder):
    files = []
    per = SHEET_COLS * SHEET_ROWS
    for si in range(0, len(tiles), per):
        chunk = tiles[si:si + per]
        h, w = chunk[0].shape[:2]
        while len(chunk) % SHEET_COLS:
            chunk.append(np.zeros((h, w, 3), np.uint8))
        rows = [np.hstack(chunk[i:i + SHEET_COLS]) for i in range(0, len(chunk), SHEET_COLS)]
        fn = os.path.join(folder, "sheet_%02d.jpg" % (si // per))
        cv2.imwrite(fn, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        files.append(fn)
    return files


# ================================================================================ one session
def replay_session(folder, args, out_root):
    session = rp.load_session(folder)
    name = session["name"]
    base = (session["meta"] or {}).get("config") or {}
    overrides = parse_sets(args.set, base)
    overrides.setdefault("auto_model", "atlas")
    cfg = rp.make_config(base, overrides)
    labels, none_stretches, labelled = load_frame_labels(args.labels, name)
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)

    per = Perception(cfg)
    hist = rp.servo_history(session)
    if hist.t:
        rp.install_pose(per, cfg, hist)
    eng = per.atlas
    odo = Odometry()
    eng.odo = odo
    eng.servo_hist = hist if hist.t else None
    head_now = {"v": None}
    eng.servo_now = lambda: head_now["v"]
    if not args.keep_settle:
        eng.head.settling = lambda now: False     # open loop: ATLAS's head commands are never executed

    tel = [r for r in session["telemetry"] if r.get("t") is not None]
    tel.sort(key=lambda r: float(r["t"]))
    det_rows, det_t = old_detector_index(session)
    epoch, fps, t0v = session["epoch"], session["fps"], session["video_t0_s"]
    times = rp.session_times(session)

    rows, tiles, errors = [], [], []
    ti, last_now = 0, None
    prev_fed, prev_row = None, None
    pose_prev = None
    map_dist = 0.0
    vw = None
    proc_ms, eng_ms = [], []
    for k, frame in enumerate(session["frames"]):
        if frame is None:
            continue
        ts = times[k]
        # the telemetry up to this frame -> odometry + current head
        while ti < len(tel) and epoch + float(tel[ti]["t"]) <= ts:
            r = tel[ti]
            now = epoch + float(r["t"])
            dt = 0.05 if last_now is None else min(max(now - last_now, 1e-3), 0.1)
            last_now = now
            wl, wr = ((r.get("wheels") or [0.0, 0.0]) + [0.0, 0.0])[:2]
            if args.vodo:
                vo = r.get("vodo") or {}
                odo.measured(vo.get("speed_mps"), vo.get("moving"), now, now)
            odo.observe(now, dt, cfg, float(wl or 0.0), float(wr or 0.0), float(r.get("steer") or 0.0))
            if r.get("pan") is not None and r.get("tilt") is not None:
                head_now["v"] = (float(r["pan"]), float(r["tilt"]))
            ti += 1
        t_rel = t0v + k / fps
        old = None
        if len(det_t):
            j = int(np.argmin(np.abs(det_t - t_rel)))
            if abs(det_t[j] - t_rel) < 0.15:
                old = bool(det_rows[j].get("found"))
        repeat = prev_fed is not None and float(np.mean(cv2.absdiff(frame, prev_fed))) < REPEAT_DIFF
        if repeat and prev_row is not None:
            row = dict(prev_row, frame=k, t=round(t_rel, 3), repeat=True, label=labels.get(k), old_found=old,
                       odo_s=round(float(odo.distance), 3))
            row.pop("ms", None)
            row.pop("proc_ms", None)
            rows.append(row)
            res_draw = None
        else:
            prev_fed = frame
            tp = time.perf_counter()
            try:
                res = per.process(frame, ts, k)
            except Exception:
                tb = traceback.format_exc()
                if len(errors) < 5:
                    errors.append({"frame": k, "traceback": tb})
                prev_row = None
                rows.append({"frame": k, "t": round(t_rel, 3), "error": tb.strip().splitlines()[-1],
                             "label": labels.get(k), "old_found": old})
                continue
            pms = (time.perf_counter() - tp) * 1e3
            snap = res.debug.get("atlas")
            ems = float(sum(snap.ms.values())) if snap is not None else None
            proc_ms.append(pms)
            if ems is not None:
                eng_ms.append(ems)
            cam = res.debug.get("cam")
            n_view, on_p = path_in_view(res, cam, eng.p_last)
            path = snap.path if snap is not None else None
            if pose_prev is not None and snap is not None:
                map_dist += math.hypot(snap.pose[0] - pose_prev[0], snap.pose[1] - pose_prev[1])
            pose_prev = snap.pose if snap is not None else pose_prev
            info = snap.info if snap is not None else {}
            row = {"frame": k, "t": round(t_rel, 3), "repeat": False, "label": labels.get(k), "old_found": old,
                   "found": bool(res.found), "reason": res.reason,
                   "seen_cm": round(res.visible_m * 100, 1) if res.found else 0.0,
                   "path_seen_cm": round(path.seen_len * 100, 1) if path is not None else 0.0,
                   "path_len_cm": round(float(path.s[-1]) * 100, 1) if path is not None else 0.0,
                   "strength": round(float(path.strength), 3) if path is not None else None,
                   "end": path.end if path is not None else None,
                   "conf": round(float(res.conf), 3) if res.found else 0.0,
                   "offset_cm": round(res.offset_m * 100, 1) if res.found else None,
                   "heading_deg": round(res.heading_deg, 1) if res.found else None,
                   "tape_frac": round(float(info.get("tape_frac", 0.0)), 4),
                   "sharp": round(float(info.get("sharp", 0.0)), 3), "burnt": round(float(info.get("burnt", 0.0)), 3),
                   "quality": float(info.get("quality", 0.0)), "model": info.get("model"),
                   "width_cm": None if eng.width_m is None else round(eng.width_m * 100, 2),
                   "img_width_cm": image_width_cm(eng.p_last, cam) if labels.get(k) == "tape" else None,
                   "in_view": n_view, "on_p": on_p,
                   "across": path_across(res, cam, eng.p_last) if labels.get(k) == "tape" else None,
                   "reg_n": eng.reg["n"], "reg_applied": eng.reg["applied"],
                   "corr": [round(eng.corr[0] * 100, 2), round(eng.corr[1] * 100, 2), round(math.degrees(eng.corr[2]), 2)],
                   "pose": [round(v, 4) for v in snap.pose] if snap is not None else None,
                   "odo_pose": [round(v, 4) for v in pose_at(odo, ts - CAM_DELAY_S)],
                   "odo_s": round(float(odo.distance), 3),
                   "map_s": round(map_dist, 3), "head": snap.head_reason if snap is not None else "",
                   "ms": {a: round(b, 2) for a, b in (snap.ms.items() if snap is not None else [])},
                   "engine_ms": None if ems is None else round(ems, 2), "proc_ms": round(pms, 2)}
            rows.append(row)
            prev_row = row
            res_draw = res
        if res_draw is not None and (args.video or k % args.every == 0):
            ov, tv = views(frame, res_draw, eng)
            if k % args.every == 0:
                tiles.append(tile(ov, tv, rows[-1]))
            if args.video:
                img = np.hstack([ov, cv2.resize(tv, (480, 480))])
                _put(img, f"{name}  frame {k}  label {rows[-1].get('label') or '-'}", (8, 470))
                if vw is None:
                    vw = cv2.VideoWriter(os.path.join(out, "atlas.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         int(round(fps)), (img.shape[1], img.shape[0]))
                vw.write(img)
        elif repeat and k % args.every == 0 and tiles is not None and prev_row is not None:
            pass                                              # (repeats are not drawn again)
    if vw is not None:
        vw.release()
    with open(os.path.join(out, "frames.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    sheets = write_sheets(tiles, out) if tiles and not args.no_sheets else []
    summ = summarize(rows, none_stretches, args)
    summ.update(session=name, labelled=labelled, overrides={k: v for k, v in overrides.items()},
                distance_m_est=session["summary"].get("distance_m_est"), odo_m=round(float(odo.distance), 3),
                frames_video=len(session["frames"]), sheets=[os.path.basename(s) for s in sheets],
                errors=errors, cfg={k: cfg[k] for k in ("cam_height_cm", "cam_pitch_deg", "cam_hfov_deg",
                                                         "cam_calib_tilt", "cam_calib_pan", "tape_width_cm",
                                                         "wheelbase_cm", "car_speed_mps", "steer_mode")},
                proc_ms_all=[round(v, 2) for v in proc_ms], engine_ms_all=[round(v, 2) for v in eng_ms])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    return summ, rows


# ================================================================================ numbers
def _pct(a, b):
    return None if not b else round(100.0 * a / b, 1)


def _med(v):
    v = [x for x in v if x is not None]
    return None if not v else round(float(np.median(v)), 2)


def _p95(v):
    v = [x for x in v if x is not None]
    return None if not v else round(float(np.percentile(v, 95)), 2)


def summarize(rows, none_stretches, args):
    ok = [r for r in rows if "error" not in r]
    tape = [r for r in ok if r.get("label") == "tape"]
    none = [r for r in ok if r.get("label") == "none"]
    by_frame = {r["frame"]: r for r in rows}
    # classify the paths on "none" frames
    cls = {"memory": 0, "stale": 0, "new": 0}
    cls_view = {"memory": 0, "stale": 0, "new": 0}         # ... of which the path is drawn INTO this picture
    in_view_none = 0
    new_frames = []
    for a, b in none_stretches:
        start = by_frame.get(a)
        before = by_frame.get(a - 1)
        if start is None:
            continue
        carried = bool(before and before.get("found")) or bool(start.get("found"))
        carried = carried and a > 0
        cont = carried
        for k in range(a, b + 1):
            r = by_frame.get(k)
            if r is None or "error" in r:
                cont = False
                continue
            if not r.get("found"):
                cont = False
                continue
            if r.get("in_view"):
                in_view_none += 1
            dt = r["t"] - start["t"]
            ds = r.get("odo_s", 0.0) - start.get("odo_s", 0.0)
            if cont and dt <= args.mem_s and ds <= args.mem_m:
                kind = "memory"
            elif cont:
                kind = "stale"
            else:
                kind = "new"
                new_frames.append(k)
            cls[kind] += 1
            if r.get("in_view"):
                cls_view[kind] += 1
    old_tape = [r for r in tape if r.get("old_found") is not None]
    old_none = [r for r in none if r.get("old_found") is not None]
    widths = [r["width_cm"] for r in ok if r.get("width_cm") is not None]
    fed = [r for r in ok if not r.get("repeat")]
    last = fed[-1] if fed else {}
    # registration corrections: how much the map pose was moved while the odometry stood still / moved
    still_cm = move_cm = rot_still = rot_move = 0.0
    n_still = 0
    for a, b in zip(fed, fed[1:]):
        dc = math.hypot(b["corr"][0] - a["corr"][0], b["corr"][1] - a["corr"][1])
        dr = abs(b["corr"][2] - a["corr"][2])
        if b["odo_s"] - a["odo_s"] < 1e-3:
            still_cm += dc
            rot_still += dr
            n_still += 1
        else:
            move_cm += dc
            rot_move += dr
    # the car's displacement per frame along its heading: on the map (odometry + registration) vs odometry alone
    map_along = odo_along = 0.0
    for a, b in zip(fed, fed[1:]):
        if a.get("pose") is None or b.get("pose") is None:
            continue
        th = b["pose"][2]
        map_along += (b["pose"][0] - a["pose"][0]) * math.sin(th) + (b["pose"][1] - a["pose"][1]) * math.cos(th)
        tho = b["odo_pose"][2]
        odo_along += (b["odo_pose"][0] - a["odo_pose"][0]) * math.sin(tho) + \
            (b["odo_pose"][1] - a["odo_pose"][1]) * math.cos(tho)
    return {
        "map_along_m": round(map_along, 3), "odo_along_m": round(odo_along, 3),
        "map_over_odo": None if abs(odo_along) < 0.05 else round(map_along / odo_along, 2),
        "still_frames": n_still, "reg_shift_still_cm": round(still_cm, 1), "reg_rot_still_deg": round(rot_still, 1),
        "reg_shift_moving_cm": round(move_cm, 1), "reg_rot_moving_deg": round(rot_move, 1),
        "frames": len(rows), "fed": len(fed), "repeats": len(rows) - len(fed),
        "errors_n": len(rows) - len(ok),
        "tape_frames": len(tape), "none_frames": len(none),
        "tape_found_pct": _pct(sum(r["found"] for r in tape), len(tape)),
        "tape_seen_cm_median": _med([r["seen_cm"] for r in tape if r["found"]]),
        "tape_seen_cm_p10": None if not [r for r in tape if r["found"]] else
        round(float(np.percentile([r["seen_cm"] for r in tape if r["found"]], 10)), 1),
        "tape_conf_median": _med([r["conf"] for r in tape if r["found"]]),
        "tape_on_p_median": _med([r["on_p"] for r in tape if r.get("on_p") is not None]),
        "tape_in_view_pct": _pct(sum(1 for r in tape if r.get("in_view")), len(tape)),
        "across_abs_median": _med([abs(r["across"]) for r in tape if r.get("across") is not None]),
        "across_edge_pct": _pct(sum(1 for r in tape if r.get("across") is not None and abs(r["across"]) > 0.3),
                                sum(1 for r in tape if r.get("across") is not None)),
        "across_n": sum(1 for r in tape if r.get("across") is not None),
        "old_tape_found_pct": _pct(sum(r["old_found"] for r in old_tape), len(old_tape)),
        "none_found_pct": _pct(sum(r["found"] for r in none), len(none)),
        "none_memory": cls["memory"], "none_stale": cls["stale"], "none_new": cls["new"],
        "none_new_frames": new_frames[:40], "none_in_view": in_view_none,
        "none_memory_in_view": cls_view["memory"], "none_stale_in_view": cls_view["stale"],
        "none_new_in_view": cls_view["new"],
        "old_none_found_pct": _pct(sum(r["old_found"] for r in old_none), len(old_none)),
        "width_cm_final": last.get("width_cm"), "width_cm_median": _med(widths),
        "img_width_cm_median": _med([r.get("img_width_cm") for r in tape]),
        "img_width_n": sum(1 for r in tape if r.get("img_width_cm") is not None),
        "quality_low_pct": _pct(sum(1 for r in fed if r["quality"] < 0.5), len(fed)),
        "tape_frac_none_median": _med([r["tape_frac"] for r in none]),
        "tape_frac_tape_median": _med([r["tape_frac"] for r in tape]),
        "reg_n": last.get("reg_n"), "reg_applied": last.get("reg_applied"),
        "corr_final": last.get("corr"), "map_s": last.get("map_s"),
        "found_all_pct": _pct(sum(r["found"] for r in ok), len(ok)),
        "offset_jump_n": sum(1 for a, b in zip(fed, fed[1:]) if a["found"] and b["found"]
                             and abs(a["offset_cm"] - b["offset_cm"]) > 4.0),
        "engine_ms_median": _med([r.get("engine_ms") for r in fed]), "engine_ms_p95": _p95([r.get("engine_ms") for r in fed]),
        "proc_ms_median": _med([r.get("proc_ms") for r in fed]), "proc_ms_p95": _p95([r.get("proc_ms") for r in fed]),
        "stage_ms_median": {s: _med([r["ms"].get(s) for r in fed if r.get("ms")]) for s in ("vision", "map", "path", "head")},
    }


TOTAL_KEYS = ("frames", "fed", "repeats", "errors_n", "tape_frames", "none_frames", "none_memory", "none_stale",
              "none_new", "none_in_view", "none_memory_in_view", "none_stale_in_view", "none_new_in_view")


def totals(summaries, rows_all, args):
    t = {k: sum(s.get(k) or 0 for s in summaries) for k in TOTAL_KEYS}
    tape = [r for rows in rows_all for r in rows if r.get("label") == "tape" and "error" not in r]
    none = [r for rows in rows_all for r in rows if r.get("label") == "none" and "error" not in r]
    fed = [r for rows in rows_all for r in rows if "error" not in r and not r.get("repeat")]
    t.update(tape_found_pct=_pct(sum(r["found"] for r in tape), len(tape)),
             tape_seen_cm_median=_med([r["seen_cm"] for r in tape if r["found"]]),
             old_tape_found_pct=_pct(sum(bool(r.get("old_found")) for r in tape if r.get("old_found") is not None),
                                     sum(1 for r in tape if r.get("old_found") is not None)),
             none_found_pct=_pct(sum(r["found"] for r in none), len(none)),
             old_none_found_pct=_pct(sum(bool(r.get("old_found")) for r in none if r.get("old_found") is not None),
                                     sum(1 for r in none if r.get("old_found") is not None)),
             engine_ms_median=_med([r.get("engine_ms") for r in fed]), engine_ms_p95=_p95([r.get("engine_ms") for r in fed]),
             proc_ms_median=_med([r.get("proc_ms") for r in fed]), proc_ms_p95=_p95([r.get("proc_ms") for r in fed]),
             width_cm_final_median=_med([s.get("width_cm_final") for s in summaries]),
             across_abs_median=_med([abs(r["across"]) for r in tape if r.get("across") is not None]),
             across_edge_pct=_pct(sum(1 for r in tape if r.get("across") is not None and abs(r["across"]) > 0.3),
                                  sum(1 for r in tape if r.get("across") is not None)),
             tape_seen_cm_p10=None if not [r for r in tape if r["found"]] else
             round(float(np.percentile([r["seen_cm"] for r in tape if r["found"]], 10)), 1),
             img_width_cm_median=_med([r.get("img_width_cm") for r in tape]))
    return t


COLS = (("session", 28), ("tape_frames", 5), ("tape_found_pct", 6), ("old_tape_found_pct", 6),
        ("tape_seen_cm_median", 6), ("none_frames", 5), ("none_found_pct", 6), ("none_new", 4), ("old_none_found_pct", 6),
        ("width_cm_final", 6), ("img_width_cm_median", 6), ("across_abs_median", 6), ("engine_ms_median", 6))
HEAD = ("session", "tape", "found", "old", "seen", "none", "found", "new", "old", "w_map", "w_img", "across", "ms")


def table(summaries):
    lines = [" ".join(f"{h:>{w}}" for h, (_, w) in zip(HEAD, COLS))]
    for s in summaries:
        lines.append(" ".join(f"{str('-' if s.get(k) is None else s.get(k))[:w]:>{w}}" for k, w in COLS))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Open-loop replay of recorded sessions through ATLAS (car/atlas/).")
    ap.add_argument("sessions", nargs="+", help="session folders (raw.avi, meta.json, telemetry.jsonl)")
    ap.add_argument("--out", default="atlas_replay_out", help="output folder")
    ap.add_argument("--video", action="store_true", help="also write <session>/atlas.mp4 (overlay | floor map)")
    ap.add_argument("--every", type=int, default=5, help="contact sheet: one tile every N frames")
    ap.add_argument("--no-sheets", action="store_true", help="no contact sheets")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a setting (repeatable); KEY+=V / KEY-=V shift the session's value")
    ap.add_argument("--labels", default=LABELS, help="frame-range labels (tools/atlas_data/labels.json)")
    ap.add_argument("--vodo", action="store_true", help="feed the recorded visual-odometry speed to the odometry")
    ap.add_argument("--keep-settle", action="store_true",
                    help="keep ATLAS's head-settling penalty (its head commands are not executed in open loop)")
    ap.add_argument("--mem-s", type=float, default=2.0, help="none stretch: a path carried over counts as memory "
                                                             "for this long (s)")
    ap.add_argument("--mem-m", type=float, default=1.0, help="... and this far (m)")
    a = ap.parse_args(argv)
    a.every = max(1, a.every)
    os.makedirs(a.out, exist_ok=True)
    folders = []
    for s in a.sessions:
        for p in sorted(glob.glob(s)) or [s]:
            d = session_dir(p)
            if d is None:
                print(f"skipped {p}: no raw video")
            else:
                folders.append(d)
    t_start = time.time()
    summaries, rows_all = [], []
    for d in folders:
        t1 = time.time()
        s, rows = replay_session(d, a, a.out)
        summaries.append(s)
        rows_all.append(rows)
        print(f"{s['session']}: {s['fed']} frames fed, {s['errors_n']} errors ({time.time() - t1:.1f} s)", flush=True)
    tot = totals(summaries, rows_all, a) if summaries else {}
    tot["session"] = "ALL"
    print(table(summaries + ([tot] if len(summaries) > 1 else [])))
    if len(summaries) > 1:
        slim = [{k: v for k, v in s.items() if not k.endswith("_all")} for s in summaries]
        with open(os.path.join(a.out, "all_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"sessions": slim, "total": tot, "args": vars(a)}, f, indent=1)
    print(f"({time.time() - t_start:.1f} s)")
    return summaries, tot


if __name__ == "__main__":
    main()

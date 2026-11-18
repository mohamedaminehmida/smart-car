"""Build the hand labels of the real test data (pi/tests/data/real/labels.json) from label_source.py.

Why: replay.py and the regression test measure every detector against what a PERSON saw in the real videos, not
against another detector. The person's work is in `tests/data/real/label_source.py` (points clicked / read on
gridded frames, one entry per frame or "copy" of a still frame). This tool only:
  * refines each INNER hand point to the middle of the bright band across the tape (+-20 px at most, after closing
    the dark creases of the duct tape); the two ends of each polyline stay where the person put them. The width of
    the band there is stored too (`width_px`). A point is kept as it is when the band is not clear there.
  * expands "copy" entries (car standing still, duplicated video frames), re-refining the points on that frame;
  * converts the screenshot coordinates (read on the screenshot shown at 1439 px wide) to the crop of the picture;
  * draws verification sheets (--sheets DIR) so the person can check every label by eye.

    python tools/label_real.py --sheets /tmp/label_check       # rewrites tests/data/real/labels.json

The format of labels.json is described in tests/data/real/README.md.
"""
import argparse
import importlib.util
import json
import os

import cv2
import numpy as np

PI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(PI, "tests", "data", "real")
SEARCH, MAX_MOVE = 140, 20
SHOT_VIEW_W, SHOT_VIEW_H = 1439.0, 752.0     # the screenshots were read at this size


def read_video(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def _profile(gray, p, d, n):
    ts = np.arange(-n, n + 1)
    xs, ys = p[0] + ts * d[0], p[1] + ts * d[1]
    h, w = gray.shape
    ok = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
    vals = np.full(ts.shape, np.nan)
    if ok.any():
        vals[ok] = cv2.remap(gray, xs[ok].astype(np.float32).reshape(1, -1), ys[ok].astype(np.float32).reshape(1, -1),
                             cv2.INTER_LINEAR)[0]
    return ts, vals


def snap(img, pts, search=SEARCH, max_move=MAX_MOVE):
    """Hand points -> points in the middle of the bright band (inner points only) and the band width there."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))   # fill the dark creases
    gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    pts = [tuple(map(float, p)) for p in pts]
    out, widths = [], []
    for i, p in enumerate(pts):
        keep = (p, None)
        if i == 0 or i == len(pts) - 1:
            out.append(keep[0]), widths.append(None)
            continue
        t = np.array([pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]], float)
        if np.hypot(*t) < 1e-6:
            out.append(p), widths.append(None)
            continue
        t /= np.hypot(*t)
        d = np.array([-t[1], t[0]])
        ts, v = _profile(gray, p, d, search)
        good = ~np.isnan(v)
        near = good & (np.abs(ts) <= 15)
        if good.sum() < 10 or not near.any():
            out.append(p), widths.append(None)
            continue
        floor, top = np.nanpercentile(v, 20), np.nanpercentile(v[near], 50)
        if top - floor < 18:
            out.append(p), widths.append(None)
            continue
        on = np.where(good, v > floor + 0.5 * (top - floor), False)
        c = search
        if not on[c]:
            idx = np.nonzero(on)[0]
            if len(idx) == 0 or abs(idx[np.argmin(np.abs(idx - search))] - search) > max_move:
                out.append(p), widths.append(None)
                continue
            c = idx[np.argmin(np.abs(idx - search))]
        lo = hi = c
        while lo > 0 and on[lo - 1]:
            lo -= 1
        while hi < len(on) - 1 and on[hi + 1]:
            hi += 1
        cut = lo == 0 or not good[lo - 1] or hi == len(on) - 1 or not good[hi + 1]
        mid = (ts[lo] + ts[hi]) / 2.0
        if cut or abs(mid) > max_move:      # the band runs out of the picture / window: trust the person
            out.append(p), widths.append(None)
            continue
        out.append((p[0] + mid * d[0], p[1] + mid * d[1]))
        widths.append(float(ts[hi] - ts[lo] + 1))
    return out, widths


def _ipoly(p):
    return [[int(round(x)), int(round(y))] for x, y in p]


def make_label(img, e, source):
    c = list(e.get("c", []))
    widths = [None] * len(c)
    if len(c) >= 3:
        c, widths = snap(img, c)
    hint = e.get("w")          # the person's estimate of the band width where it cannot be measured (cut tape)
    if hint and len(hint) == len(c):
        widths = [h if w is None else w for w, h in zip(widths, hint)]
    lab = {"tape": e["t"], "center": [[round(x, 1), round(y, 1)] for x, y in c],
           "width_px": [None if w is None else round(w, 1) for w in widths],
           "blur": bool(e.get("b", False)), "view": e.get("v", "floor"),
           "floor_boundary": _ipoly(e["fb"]) if e.get("fb") else None, "floor_limit_v": None,
           "distractors": [{"kind": k, "poly": _ipoly(p), "note": n} for k, p, n in e.get("d", [])],
           "uncertain": bool(e.get("u", False)), "source": source, "notes": e.get("n", "")}
    if lab["floor_boundary"]:
        vs = [p[1] for p in lab["floor_boundary"]]
        lab["floor_limit_v"] = [min(vs), max(vs)]
    return lab


COLOURS = {"reflection": (255, 0, 255), "window": (255, 255, 0), "wall": (0, 140, 255), "object": (0, 0, 255)}


def draw_label(img, lab, title="", scale=1.0, thick=2):
    """Labels on a picture: tape centre (green = yes, yellow = partly), distractors, floor boundary (orange)."""
    out = img.copy()
    for d in lab.get("distractors", []):
        cv2.polylines(out, [np.int32(np.array(d["poly"], float) * scale)], True, COLOURS.get(d["kind"], (200,) * 3), thick)
    if lab.get("floor_boundary"):
        cv2.polylines(out, [np.int32(np.array(lab["floor_boundary"], float) * scale)], False, (0, 165, 255), thick)
    c = np.array(lab.get("center") or [], float)
    if len(c):
        col = (0, 255, 0) if lab["tape"] == "yes" else (0, 255, 255)
        cv2.polylines(out, [np.int32(c * scale)], False, col, thick, cv2.LINE_AA)
    if title:
        txt = f"{title} {lab['tape']}{' blur' if lab.get('blur') else ''}{' ?' if lab.get('uncertain') else ''}"
        cv2.putText(out, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def load_source(path):
    spec = importlib.util.spec_from_file_location("label_source", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(real=REAL, sheets=None):
    src = load_source(os.path.join(real, "label_source.py"))
    data = {"format": 1, "image_size": [640, 480], "sessions": {}, "screenshots": {}}
    for name, sp in src.SESSIONS.items():
        folder = os.path.join(real, "sessions", name)
        frames = read_video(os.path.join(folder, "raw.mp4"))
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        missing = sorted(set(range(len(frames))) - set(sp))
        if missing:
            raise SystemExit(f"{name}: no label for frames {missing}")
        labs = []
        for i, img in enumerate(frames):
            e = sp[i]
            if "copy" in e:
                base = dict(sp[e["copy"]])
                if e.get("n"):
                    base["n"] = "; ".join(x for x in (base.get("n"), e["n"]) if x)
                labs.append(make_label(img, base, f"copy:{e['copy']}"))
            else:
                labs.append(make_label(img, e, "hand"))
        data["sessions"][name] = {"n_frames": len(frames), "fps": meta.get("fps", 10),
                                  "video_t0_s": meta.get("video_t0_s"),
                                  "frames": {str(i): lab for i, lab in enumerate(labs)}}
        if sheets:
            os.makedirs(sheets, exist_ok=True)
            for s0 in range(0, len(frames), 12):
                tiles = [cv2.resize(draw_label(frames[i], labs[i], str(i)), (320, 240)) if i < len(frames)
                         else np.zeros((240, 320, 3), np.uint8) for i in range(s0, s0 + 12)]
                sheet = np.vstack([np.hstack(tiles[r * 4:r * 4 + 4]) for r in range(3)])
                cv2.imwrite(os.path.join(sheets, f"{name}_{s0:03d}.jpg"), sheet)
    for fn, e in src.SHOTS.items():
        img = cv2.imread(os.path.join(real, "screenshots", fn))
        H, W = img.shape[:2]
        sx, sy = W / SHOT_VIEW_W, H / SHOT_VIEW_H
        x0, y0, x1, y1 = e["crop"]

        def conv(p):
            return [(x * sx - x0, y * sy - y0) for x, y in p]

        e2 = dict(e, c=conv(e.get("c", [])), fb=conv(e["fb"]) if e.get("fb") else None,
                  d=[(k, conv(p), n) for k, p, n in e.get("d", [])])
        crop = img[y0:y1, x0:x1]
        lab = make_label(crop, e2, "hand")
        lab["crop"] = [x0, y0, x1, y1]
        data["screenshots"][fn] = lab
        if sheets:
            sc = 640.0 / max(crop.shape[:2])
            small = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)))
            cv2.imwrite(os.path.join(sheets, f"shot_{fn[:-4]}.jpg"), draw_label(small, lab, fn, sc))
    with open(os.path.join(real, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--real", default=REAL, help="folder with sessions/, screenshots/, label_source.py")
    ap.add_argument("--sheets", default=None, help="folder for verification contact sheets")
    a = ap.parse_args()
    data = build(a.real, a.sheets)
    n = sum(s["n_frames"] for s in data["sessions"].values())
    print(f"labels.json: {len(data['sessions'])} sessions, {n} frames, {len(data['screenshots'])} screenshots")


if __name__ == "__main__":
    main()

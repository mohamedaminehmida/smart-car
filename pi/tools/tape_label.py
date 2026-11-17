"""Label what the tape detector sees, to TRAIN it on your own floor (step 1 of 2; step 2 is tape_train.py).

The detector finds "candidates" (bright blobs on the floor) and describes each one with ~20 numbers (sharpness,
perspective, width in cm, colour against the floor, texture, ...). Here YOU say which candidate is the tape.
Each candidate becomes one row of a CSV file: its numbers + label 1 (tape) or 0 (not tape).

    # a video recorded by the car (Rec button in the console) or by a phone held at the car's camera height
    python tools/tape_label.py --source recordings/rec-20261120-101500.mp4 --out data/tape/run1.csv

    # a video of the floor WITHOUT our tape (reflections, shoes, other lines, stickers): every candidate is
    # "not tape", no clicking needed. These hard negatives are the most useful data.
    python tools/tape_label.py --source no_tape.mp4 --out data/tape/negatives1.csv --all-negative

Window keys (one frame every --every frames is shown, candidates numbered by score, the detector's choice in
green):
    Enter / Space   the detector is right (its green choice is the tape, or "no tape" if it found none)
    1 .. 9          candidate N is the tape
    0 or n          none of them is the tape
    s               skip this frame (unsure)          u   undo the last labelled frame
    q / Esc         save and quit

Run it on a PC (needs a screen). The camera geometry and detector settings are read from the car's settings file
(--config, default pi/car_config.json) so the numbers are the same as on the car: copy that file from the Pi.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from car.config import Config  # noqa: E402
from car.perception import Perception  # noqa: E402
from car.tape_model import MODEL_FEATURES  # noqa: E402

COLUMNS = ["source", "frame", "rank", "label", "score"] + list(MODEL_FEATURES)
WIDTH = 640


# ---- frames ---------------------------------------------------------------------------------------
def open_frames(source, width=WIDTH):
    """(index, BGR frame) from a video file, a folder of images, or a camera number."""
    if os.path.isdir(source):
        names = sorted(f for f in os.listdir(source) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        for i, name in enumerate(names):
            img = cv2.imread(os.path.join(source, name))
            if img is not None:
                yield i, _resize(img, width)
        return
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {source}")
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, _resize(img, width)
        i += 1
    cap.release()


def _resize(img, width):
    if img.shape[1] == width:
        return img
    return cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)


def make_perception(config_path):
    """The car's own perception, with the car's settings, the trained model OFF (we label the raw candidates)."""
    cfg = Config(config_path)          # missing file = defaults; this script never saves it
    cfg.set("vision_mode", "tape")
    cfg.set("tape_learned", False)
    return cfg, Perception(cfg)


# ---- candidates -> rows ------------------------------------------------------------------------------
def candidate_groups(cands, shape):
    """Candidates that are (nearly) the same pixels are one choice for the user (the detector sometimes keeps a
    blob and a trimmed copy of it). Returns [[indices], ...] ordered by best score."""
    masks = []
    for k in cands:
        m = np.zeros(shape, bool)
        if k.pix is not None:
            m[k.pix] = True
        masks.append(m)
    groups = []
    for i, m in enumerate(masks):
        for g in groups:
            j = g[0]
            inter = np.count_nonzero(m & masks[j])
            union = np.count_nonzero(m | masks[j])
            if union and inter / union > 0.6:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups, masks


def rows_for(source, frame_idx, cands, groups, masks, tape_group):
    """One row per candidate. tape_group = index in groups, or None (no tape). Candidates that partly overlap the
    tape (a piece of it, or tape + glare merged) are left out: they are neither clearly tape nor clearly not."""
    tape = None
    if tape_group is not None:
        tape = np.zeros_like(masks[0])
        for i in groups[tape_group]:
            tape |= masks[i]
    out = []
    for rank, g in enumerate(groups):
        for i in g:
            k = cands[i]
            if tape is None:
                label = 0
            elif rank == tape_group:
                label = 1
            else:
                n = max(np.count_nonzero(masks[i]), 1)
                if np.count_nonzero(masks[i] & tape) / n > 0.2:
                    continue                    # ambiguous: skip
                label = 0
            row = {"source": source, "frame": frame_idx, "rank": rank + 1, "label": label,
                   "score": round(float(k.score), 3)}
            row.update({f: float(k.feats.get(f, 0.0)) for f in MODEL_FEATURES})
            out.append(row)
    return out


def detector_choice(res, groups, cands, min_score):
    if not cands or cands[0].score < min_score:
        return None
    return next(r for r, g in enumerate(groups) if 0 in g)


# ---- drawing -------------------------------------------------------------------------------------------
def draw(frame, res, groups, cands, choice, frame_idx, n_rows):
    m = res.debug.get("m")
    vis = frame.copy()
    scale = getattr(m, "scale", 1.0)
    for rank, g in enumerate(groups[:9]):
        k = cands[g[0]]
        if k.contour is None:
            continue
        cc = (k.contour * scale).astype(np.int32)
        col = (60, 230, 90) if rank == choice else (60, 160, 255)
        cv2.drawContours(vis, [cc], -1, col, 2)
        x, y = int(cc[:, 0, 0].mean()), int(cc[:, 0, 1].mean())
        cv2.putText(vis, str(rank + 1), (x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, str(rank + 1), (x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    text = (f"frame {frame_idx}   detector: {'no tape' if choice is None else f'#{choice + 1}'}   rows {n_rows}   "
            f"[Enter] ok  [1-9] tape  [0] none  [s] skip  [u] undo  [q] quit")
    cv2.rectangle(vis, (0, vis.shape[0] - 26), (vis.shape[1], vis.shape[0]), (0, 0, 0), -1)
    cv2.putText(vis, text, (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def ask_user(vis, n_groups, choice):
    """-> ("tape", group) | ("none",) | ("skip",) | ("undo",) | ("quit",)"""
    cv2.imshow("tape_label", vis)
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k in (13, 10, 32):
            return ("none",) if choice is None else ("tape", choice)
        if ord("1") <= k <= ord("9") and k - ord("1") < n_groups:
            return ("tape", k - ord("1"))
        if k in (ord("0"), ord("n")):
            return ("none",)
        if k == ord("s"):
            return ("skip",)
        if k == ord("u"):
            return ("undo",)
        if k in (ord("q"), 27):
            return ("quit",)


# ---- main loop ------------------------------------------------------------------------------------------
def collect(frames, perception, decide, every=5, source="video", fps=10.0):
    """Run the detector on every frame (its tracking and colour memory need the whole sequence) and ask
    `decide(frame, res, groups, cands, choice)` about one frame every `every`. Returns the list of rows."""
    rows, per_frame = [], []
    min_score = float(perception.cfg["tape_min_score"])
    for idx, frame in frames:
        res = perception.process(frame, idx / fps, idx)
        if idx % every:
            continue
        m = res.debug.get("m")
        cands = list(getattr(m, "candidates", []) or [])
        if not cands:
            continue
        groups, masks = candidate_groups(cands, m.mask.shape)     # (processing resolution)
        choice = detector_choice(res, groups, cands, min_score)
        answer = decide(frame, res, groups, cands, choice, idx, len(rows))
        if answer[0] == "quit":
            break
        if answer[0] == "undo":
            if per_frame:
                del rows[len(rows) - per_frame.pop():]
            continue
        if answer[0] == "skip":
            continue
        new = rows_for(source, idx, cands, groups, masks, answer[1] if answer[0] == "tape" else None)
        rows.extend(new)
        per_frame.append(len(new))
    return rows


def save_rows(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, folder of images, or camera number")
    ap.add_argument("--out", required=True, help="CSV file (rows are appended)")
    ap.add_argument("--every", type=int, default=5, help="label one frame out of N (default 5)")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(HERE), "car_config.json"),
                    help="the car's settings file (camera geometry, tape width, detector settings)")
    ap.add_argument("--all-negative", action="store_true",
                    help="the video has none of our tape: every candidate is 'not tape' (no window)")
    a = ap.parse_args()

    cfg, perception = make_perception(a.config)
    source = os.path.basename(a.source)
    if a.all_negative:
        def decide(*_):
            return ("none",)
    else:
        def decide(frame, res, groups, cands, choice, idx, n_rows):
            return ask_user(draw(frame, res, groups, cands, choice, idx, n_rows), len(groups), choice)
    rows = collect(open_frames(a.source), perception, decide, every=max(1, a.every), source=source)
    if not a.all_negative:
        cv2.destroyAllWindows()
    save_rows(rows, a.out)
    pos = sum(r["label"] for r in rows)
    print(f"{len(rows)} rows ({pos} tape, {len(rows) - pos} not tape) appended to {a.out}")


if __name__ == "__main__":
    main()

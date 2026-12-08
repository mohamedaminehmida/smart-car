"""Train the ATLAS tape network (car/atlas/vision.py, TapeNet) from real recordings, and check it honestly.

    python tools/atlas_train.py --sessions <folder> [<folder> ...] --labels tools/atlas_data/labels.json \
                                --out models/atlas_tape.json [--val <session> ...] [--report report.md]

<folder>: any folder containing recorded sessions (searched recursively for raw.avi / raw.mp4; the session name is
the name of the folder holding the video). Only sessions named in the labels file are used.

Labels file (made by looking at contact sheets of every frame):
    {"<session name>": {"tape": [[first, last], ...], "none": [[first, last], ...]}, ...}     (inclusive ranges)
  tape - real tape clearly visible AND the hand-made prior's mask (prior > 0.6) essentially right;
  none - NO tape anywhere in the picture (bare floor, reflections, cones, walls, table...);
  frames in neither list are not used.

How the pixel labels are made (the hand-made prior of vision.py is the "teacher"):
  * 'tape' frames: teacher mask T = prior > 0.6, cleaned (connected components of area >= 120 px with a mean prior
    > 0.7, holes inside them filled). Positives = T eroded by 2 px. Negatives = pixels with prior < 0.15 outside
    (convex hull of each kept component, dilated by 4 px). Everything else is ignored (blurry tape edges...).
  * 'none' frames: every pixel is a negative; the pixels where the prior says > 0.3 (its false alarms: reflections,
    walls...) are sampled 3 times more often, because they are what the network must learn to reject.
  Each frame is also used a few times with random photometric changes BEFORE the features are computed (gain with
  clipping, gamma, colour cast, Gaussian or motion blur, sensor noise), so the network does not depend on the
  camera's auto-exposure. Pixels are subsampled per frame version (--k-pos tape pixels and --k-tneg floor pixels
  per 'tape' frame, --k-nneg pixels per 'none' frame; --k-nneg 0 balances positives and negatives exactly).
  Hard-negative mining (--mine rounds): after a first training, more 'none' pixels are drawn, 5 times more often
  where the network still says "tape", and the network is retrained. The defaults (about 1 tape pixel for 2.5 non-
  tape pixels, tape loss weight 0.7, 2 mining rounds) were chosen on held-out sessions: with exactly balanced classes
  the network fired on reflections more often than the prior.

Training: the 10 -> 16 -> 8 -> 1 perceptron of vision.py, plain numpy, Adam, binary cross-entropy, weight decay,
early stopping on the loss of the VALIDATION sessions (whole sessions are held out: frames of one session look
alike, testing on frames of a training session would lie). Fixed random seed: the same data gives the same model.

Evaluation (printed, and written to --report): on the validation sessions, for the prior AND the network, pixel
precision / recall / IoU (threshold 0.5) on the labelled pixels of 'tape' frames; on 'none' frames the mean share of
pixels above 0.5 and the share of frames with more than 1 % such pixels; the same after darkening (gain 0.6) and
brightening (gain 1.5) the frames; and the time of TapeVision.process with and without the model file.
--review-dir writes contact sheets [frame | teacher label | prior | net] for a human check.
"""
import argparse
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from car.atlas.vision import FEATURES, MODEL_FILE, PH, PW, TapeNet, TapeVision, features, prior, shrink  # noqa: E402

VIDEO_NAMES = ("raw.avi", "raw.mp4")
HIDDEN = (16, 8)


# ----------------------------------------------------------------------------------------------------------- data
def find_sessions(folders):
    """{session name: video path} for every raw video found under the folders."""
    out = {}
    for root in folders:
        for d, _, files in os.walk(root):
            for v in VIDEO_NAMES:
                if v in files:
                    out.setdefault(os.path.basename(d), os.path.join(d, v))
                    break
    return out


def load_labels(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {k: v for k, v in d.items() if not k.startswith("_")}


def frame_kind(lab, i):
    for kind in ("tape", "none"):
        if any(a <= i <= b for a, b in lab.get(kind, [])):
            return kind
    return None


def read_small(path):
    """All frames of a video, shrunk to PW x PH (as vision.py does)."""
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(shrink(f))
    cap.release()
    return out


def fill_holes(m):
    """Fill the holes of a 0/1 mask (background regions not connected to the image border)."""
    pad = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    flood = pad.copy()
    cv2.floodFill(flood, np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8), (0, 0), 1)
    return (m | (1 - flood[1:-1, 1:-1])).astype(np.uint8)


def teacher(p):
    """Pixel labels of a 'tape' frame from the prior p: int8 (PH, PW), 1 = tape, 0 = not tape, -1 = ignored."""
    T = (p > 0.6).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(T, connectivity=8)
    keep = np.zeros_like(T)
    hull = np.zeros_like(T)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 120:
            continue
        m = lab == i
        if float(p[m].mean()) <= 0.7:
            continue
        keep[m] = 1
        pts = cv2.findNonZero(m.astype(np.uint8))
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    filled = fill_holes(keep)
    pos = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    near = cv2.dilate(filled | hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    y = np.full(p.shape, -1, np.int8)
    y[(p < 0.15) & (near == 0)] = 0
    y[pos > 0] = 1
    return y


def motion_kernel(rng):
    k = int(rng.integers(3, 10))
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((k - 1) / 2.0, (k - 1) / 2.0), float(rng.uniform(0, 180)), 1.0)
    ker = cv2.warpAffine(ker, rot, (k, k))
    return ker / max(float(ker.sum()), 1e-6)


def augment(img, rng):
    """Random photometric change of a small BGR uint8 frame: blur (optics / motion), exposure gain with clipping,
    gamma, colour cast, sensor noise."""
    x = img.astype(np.float32) * (1.0 / 255.0)
    r = rng.random()
    if r < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.5, 1.5)))
    elif r < 0.6:
        x = cv2.filter2D(x, -1, motion_kernel(rng), borderType=cv2.BORDER_REFLECT)
    gain = float(np.exp(rng.uniform(np.log(0.55), np.log(1.6))))
    cast = np.clip(1.0 + rng.normal(0.0, 0.05, 3), 0.88, 1.12).astype(np.float32)
    x = np.clip(x * gain * cast, 0.0, 1.0)
    x = x ** float(rng.uniform(0.7, 1.4))
    x = x + rng.normal(0.0, rng.uniform(0.0, 0.025), x.shape).astype(np.float32)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def with_gain(img, g):
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def sample(rng, idx, w, k):
    """k indices out of idx (without replacement if possible), with optional weights w."""
    if len(idx) == 0 or k <= 0:
        return idx[:0]
    if w is not None:
        w = w / w.sum()
    return rng.choice(idx, size=min(k, len(idx)), replace=False, p=w)


def build(sessions, labels, names, n_aug, k_pos, k_tneg, k_nneg, rng, keep_frames=False, miner=None):
    """Feature samples of the given sessions. Returns X (N, 10), y (N,), counts dict, kept frames (for evaluation:
    list of (session, index, kind, small frame, teacher labels)).
    miner: optional network; when given, ONLY 'none' frames are sampled and the pixels this network wrongly calls
    tape (p > 0.5) are drawn 5 times more often (hard-negative mining)."""
    Xs, ys = [], []
    cnt = {"tape_frames": 0, "none_frames": 0, "pos": 0, "neg_tape": 0, "neg_none": 0}
    kept = []
    for name in names:
        lab = labels[name]
        frames = read_small(sessions[name])
        for i, small in enumerate(frames):
            kind = frame_kind(lab, i)
            if kind is None or (miner is not None and kind != "none"):
                continue
            F0, _ = features(small)
            p0 = prior(F0)
            y0 = teacher(p0) if kind == "tape" else np.zeros((PH, PW), np.int8)
            cnt[kind + "_frames"] += 1
            if keep_frames:
                kept.append((name, i, kind, small, y0))
            flat_y = y0.reshape(-1)
            for v in range(n_aug + 1):
                img = small if v == 0 else augment(small, rng)
                F = F0 if v == 0 else features(img)[0]
                Ff = F.reshape(-1, F.shape[-1])
                if kind == "tape":
                    ip = sample(rng, np.flatnonzero(flat_y == 1), None, k_pos)
                    ineg = sample(rng, np.flatnonzero(flat_y == 0), None, k_tneg)
                    cnt["pos"] += len(ip)
                    cnt["neg_tape"] += len(ineg)
                    Xs += [Ff[ip], Ff[ineg]]
                    ys += [np.ones(len(ip), np.float32), np.zeros(len(ineg), np.float32)]
                else:
                    pv = (p0 if v == 0 else prior(F)).reshape(-1)
                    w = np.where(pv > 0.3, 3.0, 1.0)
                    if miner is not None:
                        w = w + 4.0 * (miner.forward(Ff) > 0.5)
                    ineg = sample(rng, np.arange(len(pv)), w, k_nneg)
                    cnt["neg_none"] += len(ineg)
                    Xs.append(Ff[ineg])
                    ys.append(np.zeros(len(ineg), np.float32))
    X = np.concatenate(Xs).astype(np.float32) if Xs else np.zeros((0, len(FEATURES)), np.float32)
    y = np.concatenate(ys) if ys else np.zeros(0, np.float32)
    return X, y, cnt, kept


# ------------------------------------------------------------------------------------------------------- network
def init_params(rng, n_in):
    sizes = (n_in,) + HIDDEN + (1,)
    Ws = [(rng.normal(0, np.sqrt(2.0 / a), (a, b))).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
    bs = [np.zeros(b, np.float32) for b in sizes[1:]]
    return Ws, bs


def forward(Ws, bs, h):
    acts = [h]
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if i < len(Ws) - 1:
            h = np.maximum(h, 0.0)
        acts.append(h)
    return acts                                              # acts[-1] = logits (N, 1)


def bce(z, y, pos_w=1.0):
    """Mean binary cross-entropy on logits z (N,), stable; positives weighted by pos_w."""
    w = np.where(y > 0.5, pos_w, 1.0)
    loss = np.logaddexp(0.0, z) - y * z
    return float(np.sum(w * loss) / np.sum(w))


def backward(Ws, acts, y, pos_w):
    z = acts[-1][:, 0]
    w = np.where(y > 0.5, pos_w, 1.0).astype(np.float32)
    g = ((1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))) - y) * w / w.sum())[:, None].astype(np.float32)
    gW, gb = [None] * len(Ws), [None] * len(Ws)
    for i in range(len(Ws) - 1, -1, -1):
        gW[i] = acts[i].T @ g
        gb[i] = g.sum(0)
        if i > 0:
            g = (g @ Ws[i].T) * (acts[i] > 0)
    return gW, gb


def train(Xtr, ytr, Xva, yva, rng, epochs=80, batch=2048, lr=3e-3, wd=1e-4, patience=8, pos_w=1.0, log=print):
    mean = Xtr.mean(0)
    std = Xtr.std(0) + 1e-6
    A = (Xtr - mean) / std
    B = (Xva - mean) / std
    Ws, bs = init_params(rng, A.shape[1])
    params = Ws + bs
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    best = (np.inf, None, 0)
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(A))
        step_lr = lr * (0.5 if ep > 0.6 * epochs else 1.0)
        for s in range(0, len(order), batch):
            j = order[s:s + batch]
            acts = forward(Ws, bs, A[j])
            gW, gb = backward(Ws, acts, ytr[j], pos_w)
            grads = gW + gb
            t += 1
            for k, (p, g) in enumerate(zip(params, grads)):
                m[k] = b1 * m[k] + (1 - b1) * g
                v[k] = b2 * v[k] + (1 - b2) * g * g
                mh = m[k] / (1 - b1 ** t)
                vh = v[k] / (1 - b2 ** t)
                p -= step_lr * mh / (np.sqrt(vh) + eps)
                if k < len(Ws):                              # decoupled weight decay on the weights only
                    p -= step_lr * wd * p
        tr_loss = bce(forward(Ws, bs, A[:200000])[-1][:, 0], ytr[:200000], pos_w)
        va_loss = bce(forward(Ws, bs, B)[-1][:, 0], yva, pos_w)
        log("  epoch %2d  train loss %.4f  val loss %.4f" % (ep, tr_loss, va_loss))
        if va_loss < best[0] - 1e-4:
            best = (va_loss, ([W.copy() for W in Ws], [b.copy() for b in bs]), ep)
        elif ep - best[2] >= patience:
            log("  early stop (best epoch %d)" % best[2])
            break
    Ws, bs = best[1]
    return {"mean": mean, "std": std, "W": Ws, "b": bs, "best_epoch": best[2], "val_loss": best[0]}


def as_tapenet(model):
    net = TapeNet(path=os.devnull)                           # empty, then filled in memory
    net.mean = model["mean"].astype(np.float32)
    net.std = model["std"].astype(np.float32)
    net.layers = [(W.astype(np.float32), b.astype(np.float32)) for W, b in zip(model["W"], model["b"])]
    return net


def save(model, path, info):
    d = {"mean": [round(float(x), 6) for x in model["mean"]],
         "std": [round(float(x), 6) for x in model["std"]],
         "W": [[[round(float(x), 6) for x in row] for row in W] for W in model["W"]],
         "b": [[round(float(x), 6) for x in b] for b in model["b"]],
         "info": info}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


# ---------------------------------------------------------------------------------------------------- evaluation
def evaluate(frames, prob, gain=1.0):
    """frames: kept (session, i, kind, small, labels). prob: F -> p. Pixel metrics on 'tape' frames (labelled
    pixels), false-alarm metrics on 'none' frames."""
    tp = fp = fn = 0
    fa = []
    for _, _, kind, small, y in frames:
        img = small if gain == 1.0 else with_gain(small, gain)
        F, _ = features(img)
        hit = prob(F) > 0.5
        if kind == "tape":
            lab = y >= 0
            tp += int(np.sum(hit & (y == 1)))
            fp += int(np.sum(hit & (y == 0)))
            fn += int(np.sum(~hit & (y == 1) & lab))
        else:
            fa.append(float(hit.mean()))
    fa = np.asarray(fa) if fa else np.zeros(1)
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "none_frac": float(fa.mean()), "none_frames_over_1pct": float(np.mean(fa > 0.01))}


def timing(video, model_path, n=200):
    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            if not frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frames.append(f)
    cap.release()
    tv = TapeVision(model_path)
    for f in frames[:10]:
        tv.process(f)
    ts = []
    for f in frames:
        t0 = time.perf_counter()
        tv.process(f)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), tv.net.trained


# -------------------------------------------------------------------------------------------------- review sheets
def label_image(y):
    out = np.full((PH, PW, 3), 110, np.uint8)
    out[y == 1] = (0, 200, 0)
    out[y == 0] = (0, 0, 190)
    return out


def prob_image(p):
    return cv2.applyColorMap((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def review_sheet(rows, net, path, title):
    """rows: list of (caption, small, labels or None). One row = [frame | teacher label | prior | net], 2x size."""
    tiles = []
    for cap, small, y in rows:
        F, _ = features(small)
        lab = label_image(y) if y is not None else np.full((PH, PW, 3), 110, np.uint8)
        row = np.hstack([small, lab, prob_image(prior(F)), prob_image(net(F))])
        row = cv2.resize(row, (row.shape[1] * 2, row.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        cv2.putText(row, cap, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(row)
    head = np.zeros((26, tiles[0].shape[1], 3), np.uint8)
    cv2.putText(head, title + "   [frame | teacher: green tape, red not, grey ignored | prior | net]", (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([head] + tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def make_reviews(out_dir, net, val_frames, sessions, labels, train_names, rng):
    os.makedirs(out_dir, exist_ok=True)
    short = lambda s: s.split("-")[-1].split("_")[0] if "-" in s else s
    tape = [f for f in val_frames if f[2] == "tape"]
    sel = [tape[k] for k in rng.choice(len(tape), size=min(12, len(tape)), replace=False)] if tape else []
    for s in range(2):
        rows = [("%s #%d tape" % (short(a), i), sm, y) for a, i, _, sm, y in sel[s * 6:(s + 1) * 6]]
        if rows:
            review_sheet(rows, net, os.path.join(out_dir, "review_%d_val_tape.jpg" % (s + 1)), "validation tape")
    none = [f for f in val_frames if f[2] == "none"]
    none.sort(key=lambda f: -float(np.mean(prior(features(f[3])[0]) > 0.5)))
    for s in range(2):
        rows = [("%s #%d none" % (short(a), i), sm, y) for a, i, _, sm, y in none[s * 6:(s + 1) * 6]]
        if rows:
            review_sheet(rows, net, os.path.join(out_dir, "review_%d_val_none_worst_prior.jpg" % (s + 3)),
                         "validation none, worst prior false alarms")
    # unlabelled (ambiguous) frames of the new sessions
    amb = []
    for name in sorted(labels):
        if name not in sessions or not os.path.basename(sessions[name]).endswith(".avi"):
            continue
        frames = read_small(sessions[name])
        idx = [i for i in range(len(frames)) if frame_kind(labels[name], i) is None]
        for i in rng.choice(idx, size=min(2, len(idx)), replace=False) if idx else []:
            amb.append(("%s #%d unlabelled" % (short(name), i), frames[i], None))
    if amb:
        pick = [amb[k] for k in sorted(rng.choice(len(amb), size=min(6, len(amb)), replace=False))]
        review_sheet(pick, net, os.path.join(out_dir, "review_5_unlabelled.jpg"), "unlabelled (ambiguous) frames")
    # older camera (data B)
    old = [n for n in sorted(labels) if n in sessions and sessions[n].endswith(".mp4")]
    rows = []
    for name in old:
        frames = read_small(sessions[name])
        for kind in ("tape", "none"):
            idx = [i for i in range(len(frames)) if frame_kind(labels[name], i) == kind]
            if idx and len(rows) < 6:
                i = int(rng.choice(idx))
                y = teacher(prior(features(frames[i])[0])) if kind == "tape" else np.zeros((PH, PW), np.int8)
                tag = "train" if name in train_names else "val"
                rows.append(("%s #%d %s (%s)" % (short(name), i, kind, tag), frames[i], y))
    if rows:
        review_sheet(rows, net, os.path.join(out_dir, "review_6_older_camera.jpg"), "older camera (data B)")


# ------------------------------------------------------------------------------------------------------------ main
def fmt_table(rows):
    head = "| data | model | precision | recall | IoU | none: mean px > 0.5 | none: frames > 1 % |"
    lines = [head, "|" + "---|" * 7]
    for data, mdl, m in rows:
        lines.append("| %s | %s | %.3f | %.3f | %.3f | %.4f | %.3f |" % (
            data, mdl, m["precision"], m["recall"], m["iou"], m["none_frac"], m["none_frames_over_1pct"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sessions", nargs="+", required=True, help="folder(s) holding recorded sessions")
    ap.add_argument("--labels", required=True, help="frame-range labels (JSON)")
    ap.add_argument("--out", default=MODEL_FILE, help="model file to write (default: models/atlas_tape.json)")
    ap.add_argument("--val", nargs="*", default=None,
                    help="sessions held out for validation (default: every 5th labelled session)")
    ap.add_argument("--aug", type=int, default=3, help="augmented copies of each frame (plus the original)")
    ap.add_argument("--k-pos", type=int, default=40, help="tape pixels sampled per tape frame version")
    ap.add_argument("--k-tneg", type=int, default=20, help="floor pixels sampled per tape frame version")
    ap.add_argument("--k-nneg", type=int, default=80,
                    help="pixels sampled per 'none' frame version (0 = as many negatives as positives in total)")
    ap.add_argument("--pos-weight", type=float, default=0.7, help="loss weight of tape pixels")
    ap.add_argument("--mine", type=int, default=2,
                    help="rounds of hard-negative mining: add 'none' pixels the network still calls tape, retrain")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--report", default=None, help="write the evaluation as markdown here")
    ap.add_argument("--review-dir", default=None, help="write review contact sheets here")
    ap.add_argument("--no-save", action="store_true", help="evaluate only, do not write the model")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    labels = load_labels(a.labels)
    sessions = find_sessions(a.sessions)
    names = sorted(n for n in labels if n in sessions)
    missing = sorted(set(labels) - set(sessions))
    if missing:
        print("labelled but not found (skipped):", ", ".join(missing))
    val = sorted(a.val) if a.val is not None else names[2::5]
    train_names = [n for n in names if n not in val]
    print("train sessions: %d   validation sessions: %s" % (len(train_names), ", ".join(val)))

    # 'none' sampling so that negatives == positives in total (tape frames give k_pos positives, k_tneg negatives)
    k_nneg = a.k_nneg
    if k_nneg <= 0:
        n_tape = sum(b - a_ + 1 for n in train_names for a_, b in labels[n].get("tape", []))
        n_none = sum(b - a_ + 1 for n in train_names for a_, b in labels[n].get("none", []))
        k_nneg = int(round(max(a.k_pos - a.k_tneg, 10) * n_tape / max(n_none, 1)))
    t0 = time.time()
    Xtr, ytr, ctr, _ = build(sessions, labels, train_names, a.aug, a.k_pos, a.k_tneg, k_nneg, rng)
    Xva, yva, cva, val_frames = build(sessions, labels, val, a.aug, a.k_pos, a.k_tneg, k_nneg, rng, keep_frames=True)
    print("samples built in %.0f s (none-frame pixels per version: %d)" % (time.time() - t0, k_nneg))
    print("train: %s -> %d samples (%.0f %% tape)" % (ctr, len(ytr), 100 * ytr.mean()))
    print("val:   %s -> %d samples (%.0f %% tape)" % (cva, len(yva), 100 * yva.mean()))

    model = train(Xtr, ytr, Xva, yva, rng, epochs=a.epochs, wd=a.wd, pos_w=a.pos_weight)
    net = as_tapenet(model)
    for r in range(a.mine):
        Xm, ym, cm, _ = build(sessions, labels, train_names, a.aug, a.k_pos, a.k_tneg, k_nneg // 2, rng, miner=net)
        Xtr, ytr = np.concatenate([Xtr, Xm]), np.concatenate([ytr, ym])
        ctr["neg_none"] += cm["neg_none"]
        print("hard-negative mining round %d: +%d 'none' pixels, retraining" % (r + 1, len(ym)))
        model = train(Xtr, ytr, Xva, yva, rng, epochs=a.epochs, wd=a.wd, pos_w=a.pos_weight)
        net = as_tapenet(model)

    rows = []
    for gname, g in (("validation", 1.0), ("darkened x0.6", 0.6), ("brightened x1.5", 1.5)):
        rows.append((gname, "prior", evaluate(val_frames, prior, g)))
        rows.append((gname, "net", evaluate(val_frames, net, g)))
    table = fmt_table(rows)
    print(table)

    info = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "n_train": int(len(ytr)),
            "n_val": int(len(yva)), "train_sessions": train_names, "val_sessions": val,
            "best_epoch": int(model["best_epoch"]), "val_loss": round(float(model["val_loss"]), 5),
            "val_metrics": {"%s/%s" % (d, m): {k: round(v, 4) for k, v in r.items()} for d, m, r in rows},
            "features": list(FEATURES), "hidden": list(HIDDEN), "seed": a.seed}
    if not a.no_save:
        save(model, a.out, info)
        print("model written:", a.out)

    vid = sessions[val[0]] if val else sessions[names[0]]
    ms_net, ok = timing(vid, a.out) if not a.no_save else (float("nan"), False)
    ms_prior, _ = timing(vid, os.path.join(os.path.dirname(os.path.abspath(a.out)), "_no_model_.json"))
    print("TapeVision.process median: %.2f ms with the model (loaded: %s), %.2f ms without (prior)"
          % (ms_net, ok, ms_prior))

    if a.review_dir:
        make_reviews(a.review_dir, net, val_frames, sessions, labels, train_names, rng)
        print("review sheets written in", a.review_dir)

    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write("# ATLAS TapeNet training report (%s)\n\n" % info["date"])
            f.write("Validation sessions (held out): %s\n\n" % ", ".join(val))
            f.write("Training sessions: %s\n\n" % ", ".join(train_names))
            f.write("Frames / samples: train %s -> %d samples; validation %s -> %d samples\n\n"
                    % (ctr, len(ytr), cva, len(yva)))
            f.write("Best epoch %d, validation loss %.4f\n\n" % (model["best_epoch"], model["val_loss"]))
            f.write(table + "\n\n")
            f.write("TapeVision.process (640x480 input) median over 200 frames: %.2f ms with the model, %.2f ms "
                    "without (prior)\n" % (ms_net, ms_prior))
        print("report written:", a.report)


if __name__ == "__main__":
    main()

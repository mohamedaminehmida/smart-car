"""Train the tape classifier from labelled candidates (step 2 of 2; step 1 is tape_label.py).

    python tools/tape_train.py data/tape/*.csv                    # -> pi/models/tape_model.json
    python tools/tape_train.py data/tape/*.csv --eval-only        # only measure, keep the current model

What it does:
  1. Cross-validation: it trains on all videos but one and tests on the one left out, for each video in turn
     (frames of the same video look alike, so testing on frames of a video used for training would lie).
     With a single video, it cuts it in blocks of consecutive frames instead.
  2. It prints, on the left-out data, how often the hand-made score and the trained model pick THE tape in a
     frame (or correctly say "no tape"), plus precision / recall per candidate.
  3. It trains the final model on everything and saves it (a few hundred bytes of JSON). Copy it to the Pi in
     pi/models/; the console uses it when "Tape detector: use the trained model" is ticked (Tuning, Vision).

The model is a logistic regression (numpy only): with a few hundred labelled frames it generalises better than a
bigger model, it is instant on the Pi, and its weights can be read (printed at the end: which cue matters).
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

from car.tape_model import DEFAULT_MODEL_PATH, MODEL_FEATURES, TapeClassifier, train_logistic  # noqa: E402

MIN_POS, MIN_NEG = 50, 100


def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["_file"] = os.path.basename(p)
                rows.append(r)
    if not rows:
        raise SystemExit("no rows: label some videos first (tools/tape_label.py)")
    X = np.array([[float(r.get(k) or 0.0) for k in MODEL_FEATURES] for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    score = np.array([float(r["score"]) for r in rows])
    video = np.array([f'{r["_file"]}:{r["source"]}' for r in rows])
    frame = np.array([f'{v}:{r["frame"]}' for v, r in zip(video, rows)])
    fidx = np.array([int(r["frame"]) for r in rows])
    return X, y, score, video, frame, fidx


def folds(video, fidx, k=5):
    """Leave-one-video-out when there are 2..12 videos, else blocks of consecutive frames."""
    vids = list(dict.fromkeys(video))
    if 2 <= len(vids) <= 12:
        return [video == v for v in vids]
    order = np.argsort(fidx, kind="stable")
    test = np.zeros(len(video), int)
    test[order] = np.arange(len(video)) * k // len(video)
    return [test == i for i in range(k)]


def frame_accuracy(frame, y, s, thr):
    """Fraction of frames where the best-scored candidate is the tape (and above thr), or, in frames without
    tape, where nothing reaches thr."""
    ok = n = 0
    for f in np.unique(frame):
        m = frame == f
        ys, ss = y[m], s[m]
        best = int(np.argmax(ss))
        if ys.any():
            ok += int(ys[best] == 1 and ss[best] >= thr)
        else:
            ok += int(ss.max() < thr)
        n += 1
    return ok / max(n, 1), n


def pr(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def evaluate(X, y, score, video, frame, fidx, l2, hand_thr, model=None):
    """Cross-validated scores (or the given model's scores on all data)."""
    logit = np.zeros(len(y))
    if model is not None:
        logit = (X - model.mean) / model.std @ model.w + model.b
    else:
        for test in folds(video, fidx):
            train = ~test
            if y[train].min() == y[train].max():
                logit[test] = 0.0
                continue
            mean, std, w, b = train_logistic(X[train], y[train], l2=l2)
            logit[test] = (X[test] - mean) / std @ w + b
    hand_acc, n_frames = frame_accuracy(frame, y, score, hand_thr)
    model_acc, _ = frame_accuracy(frame, y, logit, 0.0)
    return dict(frames=n_frames, hand=hand_acc, model=model_acc,
                hand_pr=pr(y, (score >= hand_thr).astype(int)), model_pr=pr(y, (logit >= 0).astype(int)))


def report(r, title):
    print(f"\n{title}  ({r['frames']} frames)")
    print(f"  frames where the tape is picked correctly:  hand-made score {100 * r['hand']:5.1f} %   "
          f"trained model {100 * r['model']:5.1f} %")
    print(f"  per candidate (precision / recall):        hand-made {r['hand_pr'][0]:.2f} / {r['hand_pr'][1]:.2f}   "
          f"trained {r['model_pr'][0]:.2f} / {r['model_pr'][1]:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--l2", type=float, default=1.0, help="regularisation (higher = simpler model)")
    ap.add_argument("--min-score", type=float, default=0.9, help="the car's 'Tape detector: minimum score'")
    ap.add_argument("--eval-only", action="store_true", help="evaluate the model in --out, do not train")
    a = ap.parse_args()

    X, y, score, video, frame, fidx = load(a.csv)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    print(f"{len(y)} candidates from {len(np.unique(video))} video(s): {pos} tape, {neg} not tape")
    if a.eval_only:
        model = TapeClassifier.load(a.out)
        if model is None:
            raise SystemExit(f"no model in {a.out}")
        Xm = np.array([[float(v) for v in row] for row in X])
        if tuple(model.features) != tuple(MODEL_FEATURES):
            raise SystemExit("the model was trained with other features: train it again")
        report(evaluate(Xm, y, score, video, frame, fidx, a.l2, a.min_score, model), f"model {a.out}")
        return
    if pos < 2 or neg < 2:
        raise SystemExit("need examples of both kinds (tape and not tape)")
    if pos < MIN_POS or neg < MIN_NEG:
        print(f"  warning: few examples (aim for {MIN_POS}+ tape and {MIN_NEG}+ not-tape candidates, "
              f"from several videos and lighting conditions)")
    report(evaluate(X, y, score, video, frame, fidx, a.l2, a.min_score),
           "cross-validation (tested on data the model did not see)")

    mean, std, w, b = train_logistic(X, y, l2=a.l2)
    meta = {"trained": time.strftime("%Y-%m-%d %H:%M"), "candidates": len(y), "tape": pos,
            "videos": sorted(set(video.tolist())), "l2": a.l2}
    model = TapeClassifier(MODEL_FEATURES, mean, std, w, b, meta)
    model.save(a.out)
    print(f"\nsaved {a.out}  ({os.path.getsize(a.out)} bytes)")
    print("\nwhat the model looks at (weight on the standardised feature; + = more tape-like):")
    for i in np.argsort(-np.abs(w)):
        print(f"  {MODEL_FEATURES[i]:12s} {w[i]:+.2f}")


if __name__ == "__main__":
    main()

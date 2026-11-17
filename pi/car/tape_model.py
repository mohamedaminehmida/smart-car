"""What the tape detector LEARNS (Aymen KHECHINE, pillar 1, November 2026 additions).

Two separate kinds of learning, both tiny enough for a Raspberry Pi (a few hundred bytes of numbers):

1. TapeClassifier - learned OFFLINE, once, from labelled examples (tools/tape_label.py -> tools/tape_train.py).
   Each candidate blob found by the detector is described by ~20 numbers (edge sharpness, perspective, width in
   cm, colour compared with the floor around it, texture, glare ...). A logistic regression learns from your own
   floor which combination means "this is our tape" and which means "reflection", "shoe sole", "other line".
   Inference = one dot product per candidate (microseconds). The model is a JSON file in pi/models/.

2. TapeColourMemory - learned ONLINE, while driving, without labels.
   It remembers the colour of the tape it is following (relative to the floor next to it, so lighting changes
   cancel out) and slowly follows small changes (another roll of tape, a dirty piece, a shadow). A candidate
   whose colour is far from this memory loses points. It only learns from unambiguous detections, so it cannot
   drift onto a reflection.
"""
import json
import math
import os

import numpy as np

# Features given to the classifier. They are computed by TapeDetector for every candidate (Candidate.feats),
# so training (tools/tape_label.py runs the same detector) and driving use exactly the same numbers.
MODEL_FEATURES = (
    "sharp",        # edge gradient / contrast: crisp tape vs blurred reflection
    "surround",     # fraction of floor-looking pixels around the blob
    "side",         # fraction of the blob on the left / right image border
    "persp",        # width shrinks towards the horizon like a floor object (-1 .. 1)
    "anchor",       # lowest row / image height
    "log_elong",    # log(length / thickness)
    "length",       # length / image height
    "glare",        # burnt-out colourless pixels inside
    "track",        # overlap with the tape of the previous frame
    "vertical",     # exactly vertical in the image (reflections of table legs)
    "contrast",     # brighter than the floor by (0..1)
    "rel_light",    # (L blob - L floor) / L floor
    "sat",          # mean saturation (0..1)
    "da", "db",     # colour difference with the floor around it (Lab a*, b*)
    "texture",      # brightness spread inside / contrast (tape is uniform, a shoe sole is not)
    "log_width",    # log(width on the floor / tape width): 0 for the real tape
    "colour_dist",  # distance to the remembered tape colour (0 while the memory is empty)
    "hand",         # the hand-made score (so the model can only add knowledge to it)
)

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models", "tape_model.json")


def feature_vector(feats, names=MODEL_FEATURES):
    return np.array([float(feats.get(k, 0.0)) for k in names], np.float64)


class TapeClassifier:
    """Logistic regression on standardised features: p(tape) = 1 / (1 + exp(-(w . (x - mean) / std + b)))."""

    def __init__(self, features, mean, std, w, b, meta=None):
        self.features = tuple(features)
        self.mean = np.asarray(mean, np.float64)
        self.std = np.maximum(np.asarray(std, np.float64), 1e-6)
        self.w = np.asarray(w, np.float64)
        self.b = float(b)
        self.meta = meta or {}

    def logit(self, feats):
        x = (feature_vector(feats, self.features) - self.mean) / self.std
        return float(x @ self.w + self.b)

    def proba(self, feats):
        return 1.0 / (1.0 + math.exp(-max(min(self.logit(feats), 30.0), -30.0)))

    # -- persistence --------------------------------------------------------------------
    def to_dict(self):
        return {"kind": "logistic_regression", "features": list(self.features), "mean": self.mean.tolist(),
                "std": self.std.tolist(), "w": self.w.tolist(), "b": self.b, "meta": self.meta}

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        """The model, or None when there is no (valid) model file: the detector then uses its hand-made score."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            m = cls(d["features"], d["mean"], d["std"], d["w"], d["b"], d.get("meta"))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not (len(m.features) == len(m.mean) == len(m.std) == len(m.w)):
            return None
        return m


def train_logistic(X, y, l2=1.0, class_weight="balanced", iters=200):
    """Logistic regression by Newton's method (IRLS) in plain numpy: exact, fast, no scikit-learn needed.

    X: (n, d) raw features, y: 0/1. Returns (mean, std, w, b)."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-6] = 1.0
    Z = np.c_[(X - mean) / std, np.ones(len(X))]
    sw = np.ones(len(y))
    if class_weight == "balanced" and 0 < y.sum() < len(y):
        pos = y.sum()
        sw = np.where(y > 0, len(y) / (2.0 * pos), len(y) / (2.0 * (len(y) - pos)))
    reg = np.full(Z.shape[1], l2)
    reg[-1] = 0.0                                   # do not shrink the bias
    beta = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ beta, -30, 30)))
        grad = Z.T @ (sw * (p - y)) + reg * beta
        H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return mean, std, beta[:-1], float(beta[-1])


class TapeColourMemory:
    """Running estimate of the tape colour RELATIVE to the floor beside it: (da, db, rel_light).

    Exponential moving mean and variance; distance = Mahalanobis-like, in standard deviations. Minimum spreads
    keep it tolerant (a white-balance step or a slightly different roll of tape stays close)."""

    KEYS = ("da", "db", "rel_light")
    MIN_STD = np.array([3.0, 3.0, 0.15])
    WARM = 15                     # updates before the memory is used

    def __init__(self, alpha=0.04):
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = np.zeros(3)
        self.var = self.MIN_STD ** 2 * 4

    @property
    def ready(self):
        return self.n >= self.WARM

    def _vec(self, feats):
        return np.array([float(feats.get(k, 0.0)) for k in self.KEYS])

    def distance(self, feats):
        if not self.ready:
            return 0.0
        d = (self._vec(feats) - self.mean) / np.maximum(np.sqrt(self.var), self.MIN_STD)
        return float(np.sqrt((d ** 2).mean()))

    def update(self, feats):
        x = self._vec(feats)
        if self.n == 0:
            self.mean = x.copy()
        else:
            a = max(self.alpha, 1.0 / (self.n + 1))     # quick at first, then slow
            diff = x - self.mean
            self.mean += a * diff
            self.var = (1 - a) * (self.var + a * diff ** 2)
        self.n += 1

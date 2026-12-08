"""Tape likeness of every pixel, fast (ATLAS step 1).

Why this is NOT a full detector: the earlier detectors decided "this blob is the line" in every single frame, with
ever more rules (and 200 ms per frame on the Pi for the smartest one). Here a frame only says, pixel by pixel, "this
looks like tape" (a probability); WHAT the line is gets decided on the floor map (memory.py), where the tape has a
constant width, stays put while the car moves, and is seen again and again from different head poses. A reflection
that looks like tape for a few frames does not survive there.

Method (course: colour spaces, neighbourhood filters, a small classifier):
  * the frame is shrunk to 160 x 120 (cv2.INTER_AREA = averaging: also removes noise);
  * a few cheap features per pixel: brightness, saturation, brightness relative to the floor and to the brightest
    parts of this very frame (so the camera's auto-exposure swings matter less), centre-surround contrast at two
    scales (box filters), local edge strength, redness (traffic cones), image row;
  * a tiny neural network (multi-layer perceptron 10 -> 16 -> 8 -> 1, about 300 weights), trained on our own
    recordings (tools/atlas_train.py), gives the probability. It runs as three matrix products in numpy: no
    deep-learning library on the Pi. When no trained model file is there, a hand-made formula on the same features is
    used (it is also the teacher that makes the first training labels).

Cost: about 2 ms on a laptop, under 10 ms on a Pi 4 for the whole step.
"""
import json
import os

import cv2
import numpy as np

PW, PH = 160, 120
FEATURES = ("L", "S", "Ln", "c_small", "c_large", "edge", "red", "row", "floor", "hi")
MODEL_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          "models", "atlas_tape.json")


def shrink(frame):
    if frame.shape[1] == PW and frame.shape[0] == PH:
        return frame
    return cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)


def features(small):
    """small: BGR uint8 (PH, PW). Returns (F float32 (PH, PW, 10), info dict)."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    L = hsv[..., 2].astype(np.float32) * (1.0 / 255.0)
    S = hsv[..., 1].astype(np.float32) * (1.0 / 255.0)
    lo = L[PH // 3:]                                         # the lower two thirds: mostly floor
    floor = float(np.percentile(lo[::2, ::2], 30))
    # the bright end of the scale from the FLOOR part too, and not its very brightest pixels: the 98th percentile
    # of the whole frame was a lit wall, a window, or the tape where a reflection lies on it, and every plain piece
    # of tape then looked dull (missed 40 cm ahead: the line "ended" in the middle of the track, simulator round 8)
    hi = float(np.percentile(lo[::2, ::2], 92))
    span = max(hi - floor, 0.18)                             # a frame without anything bright: no fake contrast
    Ln = np.clip((L - floor) / span, -0.5, 1.5)
    c1 = L - cv2.boxFilter(L, -1, (25, 25), borderType=cv2.BORDER_REFLECT)
    c2 = L - cv2.boxFilter(L, -1, (75, 75), borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.dilate(np.abs(gx) + np.abs(gy), np.ones((5, 5), np.uint8))
    b, g, r = small[..., 0].astype(np.float32), small[..., 1].astype(np.float32), small[..., 2].astype(np.float32)
    red = (r - np.maximum(g, b)) * (1.0 / 255.0)
    row = np.repeat((np.arange(PH, dtype=np.float32) / PH)[:, None], PW, 1)
    F = np.stack([L, S, Ln, c1, c2, np.minimum(edge, 2.0), red, row,
                  np.full_like(L, floor), np.full_like(L, hi)], -1)
    info = {"floor": floor, "hi": hi,
            "sharp": float(np.percentile(edge[::2, ::2], 95)),          # low = motion blur / nothing in view
            "burnt": float(np.mean(L[::2, ::2] > 0.97))}                 # share of burnt-out pixels
    return F, info


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def prior(F):
    """Hand-made tape likeness (no trained model): bright against the floor, not coloured, with contrast."""
    L, S, Ln, c1, c2, edge, red = (F[..., i] for i in range(7))
    p = _sig(9.0 * (Ln - 0.62)) * _sig(14.0 * (0.30 - S)) * _sig(40.0 * (0.05 - red))
    p = p * _sig(25.0 * (np.maximum(c1, c2) - 0.03)) * _sig(12.0 * (L - 0.45))
    return p.astype(np.float32)


class TapeNet:
    """The small network. Weights: models/atlas_tape.json ({"mean", "std", "W": [...], "b": [...]})."""

    def __init__(self, path=None):
        self.path = path or MODEL_FILE
        self.layers = None
        self.mean = self.std = None
        self.info = {}
        self.load()

    def load(self):
        try:
            with open(self.path) as f:
                d = json.load(f)
            self.mean = np.asarray(d["mean"], np.float32)
            self.std = np.asarray(d["std"], np.float32)
            self.layers = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in zip(d["W"], d["b"])]
            self.info = d.get("info", {})
        except (OSError, ValueError, KeyError):
            self.layers = None

    @property
    def trained(self):
        return self.layers is not None

    def forward(self, X):
        """X (N, 10) float32 -> probability (N,)."""
        h = (X - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                np.maximum(h, 0.0, out=h)
        return _sig(h[:, 0])

    def __call__(self, F):
        if self.layers is None:
            return prior(F)
        return self.forward(F.reshape(-1, F.shape[-1])).reshape(F.shape[:2]).astype(np.float32)


class TapeVision:
    """frame -> (p, info): p float32 (PH, PW) in 0..1."""

    def __init__(self, model_path=None):
        self.net = TapeNet(model_path)

    def process(self, frame):
        small = shrink(frame)
        F, info = features(small)
        p = self.net(F)
        info["tape_frac"] = float(np.mean(p[::2, ::2] > 0.5))
        info["model"] = "net" if self.net.trained else "prior"
        return p, info

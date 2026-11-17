"""
Image preprocessing for real cameras (and phone videos).
Written by Aymen KHECHINE (group 7, perception pillar), integrated unchanged.

  * crop_black_borders: phone videos are often letter/pillar-boxed (a portrait video saved
    inside a landscape frame). The black bars break the camera geometry -> remove them.
  * gray_world: white balance correction. Auto white balance of cameras drifts (blue cast
    under window back-light, yellow under sunlight); the gray-world assumption brings the
    average colour back to neutral grey.
  * glare_map: probability that a pixel is a specular reflection / burnt-out glare:
    very bright, little colour, and smooth (no sharp edge inside).
"""

import cv2
import numpy as np


class BorderCropper:
    """Finds the black bars once (on the first frames) and crops every frame the same way."""

    def __init__(self, thr=18, frames_to_learn=5):
        self.thr, self.n = thr, frames_to_learn
        self.box = None
        self.seen = 0
        self.acc = None

    @staticmethod
    def _run(mask):
        best, start = (0, len(mask)), None
        best_len = 0
        for i, v in enumerate(list(mask) + [False]):
            if v and start is None:
                start = i
            if not v and start is not None:
                if i - start > best_len:
                    best, best_len = (start, i), i - start
                start = None
        return best

    def __call__(self, frame):
        if self.seen < self.n:
            g = frame.max(2)
            cols = np.median(g, 0) > self.thr
            x0, x1 = self._run(cols)
            rows = np.median(g[:, x0:x1], 1) > self.thr
            y0, y1 = self._run(rows)
            box = (x0, y0, x1, y1)
            # keep the largest box seen (a dark first frame must not crop too much)
            if self.box is None or (x1 - x0) * (y1 - y0) > (self.box[2] - self.box[0]) * (self.box[3] - self.box[1]):
                self.box = box
            self.seen += 1
        x0, y0, x1, y1 = self.box
        if (x1 - x0) < 0.2 * frame.shape[1] or (y1 - y0) < 0.2 * frame.shape[0]:
            return frame  # suspicious (black image): do not crop
        return frame[y0:y1, x0:x1]


def gray_world(frame, strength=0.8):
    """White balance: scale B, G, R so that their means become equal."""
    f = frame.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    gain = means.mean() / means
    gain = 1 + strength * (gain - 1)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def glare_map(frame, hsv=None):
    """0..1 map of specular glare: very bright and unsaturated."""
    if hsv is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    bright = np.clip((v - 200) / 40, 0, 1)
    grey = np.clip((80 - s) / 60, 0, 1)
    return bright * grey

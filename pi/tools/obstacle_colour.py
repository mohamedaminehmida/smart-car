"""Learn the colour of YOUR obstacles (boxes, bins, ...) for the camera obstacle detector.

    python tools/obstacle_colour.py --source recordings/rec-....mp4      # -> pi/models/obstacle_colour.npz

One frame out of --every is shown. Drag a rectangle around each obstacle and press Enter (or Space) after each
one; press Esc when the frame is done (Esc on a frame without rectangles skips it); q quits and saves.
Everything else in the lower half of the picture is taken as "floor" (the tape and burnt-out reflections are
left out). The result is two small colour histograms (hue x saturation): for every pixel the car then asks
"is this colour more often an obstacle or the floor?" (Bayes rule). Lighting changes the brightness much more
than the hue, which is why brightness is not used.

Copy pi/models/obstacle_colour.npz to the Pi; it is used when "Use the learned obstacle colour" is ticked
(Tuning, Obstacles). Without it, the detector looks for cardboard brown.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from car.obstacles import DEFAULT_COLOUR_PATH, ObstacleColour  # noqa: E402
from tape_label import open_frames  # noqa: E402


def floor_mask(hsv, boxes):
    h, w = hsv.shape[:2]
    m = np.zeros((h, w), bool)
    m[h // 2:] = True
    for x, y, bw, bh in boxes:
        m[max(y - 10, 0):y + bh + 10, max(x - 10, 0):x + bw + 10] = False
    m &= ~((hsv[..., 1] < 50) & (hsv[..., 2] > 140))        # the tape and glare are not "floor colour"
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--out", default=DEFAULT_COLOUR_PATH)
    a = ap.parse_args()
    hsvs, objs, floors = [], [], []
    for idx, frame in open_frames(a.source):
        if idx % a.every:
            continue
        boxes = cv2.selectROIs("obstacle_colour: box the obstacles, Enter after each, Esc = next frame", frame,
                               showCrosshair=False)
        key = cv2.waitKey(1) & 0xFF
        if len(boxes):
            hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
            obj = np.zeros(hsv.shape[:2], bool)
            for x, y, bw, bh in boxes:
                obj[y:y + bh, x:x + bw] = True
            hsvs.append(hsv)
            objs.append(obj)
            floors.append(floor_mask(hsv, boxes))
            print(f"frame {idx}: {len(boxes)} obstacle(s)")
        if key == ord("q"):
            break
    cv2.destroyAllWindows()
    if not hsvs:
        raise SystemExit("no obstacle boxed: nothing learned")
    model = ObstacleColour.learn(hsvs, objs, floors)
    model.save(a.out)
    print(f"learned from {len(hsvs)} frames -> {a.out}")


if __name__ == "__main__":
    main()

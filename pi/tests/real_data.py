"""Real-car footage for the perception tests ([P], round 4): sessions of 18 Nov 2026 and the older screenshots.

`sessions()` lists the recorded runs; `Replay(session)` replays one through `Perception` exactly as the car would
have seen it: the car's saved settings (meta.json), the head angles of every frame (telemetry pan / tilt -> pose) and
the wheel commands. `P_LABELS` are [P]'s own coarse labels, made by looking at every frame (ranges of frame indices
of raw.mp4): good enough for detection-rate / false-line thresholds. When `labels.json` ([R]) exists it can refine
them, but these tests do not depend on it.

Label classes per frame:
  tape   - the tape is clearly in the picture (anchored, >= ~5 % of the frame): must be detected;
  none   - no tape at all (bare floor, window reflections, wall): NO line may be accepted;
  (frames in neither list: slivers of tape at a corner / far tape at the top edge: either answer is fine).
"""
import bisect
import glob
import json
import os

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "data", "real")

# session name -> {"tape": [(first, last)], "none": [...], "reflection": [...], "wall": [...]} (inclusive ranges)
P_LABELS = {
    "20261118-104144_hybrid_s90": {"tape": [(0, 24)], "none": [(27, 31)]},
    "20261118-104325_hybrid_s90": {"tape": [(0, 26)], "none": [(31, 47)], "reflection": [(33, 47)]},
    "20261118-104355_hybrid_s90": {"tape": [(0, 24)], "none": [(26, 40)], "wall": [(32, 40)]},
    "20261118-104425_hybrid_s90": {"tape": [(0, 23)], "none": [(32, 32)]},
    "20261118-104439_hybrid_s90": {"tape": [(0, 26)], "none": [(28, 33)]},
    "20261118-104454_hybrid_s90": {"tape": [(0, 23)], "none": [(25, 46)], "reflection": [(35, 46)]},
}


def sessions():
    return sorted(d for d in glob.glob(os.path.join(REAL, "sessions", "*")) if os.path.exists(os.path.join(d, "raw.mp4")))


def label_of(name, idx):
    """'tape', 'none' or None (ambiguous) for frame idx of a session; plus the set of tags (reflection, wall)."""
    lab = P_LABELS.get(name, {})
    hit = lambda key: any(a <= idx <= b for a, b in lab.get(key, []))
    kind = "tape" if hit("tape") else "none" if hit("none") else None
    return kind, {t for t in ("reflection", "wall") if hit(t)}


def read_frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


class Replay:
    """One recorded session: frames, their timestamps (s, relative to 'autopilot engaged'), and the telemetry."""

    def __init__(self, folder):
        self.folder = folder
        self.name = os.path.basename(folder)
        with open(os.path.join(folder, "meta.json")) as f:
            self.meta = json.load(f)
        self.frames = read_frames(os.path.join(folder, "raw.mp4"))
        fps = float(self.meta.get("fps", 10))
        t0 = float(self.meta.get("video_t0_s", 0.0))
        self.ts = [t0 + i / fps for i in range(len(self.frames))]
        self.tel = []
        with open(os.path.join(folder, "telemetry.jsonl")) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.tel.append(json.loads(line))
        self._tt = [r["t"] for r in self.tel]

    def telemetry_at(self, t):
        i = min(max(bisect.bisect_right(self._tt, t) - 1, 0), len(self.tel) - 1)
        return self.tel[i]

    def config(self, tmp_path, **overrides):
        """The car's settings during the run (with overrides), as a Config."""
        from car.config import Config
        cfg = Config(str(tmp_path))
        for k, v in self.meta.get("config", {}).items():
            cfg.set(k, v)
        for k, v in overrides.items():
            cfg.set(k, v)
        return cfg

    def perception(self, tmp_path, **overrides):
        """A Perception fed with the head pose of each frame (from the recorded servo angles)."""
        from car.camera_pose import servo_to_pose
        from car.perception import Perception
        cfg = self.config(tmp_path, **overrides)
        per = Perception(cfg)

        def pose_at(ts):
            r = self.telemetry_at(ts)
            return servo_to_pose(cfg, r.get("pan", cfg["cam_calib_pan"]), r.get("tilt", cfg["cam_calib_tilt"]))

        per.pose_at = pose_at
        # the motion check needs what the car did: wheel power and steering from the telemetry, and the speed from
        # a visual odometry run on the replayed frames (as on the car: fresh for each frame; the recorded one is a
        # held value)
        from car.ground_motion import MotionHistory
        from car.odometry import VisualOdometry
        per.motion = MotionHistory(keep_s=5.0)
        per.replay_vodo = VisualOdometry(cfg)
        return per

    def step(self, per, i):
        """Process frame i as the car's vision thread would: odometry, motion history, perception."""
        frame, ts = self.frames[i], self.ts[i]
        vodo = per.replay_vodo
        vodo.process(frame, ts, per)
        r = self.telemetry_at(ts)
        per.motion.record(ts, r.get("speed", 0.0), r.get("steer", 0.0), vodo.speed_at(ts), vodo.ts)
        return per.process(frame, ts, i)


def screenshots():
    """The 14 older screenshots (another tool's window around a phone video of the same room, with that tool's
    drawings on it): returns [(name, camera picture cropped out of the window, BGR)]."""
    out = []
    for p in sorted(glob.glob(os.path.join(REAL, "screenshots", "*.png"))):
        img = cv2.imread(p)
        if img is None:
            continue
        out.append((os.path.splitext(os.path.basename(p))[0], crop_screenshot(img)))
    return out


def crop_screenshot(img):
    """Cut the camera picture out of a window screenshot: drop the title bar, the gauge column on the right and
    the black letterbox bars."""
    h, w = img.shape[:2]
    top = int(0.045 * h)
    body = img[top:, :int(0.86 * w)]
    g = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY)
    cols = (g > 12).mean(0) > 0.5
    xs = [i for i, c in enumerate(cols) if c]
    if not xs:
        return body
    # the widest run of non-black columns
    runs, start = [], xs[0]
    for a, b in zip(xs, xs[1:] + [None]):
        if b is None or b != a + 1:
            runs.append((start, a))
            start = b
    x0, x1 = max(runs, key=lambda r: r[1] - r[0])
    return body[:, x0:x1 + 1]

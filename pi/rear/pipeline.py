"""Rear camera pipeline: frame -> person (who, where) -> tape behind the car -> fall check -> guard report.

Standalone: it does not talk to the autopilot. Use:

    rear = RearPipeline(RearConfig.load())
    rear.enrol_box(frame, (x0, y0, x1, y1))     # or feed frames to rear.auto_enrol(frame) while the car stands still
    report = rear.process(frame, t)             # RearReport: state, action, speed_cap, sound, guide_side ...
"""
import cv2
import numpy as np

from .fall import FallDetector
from .geometry import RearCamera
from .guard import FollowerGuard
from .person import MotionEnroller, PersonFinder, hog_find_person
from .rear_line import RearLineFinder

COLORS = {"OK": (60, 200, 60), "DRIFTING": (0, 200, 255), "OFF_LINE": (0, 120, 255), "TOO_FAR": (255, 160, 0),
          "LOST": (200, 200, 200), "TOO_CLOSE": (0, 0, 255), "FALLEN": (255, 0, 255), "WAITING": (150, 150, 150)}


class RearPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cam = RearCamera(cfg)
        self.person = PersonFinder(cfg, self.cam)
        self.line = RearLineFinder(cfg, self.cam)
        self.fall = FallDetector(cfg)
        self.guard = FollowerGuard(cfg)
        self.enroller = None
        self.n = 0
        self.last = None
        self.last_obs = None
        self.last_line = None

    # ---------------------------------------------------------------- enrolment
    def enrol_box(self, frame, box, mask=None):
        self.person.enrol(frame, box, mask)
        self.fall.reset()
        self.guard.reset()

    def enrol_hog(self, frame):
        box = hog_find_person(frame)
        if box is not None:
            self.enrol_box(frame, box)
        return box

    def auto_enrol(self, frame):
        """Call with consecutive frames while the CAR STANDS STILL and the person moves behind it.
        Returns the box once enrolled, else None."""
        if self.enroller is None:
            self.enroller = MotionEnroller(self.cfg)
        if self.enroller.add(frame):
            box, mask = self.enroller.result()
            self.enroller = None
            if box is not None:
                self.enrol_box(frame, box, mask)
                return box
        return None

    # ---------------------------------------------------------------- one frame
    def process(self, frame, t):
        self.n += 1
        if self.last is not None and self.cfg.process_every > 1 and self.n % self.cfg.process_every:
            return self.last
        obs = self.person.find(frame, t, self._tape_columns(frame.shape[0]))
        line = self.line.find(frame, t, obs.box if obs.seen else None)
        fallen = self.fall.update(obs, t)
        rep = self.guard.update(t, obs, line, fallen, self.person.enrolled)
        if self.fall.fallen and rep.changed and rep.state == "FALLEN":
            rep.events.append("fall: " + self.fall.reason)
        self.last, self.last_obs, self.last_line = rep, obs, line
        return rep

    def _tape_columns(self, H):
        """Columns covered by the tape on every picture row (from the previous frame's fit), or None."""
        line = self.last_line
        if line is None or line.source != "tape":
            return None
        out = np.full((H, 2), np.nan)
        z = np.linspace(self.cam.nearest_floor_z(), self.cfg.tape_search_z[1] + 0.5, 200)
        x = np.array([line.x_at(v) for v in z])
        hw = self.cfg.tape_width_m / 2 + 0.02
        for xs in (x - hw, x + hw):
            uv, d = self.cam.project(np.stack([xs, np.zeros_like(z), z], 1))
            rows = np.round(uv[:, 1]).astype(int)
            ok = (rows >= 0) & (rows < H) & (d > 0.05)
            for r, u in zip(rows[ok], uv[ok, 0]):
                lo, hi = out[r]
                out[r] = (u if np.isnan(lo) else min(lo, u), u if np.isnan(hi) else max(hi, u))
        # fill the gaps between sampled rows
        good = np.flatnonzero(np.isfinite(out[:, 0]))
        if len(good) >= 2:
            for c in (0, 1):
                out[good[0]:good[-1] + 1, c] = np.interp(np.arange(good[0], good[-1] + 1), good, out[good, c])
        out[:, 0] -= 3
        out[:, 1] += 3
        return out

    def reset_alarm(self):
        """Operator acknowledged the fall (or any latched state)."""
        self.fall.reset()
        self.guard.reset()

    # ---------------------------------------------------------------- drawing
    def draw(self, frame, rep=None):
        rep = rep or self.last
        img = frame.copy()
        if rep is None:
            return img
        col = COLORS.get(rep.state, (255, 255, 255))
        line = self.last_line
        if line is not None:
            zs = [self.cam.nearest_floor_z() + 0.05 * i for i in range(60)]
            pts = []
            for z in zs:
                uv, d = self.cam.project([[line.x_at(z), 0.0, z]])
                if d[0] > 0.1:
                    pts.append((int(uv[0, 0]), int(uv[0, 1])))
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, (0, 255, 255) if line.source == "tape" else (0, 140, 255), 1)
        o = self.last_obs
        if o is not None and o.seen:
            x0, y0, x1, y1 = o.box
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
            cv2.circle(img, (int(o.foot_px[0]), int(min(o.foot_px[1], img.shape[0] - 3))), 4, col, -1)
        txt = "%s  %s" % (rep.state, rep.action)
        if rep.distance_m is not None:
            txt += "  d=%.2fm" % rep.distance_m
        if rep.deviation_m is not None:
            txt += "  dev=%+.2fm" % rep.deviation_m
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        if rep.guide_side:
            cv2.putText(img, "guide: step %s %.2fm" % (rep.guide_side, rep.guide_m), (6, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        if rep.sound:
            cv2.putText(img, "SOUND: %s" % rep.sound, (6, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        return img

"""Where the camera is looking, from the pan / tilt servo angles (shared contract, November 2026).

The camera sits on a pan-tilt head. The floor geometry (car/geometry.py) needs the camera's real angles:
    yaw   (deg, + = looking to the RIGHT of the car's axis)
    pitch (deg, + = looking DOWN, below the horizontal)
They follow the servo angles linearly around the calibration point:
    pitch = cam_pitch_deg + cam_tilt_gain * (tilt - cam_calib_tilt)
    yaw   =                 cam_pan_gain  * (pan  - cam_calib_pan)
`pan` / `tilt` are the LOGICAL servo angles used everywhere in core.py (before the *_reversed flags are applied).
The gains (sign and scale) and the servo lag are found by the calibration (car/calibration.py).

ServoHistory remembers where the servos were, so a frame captured 120 ms ago is measured with the angles the
camera had THEN, not now (the head may be moving).

Lever arm: the lens is not ON the pan and tilt axes, so it moves a little when the head turns (it swings on the
bracket). Measured on the head: the tilt axis is `cam_pan_arm_cm` in front of the pan axis, and the lens is
`cam_lens_arm_cm` in front of the tilt axis along the viewing direction. With 2 cm, tilting from 20 to 40 deg
lowers the lens by 0.6 cm, which shifts a floor point at 40 cm by ~2 cm: worth modelling. The car frame's origin
is the floor point under the lens at the REFERENCE pose (looking straight ahead, at the calibration tilt, where
`cam_height_cm` is measured), and it does not move with the head.
"""
import bisect
import math
import threading
from collections import deque
from dataclasses import dataclass

from .geometry import CameraModel


@dataclass(frozen=True)
class CameraPose:
    yaw_deg: float = 0.0
    pitch_deg: float = 20.0


def servo_to_pose(cfg, pan, tilt):
    pitch = float(cfg["cam_pitch_deg"]) + float(cfg["cam_tilt_gain"]) * (float(tilt) - float(cfg["cam_calib_tilt"]))
    yaw = float(cfg["cam_pan_gain"]) * (float(pan) - float(cfg["cam_calib_pan"]))
    return CameraPose(yaw, pitch)


def pose_to_servo(cfg, yaw_deg, pitch_deg):
    """Inverse of servo_to_pose: the logical (pan, tilt) servo angles that give this camera direction."""
    tg = float(cfg["cam_tilt_gain"]) or 1.0
    pg = float(cfg["cam_pan_gain"]) or -1.0
    tilt = float(cfg["cam_calib_tilt"]) + (float(pitch_deg) - float(cfg["cam_pitch_deg"])) / tg
    pan = float(cfg["cam_calib_pan"]) + float(yaw_deg) / pg
    return pan, tilt


def lens_offset(cfg, pose):
    """Where the lens is at this pose, relative to the reference pose (yaw 0, pitch cam_pitch_deg): (dx right,
    dy up, dz ahead) in metres. Pan axis vertical; tilt axis `cam_pan_arm_cm` ahead of it (turning with the pan);
    lens `cam_lens_arm_cm` ahead of the tilt axis along the optical axis."""
    a = float(cfg["cam_pan_arm_cm"]) / 100.0
    b = float(cfg["cam_lens_arm_cm"]) / 100.0
    if a == 0.0 and b == 0.0:
        return 0.0, 0.0, 0.0
    y, p = math.radians(pose.yaw_deg), math.radians(pose.pitch_deg)
    p0 = math.radians(float(cfg["cam_pitch_deg"]))
    r = a + b * math.cos(p)                 # horizontal reach of the lens from the pan axis
    return (r * math.sin(y), -b * (math.sin(p) - math.sin(p0)), r * math.cos(y) - (a + b * math.cos(p0)))


def camera_for_pose(cfg, pose, width=640, height=480):
    """The CameraModel of a frame taken at this head pose (outputs in the car frame)."""
    dx, dy, dz = lens_offset(cfg, pose)
    return CameraModel(width=int(width), height=int(height), hfov_deg=float(cfg["cam_hfov_deg"]),
                       height_m=float(cfg["cam_height_cm"]) / 100.0 + dy, pitch_deg=float(pose.pitch_deg),
                       yaw_deg=float(pose.yaw_deg), lens_x_m=dx, lens_z_m=dz)


def reference_pose(cfg):
    """The calibration pose (head straight ahead at the calibration tilt): used when the servo angles are unknown."""
    return CameraPose(0.0, float(cfg["cam_pitch_deg"]))


def pose_moved(a, b, tol_deg):
    """True when two poses differ by more than tol_deg in yaw or pitch (None counts as moved)."""
    if a is None or b is None:
        return True
    return abs(a.yaw_deg - b.yaw_deg) > tol_deg or abs(a.pitch_deg - b.pitch_deg) > tol_deg


class ServoHistory:
    """(time, pan, tilt) of the head as commanded (after slew limiting), last few seconds.

    Written by the control loop and read by the vision thread: a lock keeps the three queues consistent (a deque
    copied while another thread appends to it raises "deque mutated during iteration")."""

    def __init__(self, keep_s=3.0):
        self.keep_s = keep_s
        self.t, self.pan, self.tilt = deque(), deque(), deque()
        self._lock = threading.Lock()

    def record(self, t, pan, tilt):
        with self._lock:
            if self.t and t <= self.t[-1]:
                return
            self.t.append(t)
            self.pan.append(float(pan))
            self.tilt.append(float(tilt))
            while self.t and t - self.t[0] > self.keep_s:
                self.t.popleft()
                self.pan.popleft()
                self.tilt.popleft()

    def at(self, t, lag_s=0.0):
        """Servo angles at time t - lag (the servo reaches a command a little later). None when empty."""
        with self._lock:
            if not self.t:
                return None
            t = t - lag_s
            ts = list(self.t)
            i = bisect.bisect_right(ts, t)
            if i == 0:
                return self.pan[0], self.tilt[0]
            if i >= len(ts):
                return self.pan[-1], self.tilt[-1]
            t0, t1 = ts[i - 1], ts[i]
            a = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return (self.pan[i - 1] + a * (self.pan[i] - self.pan[i - 1]),
                    self.tilt[i - 1] + a * (self.tilt[i] - self.tilt[i - 1]))

    def crossing(self, which, level, after=0.0):
        """First time after `after` at which the commanded pan / tilt crossed `level` (linear interpolation), or
        None. Used to time the servo lag."""
        with self._lock:
            ts, vs = list(self.t), list(self.pan if which == "pan" else self.tilt)
        for i in range(1, len(ts)):
            if ts[i] <= after:
                continue
            a, b = vs[i - 1] - level, vs[i] - level
            if a == 0.0:
                return ts[i - 1]
            if a * b < 0 or b == 0.0:
                return ts[i - 1] + (ts[i] - ts[i - 1]) * a / (a - b)
        return None

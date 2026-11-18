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
from typing import Optional

import numpy as np

from .geometry import CameraModel

# ---- [G] the head as an explicit kinematic chain (round 4, November 2026) ----------------------------------------
#
#   chassis --(pan servo, vertical axis)--> pan stage --(tilt servo, horizontal axis)--> tilt bracket --> camera
#
#   SERVO MODEL (fixed once measured; it does not change when the camera is taken off and put back):
#     head yaw   = cam_pan_gain  * (pan  - cam_calib_pan)          + = bracket turned to the right
#     head pitch = cam_pitch_deg + cam_tilt_gain * (tilt - cam_calib_tilt)     + = bracket looking down
#     tilt axis  = cam_pan_arm_cm in front of the pan axis (turns with the pan stage)
#     servo lag  = cam_servo_lag_s
#   CAMERA ON THE BRACKET (the only part that changes when the camera is remounted: it is held by a pin):
#     lens       = cam_lens_arm_cm in front of the tilt axis along the bracket's viewing direction,
#                  cam_lens_up_cm above it (perpendicular to the viewing direction), cam_lens_side_cm to the right
#     small angles of the camera on the bracket: cam_roll_deg (about the optical axis), cam_mount_yaw_deg (about
#                  the bracket's up axis); the pitch offset is inside cam_pitch_deg (pitch at the calibration tilt)
#     lens height at the reference pose: cam_height_cm
#   The camera's own yaw / pitch / roll are the bracket's angles combined with the two small mount angles.
#   Every key is read with a default, so a plain dict with only the round-3 keys still works (tests, old tools).
MOUNT_KEYS = ("cam_pitch_deg", "cam_roll_deg", "cam_mount_yaw_deg", "cam_height_cm")
SERVO_KEYS = ("cam_calib_pan", "cam_calib_tilt", "cam_pan_gain", "cam_tilt_gain", "cam_servo_lag_s",
              "cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm", "cam_lens_side_cm")


# Known heads (Param `head_hardware`): what is fixed by the hardware. Lengths in cm. `lens_cm_level` = lens height
# when the bracket looks horizontally (None: keep what is saved / measure it). The printed head's numbers come from
# hardware/head_mount/params.py ([M]); the calibration refines the arms and finds the tilt servo's direction (it sits
# on the other side on the printed head, so its sign may differ from the kit's).
# `sonic_on_bracket` (option A): the sensor's cans tilt with the camera, `up` cm above the optical axis and `fwd` cm
# in front of the tilt axis, so their height is sonic_height_cm (at pitch 0) - up (1 - cos p) - fwd sin p
# (hardware/head_mount/README.md: 18.0 + 2.7 cos p - 1.96 sin p). None: the height does not change with the tilt.
HEAD_PRESETS = {
    "freenove": dict(cam_pan_arm_cm=0.0, cam_lens_arm_cm=2.0, cam_lens_up_cm=0.0, cam_lens_side_cm=0.0,
                     lens_cm_level=None, sonic_mount="head", sonic_height_cm=None, view_max_pitch_deg=80,
                     sonic_on_bracket=None),
    "printed_A": dict(cam_pan_arm_cm=1.0, cam_lens_arm_cm=1.2, cam_lens_up_cm=0.0, cam_lens_side_cm=0.0,
                      lens_cm_level=18.0, sonic_mount="head", sonic_height_cm=20.7, view_max_pitch_deg=80,
                      sonic_on_bracket={"up": 2.7, "fwd": 1.96}),
    "printed_B": dict(cam_pan_arm_cm=1.0, cam_lens_arm_cm=1.2, cam_lens_up_cm=0.0, cam_lens_side_cm=0.0,
                      lens_cm_level=18.0, sonic_mount="pan", sonic_height_cm=11.4, view_max_pitch_deg=50,
                      sonic_on_bracket=None),
}


def apply_head_preset(cfg, name):
    """Fill the settings fixed by a head's hardware (lever arms, sensor mount, lens height, steepest useful view)
    and mark the camera as not calibrated: the Smart calibration must run on the new head. Returns the preset."""
    pre = HEAD_PRESETS[name]
    for k in ("cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm", "cam_lens_side_cm", "sonic_mount",
              "view_max_pitch_deg"):
        cfg.set(k, pre[k])
    if pre["sonic_height_cm"] is not None:
        cfg.set("sonic_height_cm", pre["sonic_height_cm"])
    if pre["lens_cm_level"] is not None:
        # cam_height_cm is the lens height at the reference pose (bracket pitched by cam_pitch_deg)
        p = math.radians(float(cfg["cam_pitch_deg"]))
        cfg.set("cam_height_cm", pre["lens_cm_level"] - pre["cam_lens_arm_cm"] * math.sin(p)
                - pre["cam_lens_up_cm"] * (1.0 - math.cos(p)))
    for k, v in (("cam_roll_deg", 0.0), ("cam_mount_yaw_deg", 0.0), ("cam_calibrated", False), ("cam_calib_done", 0),
                 ("cam_calib_quality", 0)):
        cfg.set(k, v)
    cfg.set("head_hardware", name)
    return pre


def _get(cfg, key, default=0.0):
    try:
        return float(cfg[key])
    except (KeyError, TypeError, ValueError):
        return default


@dataclass(frozen=True)
class CameraPose:
    yaw_deg: float = 0.0             # where the CAMERA looks (+ right)
    pitch_deg: float = 20.0          # (+ down)
    roll_deg: float = 0.0            # camera rolled about its optical axis (+ clockwise seen from behind)
    head_yaw_deg: Optional[float] = None      # the BRACKET's angles (lever arm); None = same as the camera's
    head_pitch_deg: Optional[float] = None

    @property
    def bracket(self):
        return (self.yaw_deg if self.head_yaw_deg is None else self.head_yaw_deg,
                self.pitch_deg if self.head_pitch_deg is None else self.head_pitch_deg)


def head_angles(cfg, pan, tilt):
    """Bracket (head) yaw and pitch in degrees for the logical servo angles: the servo model alone."""
    pitch = float(cfg["cam_pitch_deg"]) + float(cfg["cam_tilt_gain"]) * (float(tilt) - float(cfg["cam_calib_tilt"]))
    yaw = float(cfg["cam_pan_gain"]) * (float(pan) - float(cfg["cam_calib_pan"]))
    return yaw, pitch


def _rot_world_to_cam(yaw_deg, pitch_deg):
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    Rp = np.array([[1, 0, 0], [0, -math.cos(p), -math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    return Rp @ Ry


def compose_mount(head_yaw, head_pitch, roll_deg, mount_yaw_deg):
    """Camera yaw / pitch / roll (deg) = the bracket's direction + the camera's small angles ON the bracket
    (mount yaw about the bracket's up axis, then roll about the optical axis)."""
    if not roll_deg and not mount_yaw_deg:
        return head_yaw, head_pitch, 0.0
    d, r = math.radians(mount_yaw_deg), math.radians(roll_deg)
    Rd = np.array([[math.cos(d), 0, -math.sin(d)], [0, 1, 0], [math.sin(d), 0, math.cos(d)]])
    Rr = np.array([[math.cos(r), math.sin(r), 0], [-math.sin(r), math.cos(r), 0], [0, 0, 1]])
    R = Rr @ Rd @ _rot_world_to_cam(head_yaw, head_pitch)
    yaw = math.degrees(math.atan2(R[2, 0], R[2, 2]))
    pitch = math.degrees(-math.asin(max(-1.0, min(1.0, R[2, 1]))))
    roll = math.degrees(math.atan2(-R[0, 1], -R[1, 1]))
    return yaw, pitch, roll


def servo_to_pose(cfg, pan, tilt):
    hy, hp = head_angles(cfg, pan, tilt)
    roll, myaw = _get(cfg, "cam_roll_deg"), _get(cfg, "cam_mount_yaw_deg")
    if not roll and not myaw:
        return CameraPose(hy, hp)
    y, p, r = compose_mount(hy, hp, roll, myaw)
    return CameraPose(y, p, r, hy, hp)


def pose_to_servo(cfg, yaw_deg, pitch_deg):
    """Inverse of servo_to_pose: the logical (pan, tilt) servo angles that give this camera direction."""
    tg = float(cfg["cam_tilt_gain"]) or 1.0
    pg = float(cfg["cam_pan_gain"]) or -1.0
    hy, hp = float(yaw_deg), float(pitch_deg)
    roll, myaw = _get(cfg, "cam_roll_deg"), _get(cfg, "cam_mount_yaw_deg")
    if roll or myaw:                       # the mount angles are small: two fixed-point steps are exact enough
        for _ in range(3):
            y, p, _r = compose_mount(hy, hp, roll, myaw)
            hy, hp = hy + (float(yaw_deg) - y), hp + (float(pitch_deg) - p)
    tilt = float(cfg["cam_calib_tilt"]) + (hp - float(cfg["cam_pitch_deg"])) / tg
    pan = float(cfg["cam_calib_pan"]) + hy / pg
    return pan, tilt


def _lens_position(cfg, head_yaw, head_pitch):
    """Lens position relative to the foot of the pan axis' top (x right, y up, z ahead), metres."""
    a = _get(cfg, "cam_pan_arm_cm") / 100.0
    b = _get(cfg, "cam_lens_arm_cm") / 100.0
    u = _get(cfg, "cam_lens_up_cm") / 100.0
    s = _get(cfg, "cam_lens_side_cm") / 100.0
    y, p = math.radians(head_yaw), math.radians(head_pitch)
    yy = -b * math.sin(p) + u * math.cos(p)
    zz = a + b * math.cos(p) + u * math.sin(p)
    return s * math.cos(y) + zz * math.sin(y), yy, -s * math.sin(y) + zz * math.cos(y)


def lens_offset(cfg, pose):
    """Where the lens is at this pose, relative to the reference pose (head yaw 0, head pitch cam_pitch_deg):
    (dx right, dy up, dz ahead) in metres. Pan axis vertical; tilt axis `cam_pan_arm_cm` ahead of it (turning
    with the pan); lens `cam_lens_arm_cm` ahead of the tilt axis along the bracket's viewing direction,
    `cam_lens_up_cm` above it and `cam_lens_side_cm` to its right."""
    if not (_get(cfg, "cam_pan_arm_cm") or _get(cfg, "cam_lens_arm_cm") or _get(cfg, "cam_lens_up_cm")
            or _get(cfg, "cam_lens_side_cm")):
        return 0.0, 0.0, 0.0
    hy, hp = pose.bracket
    x, y, z = _lens_position(cfg, hy, hp)
    x0, y0, z0 = _lens_position(cfg, 0.0, float(cfg["cam_pitch_deg"]))
    return x - x0, y - y0, z - z0


def camera_for_pose(cfg, pose, width=640, height=480):
    """The CameraModel of a frame taken at this head pose (outputs in the car frame)."""
    dx, dy, dz = lens_offset(cfg, pose)
    return CameraModel(width=int(width), height=int(height), hfov_deg=float(cfg["cam_hfov_deg"]),
                       height_m=float(cfg["cam_height_cm"]) / 100.0 + dy, pitch_deg=float(pose.pitch_deg),
                       yaw_deg=float(pose.yaw_deg), lens_x_m=dx, lens_z_m=dz,
                       roll_deg=float(getattr(pose, "roll_deg", 0.0)))


def camera_at(cfg, pan, tilt, width=640, height=480):
    """CameraModel for the logical servo angles (the whole chain in one call)."""
    return camera_for_pose(cfg, servo_to_pose(cfg, pan, tilt), width, height)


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

"""Simulated car world: the WHOLE car software driving a simulated car (round 5, engineer [E]).

Why: until round 5 every closed-loop test drove a pilot directly (tests/sim_world.py run*), never the real CarCore
with its threads, timing, start assist, latency, head servos and recorder. The team reported that calibration,
tape detection and autopilot "do not work as intended" on the real car; integration bugs hide exactly there.
This module simulates what is OUTSIDE the Raspberry Pi, so everything inside it runs unchanged:

    CarCore._tick --hw.drive / steer / camera--> SimHardware --> SimCar (physics: motors, servos, head)
    SimCar.render (true camera on the true head) --> CameraSource(kind="sim") --> Vision thread --> CarCore

The world (all lengths in metres; X right, Z forward, heading psi clockwise from +Z, like tests/sim_world.py):
  * a kinematic bicycle: rear axle in the middle of the two driven rear wheels, steered front axle `wheelbase`
    ahead; the car frame's origin (the floor under the lens, car/geometry.py) is on the front axle;
  * the steering servo: the core's servo angle (SERVO1, 90 = straight, below 90 = right) -> wheel angle with the
    car's TRUE trim and lock (35 deg), slew-limited;
  * the two rear motors: commanded % -> wheel speed (`car_speed_mps` at 100 %) through a first-order lag; STATIC
    FRICTION: a car at rest only starts when a wheel gets at least `breakaway_pct` (30 %), and once rolling it keeps
    going down to `roll_pct` (18 %) - below that it stops. The core's start assist (car/drive.py) must kick it;
  * yaw from the steering geometry, plus a share of the rear wheels' speed difference beyond what the bend needs
    (`axle_yaw_share`, same idea as drive.vectored_yaw_gain);
  * the pan / tilt head follows the PHYSICAL servo angles it is sent, after `cam_servo_lag_s`, slew-limited; the
    camera is placed with the true head chain (car/camera_pose.py camera_for_pose: lens ~8 cm above the floor, a
    54 deg lens, 15 deg down at the line view tilt 120 - the real car's facts, round 5);
  * the picture: a grey-green glossy floor with a grain fixed in the world (the visual odometry can track it), a
    3 cm wrinkled silver tape drawn with crisp sub-pixel edges, walls with windows above the floor, soft reflections
    of the windows and the ceiling lights on the floor (they move with the camera, not with the floor), motion blur
    over the exposure time, sensor noise, and a camera delay: the frame is published `latency_s` after it was taken
    and stamped with the publication time, like the picamera2 backend does;
  * the ultrasonic sensor on the head: echoes from boxes on the track and from the floor where its beam meets it.

Tracks (`TRACKS`, Param `sim_track`): straight, s_curve, corner (r = 0.3 m), zigzag90 / zigzag120 (sharp
corners), holes (6, 12 and 16 cm missing), loop (closed circuit with a chicane).
Ground truth for tests and the console: `pose()`, `cross_track_m()`, `progress()`, `truth_dict()`.

Two ways to run it:
  * threads (server.py --sim): CameraSource(cfg, "sim") renders at `fps` in its own thread; the car's control
    loop and vision thread run as on the Pi. SimHardware forwards every command to the SimCar, which integrates
    its physics up to the time of each command or frame.
  * stepped (tests, tools): SimStepper drives CarCore._tick, the sensor and Vision.step in SIMULATED time, faster
    than real time and deterministic, with the same camera delay and vision processing time as on the Pi.
"""
import math
import threading
import time as _time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np

from .camera_pose import camera_for_pose, servo_to_pose
from .geometry import CameraModel
from .hardware import NullHardware

W, H = 640, 480
TRACKS = ("straight", "s_curve", "corner", "zigzag90", "zigzag120", "holes", "loop")
STEP_M = 0.01                 # track points every centimetre

# What the simulated car really is (the "truth"). The camera head keys use the same names and meaning as the
# car's settings (car/camera_pose.py) but describe the PHYSICAL servo angles the shield receives.
SIM_TRUTH = dict(
    # camera on its head (Freenove kit head; real-car facts of round 5: ~8 cm, ~54 deg, ~15 deg down at the line view)
    cam_height_cm=8.0, cam_hfov_deg=54.0, cam_pitch_deg=15.0, cam_calib_tilt=120.0, cam_tilt_gain=1.0,
    cam_calib_pan=90.0, cam_pan_gain=-1.0, cam_lens_arm_cm=2.0, cam_pan_arm_cm=0.0, cam_lens_up_cm=0.0,
    cam_lens_side_cm=0.0, cam_roll_deg=0.0, cam_mount_yaw_deg=0.0, cam_servo_lag_s=0.08, head_slew_deg_s=400.0,
    # chassis
    wheelbase_cm=17.0, track_width_cm=15.0, steer_lock_deg=35.0, steer_trim_deg=0.0, steer_slew_deg_s=300.0,
    car_speed_mps=0.5, breakaway_pct=30.0, roll_pct=18.0, motor_tau_s=0.12, axle_yaw_share=0.3,
    # camera
    fps=20.0, latency_s=0.05, exposure_ms=12.0, noise=3.0,
    # tape and floor
    tape_cm=3.0, gloss=0.5,            # gloss: strength of the floor reflections (1 = mirror-like satin floor)
    # distance sensor (on the head, tilts with the camera)
    sonic_height_cm=10.0,
)


# ---- tracks --------------------------------------------------------------------------------------------------
@dataclass
class Track:
    name: str
    pts: np.ndarray            # (N, 2) world points every STEP_M along the tape
    keep: np.ndarray           # (N,) True where there is tape (False = a hole)
    closed: bool
    start_s: float             # arc length where the car's origin (front axle) starts

    def __post_init__(self):
        self.s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.pts, axis=0).T))]

    @property
    def length(self):
        return float(self.s[-1])


class _Pen:
    """Draws a track: straight pieces, arcs and sharp turns, a point every STEP_M."""

    def __init__(self, x=0.0, z=-0.5, th=0.0):
        self.pts, self.x, self.z, self.th = [(x, z)], x, z, th

    def straight(self, length):
        for _ in range(int(round(length / STEP_M))):
            self.x += STEP_M * math.sin(self.th)
            self.z += STEP_M * math.cos(self.th)
            self.pts.append((self.x, self.z))
        return self

    def arc(self, radius, angle_deg):
        """Turn by angle_deg (+ = right) on a circle of this radius."""
        n = max(1, int(round(abs(math.radians(angle_deg)) * radius / STEP_M)))
        dth = math.radians(angle_deg) / n
        for _ in range(n):
            mid = self.th + dth / 2
            self.x += STEP_M * math.sin(mid)
            self.z += STEP_M * math.cos(mid)
            self.th += dth
            self.pts.append((self.x, self.z))
        return self

    def turn(self, angle_deg):
        self.th += math.radians(angle_deg)
        return self

    def array(self):
        return np.array(self.pts, float)


def build_track(name, length=None):
    """The world points of a named track (see TRACKS). `length` shortens / lengthens the main straight part
    (tests use short tracks). The tape starts 0.5 m behind the car's start so the car stands on it."""
    if name not in TRACKS:
        raise ValueError(f"unknown track {name!r}, choose one of {TRACKS}")
    keep, closed = None, False
    if name == "straight":
        pts = _Pen().straight(0.5 + (length or 4.0)).array()
    elif name == "s_curve":
        L = length or 5.0
        z = np.arange(-0.5, L + 1e-9, STEP_M)
        x = 0.20 * np.sin(2 * math.pi * np.clip(z, 0.0, None) / 1.6) * np.clip(z / 0.4, 0.0, 1.0)
        pts = np.stack([x, z], 1)
    elif name == "corner":
        pts = _Pen().straight(0.5 + (length or 1.2)).arc(0.30, 90.0).straight(1.2).array()
    elif name == "zigzag90":
        pts = _Pen().straight(0.5 + (length or 1.2)).turn(90.0).straight(0.8).turn(-90.0).straight(1.2).array()
    elif name == "zigzag120":
        pts = _Pen().straight(0.5 + (length or 1.2)).turn(120.0).straight(0.6).turn(-120.0).straight(1.2).array()
    elif name == "holes":
        L = length or 4.0
        pts = _Pen().straight(0.5 + L).array()
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))] - 0.5
        keep = np.ones(len(pts), bool)
        for a, b in ((0.25 * L, 0.25 * L + 0.06), (0.45 * L, 0.45 * L + 0.12), (0.65 * L, 0.65 * L + 0.16)):
            keep &= ~((s >= a) & (s <= b))
    else:  # loop: two straights, two half circles (clockwise), a chicane on the back straight
        straight_m, radius, chicane = (length or 1.2), 0.45, 0.12
        pts = [(0.0, z) for z in np.arange(0.0, straight_m / 2, STEP_M)]
        for a in np.arange(0.0, math.pi, STEP_M / radius):
            pts.append((radius * (1 - math.cos(a)), straight_m / 2 + radius * math.sin(a)))
        back0 = len(pts)
        pts += [(2 * radius, z) for z in np.arange(straight_m / 2, -straight_m / 2, -STEP_M)]
        back1 = len(pts)
        for a in np.arange(0.0, math.pi, STEP_M / radius):
            pts.append((radius * (1 + math.cos(a)), -straight_m / 2 - radius * math.sin(a)))
        pts += [(0.0, z) for z in np.arange(-straight_m / 2, 0.0, STEP_M)]
        pts = np.array(pts, float)
        zb = pts[back0:back1, 1]
        pts[back0:back1, 0] += chicane * np.sin(2 * math.pi * (zb - zb.min()) / max(np.ptp(zb), 1e-6))
        closed = True
    if keep is None:
        keep = np.ones(len(pts), bool)
    start = 0.0 if closed else 0.5
    return Track(name, pts, keep, closed, start)


def calibrated_settings(truth=None):
    """The car settings a successful Smart calibration would give on the simulated car: its true camera head
    (logical = physical servo angles, i.e. no *_reversed flag), marked calibrated and trusted."""
    from .calibration import BIT
    t = dict(SIM_TRUTH, **(truth or {}))
    keys = ("cam_height_cm", "cam_hfov_deg", "cam_pitch_deg", "cam_calib_tilt", "cam_tilt_gain", "cam_calib_pan",
            "cam_pan_gain", "cam_lens_arm_cm", "cam_pan_arm_cm", "cam_lens_up_cm", "cam_lens_side_cm", "cam_roll_deg",
            "cam_mount_yaw_deg", "cam_servo_lag_s", "wheelbase_cm", "track_width_cm", "car_speed_mps")
    out = {k: t[k] for k in keys}
    # the calibration times the picture's motion against the frames' time stamps, which are taken when a frame is
    # PUBLISHED (car/camera.py): the lag it measures includes the camera delay
    out["cam_servo_lag_s"] = round(t["cam_servo_lag_s"] + t["latency_s"], 3)
    out.update(tape_width_cm=t["tape_cm"], steer_max_deg=t["steer_lock_deg"], steer_trim=t["steer_trim_deg"],
               cam_calibrated=True, cam_calib_done=sum(BIT.values()), cam_calib_quality=85)
    return out


def apply_calibration(cfg, truth=None, auto_view=True):
    """Set the car's settings as a successful Smart calibration leaves them on the simulated car: the true geometry
    (calibrated_settings) and, as its last step does, the Auto view saved as the line view."""
    for k, v in calibrated_settings(truth).items():
        cfg.set(k, v)
    if auto_view and cfg["auto_view"]:
        from .viewpoint import apply_auto_view
        apply_auto_view(cfg)


def _smooth_noise(rng, n, corr):
    """1-D noise (std 1) correlated over `corr` samples."""
    x = rng.standard_normal(n + 4 * corr)
    k = np.exp(-0.5 * (np.arange(-2 * corr, 2 * corr + 1) / max(corr / 2, 0.5)) ** 2)
    y = np.convolve(x, k / k.sum(), "same")[2 * corr:2 * corr + n]
    return y / max(float(y.std()), 1e-6)


# ---- the world ------------------------------------------------------------------------------------------------
class SimCar:
    """The simulated car and its surroundings. Thread-safe: commands come from the control loop, frames are
    rendered by the camera thread (or the stepper), ground truth is read by tests and the console.

    clock: callable giving the current time (time.time in the console, the stepper's clock in tests)."""

    FLOOR = (96, 106, 92)          # grey-green glossy floor (BGR)
    TAPE = (170, 176, 174)         # silver duct tape: grey, a little warmer than the floor
    WALL = (176, 186, 192)
    CEILING = (200, 205, 208)
    PPM = 250                      # floor texture resolution (px per metre, 4 mm)

    def __init__(self, track="s_curve", truth=None, cfg=None, clock=None, seed=0, reflections=True, track_length=None):
        self.truth = dict(SIM_TRUTH, **(truth or {}))
        self.cfg = cfg                         # the car's settings: only the sim_* Params and the exposure mode
        self.clock = clock or _time.time
        self.seed = seed
        self.reflections = reflections
        self.track_length = track_length
        self._lock = threading.RLock()
        self.boxes = []                        # [(x0, x1, z0, z1, height, colour)] world, axis-aligned
        self.box_arrows = {}                   # [M] box -> "left" / "right": an arrow sign on the face the car sees
        self.min_clear_m = float("inf")
        self.cover_until = -1e18               # lens covered (the "lift the car / hide the line" test)
        self.frames = 0
        self.render_ms = 0.0
        self._cfg_seen = None
        self.load_track(track)

    # -- set-up ------------------------------------------------------------------------------------------------
    def load_track(self, name, length=None):
        """Build the track and its world (floor texture, room) and put the car at the start, at rest."""
        with self._lock:
            self.track = build_track(name, length if length is not None else self.track_length)
            self._build_world()
            self.reset()

    def reset(self, s=None, side_m=0.0, yaw_deg=0.0):
        """Car at rest at arc length s (default: the track's start), its axis along the tape, head where it was.
        [M] side_m / yaw_deg: the front axle this far to the RIGHT of the tape (m) and the car turned this much to
        the right of the tape's direction (the "join a line" tests start beside the tape)."""
        with self._lock:
            tr = self.track
            s = tr.start_s if s is None else s
            i = int(np.searchsorted(tr.s, s))
            i = min(max(i, 0), len(tr.pts) - 2)
            j = min(i + 3, len(tr.pts) - 1)
            psi0 = math.atan2(tr.pts[j, 0] - tr.pts[i, 0], tr.pts[j, 1] - tr.pts[i, 1])
            psi = psi0 + math.radians(yaw_deg)
            L = self.truth["wheelbase_cm"] / 100.0
            fx, fz = tr.pts[i, 0] + side_m * math.cos(psi0), tr.pts[i, 1] - side_m * math.sin(psi0)
            self.rx, self.rz, self.psi = fx - L * math.sin(psi), fz - L * math.cos(psi), psi
            self.min_clear_m = float("inf")     # [M] closest the car's body came to a box since the reset
            self.vl = self.vr = 0.0
            self.rolling = False
            self.delta = 0.0                    # front wheel angle, deg, + = right
            self.cmd = {"left": 0.0, "right": 0.0, "steer": 90.0}
            if not hasattr(self, "pan"):
                self.pan, self.tilt = 90.0, float(self.truth["cam_calib_tilt"])
            self._head_cmds = deque([(-1e18, self.pan, self.tilt)], maxlen=400)
            self.t = self.clock()
            self.hist = deque(maxlen=400)       # (t, rx, rz, psi, pan, tilt) every physics step
            self.hist.append((self.t, self.rx, self.rz, self.psi, self.pan, self.tilt))
            self._i_prog, self.travelled, self.laps = None, 0.0, 0
            self.odo_m = 0.0                    # distance driven (wheels, absolute)
            self.max_err = 0.0

    def _build_world(self):
        rng = np.random.default_rng(self.seed)
        tr = self.track
        lo, hi = tr.pts.min(0), tr.pts.max(0)
        # the room: at least 1.2 m of floor around the track, the far wall 1.5 m beyond its far end
        self.room = (float(lo[0]) - 1.4, float(hi[0]) + 1.4, float(lo[1]) - 1.2, float(hi[1]) + 1.6)
        x0, x1, z0, z1 = self.room
        w, h = int((x1 - x0) * self.PPM), int((z1 - z0) * self.PPM)
        tex = np.empty((h, w, 3), np.float32)
        tex[:] = self.FLOOR
        grain = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.0)
        tex += (7.0 / max(float(grain.std()), 1e-6)) * grain[..., None]
        light = cv2.resize(rng.standard_normal((6, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tex += 6.0 * light[..., None]           # slow brightness changes across the room
        self.texture = np.clip(tex, 0, 255).astype(np.uint8)
        # tape: per-point brightness (wrinkles, fixed in the world) and occasional dark creases
        n = len(tr.pts)
        # (the real tape, tests/data/real/screenshots: matte light grey, quite even, faint creases of both signs)
        self.tape_shade = 7.0 * _smooth_noise(rng, n, 5) + 2.0 * rng.standard_normal(n)
        crease = rng.random(n) < 0.04
        self.tape_shade[crease] += rng.choice([-14.0, 12.0], int(crease.sum()))
        # what is reflected by the glossy floor: ceiling light tubes and the windows of the far / right walls
        lights = []
        for x in np.arange(x0 + 0.8, x1 - 0.4, 1.6):
            for z in np.arange(z0 + 0.8, z1 - 0.4, 1.8):
                lights.append(np.array([(x - 0.6, 2.6, z - 0.1), (x + 0.6, 2.6, z - 0.1),
                                        (x + 0.6, 2.6, z + 0.1), (x - 0.6, 2.6, z + 0.1)]))
        self.lights = lights
        cx = 0.5 * (x0 + x1)
        # one window in the far wall, left of the track's axis (two windows framing the tape straight ahead hide it
        # completely in their reflections: see the round-5 report), one in the right wall
        self.windows = [np.array([(cx - 1.5, 0.7, z1), (cx - 0.5, 0.7, z1), (cx - 0.5, 1.9, z1), (cx - 1.5, 1.9, z1)])]
        self.windows.append(np.array([(x1, 0.7, z0 + 1.0), (x1, 0.7, z0 + 2.2), (x1, 1.9, z0 + 2.2), (x1, 1.9, z0 + 1.0)]))
        self._noise = [rng.normal(0.0, 1.0, (H, W, 1)).astype(np.float32) for _ in range(6)]

    def _watch_cfg(self):
        """The sim_* Params (console): another track, reflections, a box ahead."""
        cfg = self.cfg
        if cfg is None:
            return
        try:
            want = (cfg["sim_track"], bool(cfg["sim_reflections"]), int(cfg["sim_obstacle_cm"]),
                    str(cfg["sim_obstacle_arrow"]), int(cfg["sim_start_side_cm"]), int(cfg["sim_start_yaw_deg"]))
        except KeyError:
            return
        if want == self._cfg_seen:
            return
        old, self._cfg_seen = self._cfg_seen, want
        moved = False
        if old is None or old[0] != want[0]:
            if old is not None or want[0] != self.track.name:
                self.load_track(want[0])
                moved = True
        self.reflections = want[1]
        # [M] start beside the tape / turned away from it (the "join a line" mode)
        if (old is None and want[4:6] != (0, 0)) or (old is not None and (old[4:6] != want[4:6] or
                                                                           (moved and want[4:6] != (0, 0)))):
            self.reset(side_m=want[4] / 100.0, yaw_deg=want[5])
        if (old is None and want[2] > 0) or (old is not None and old[2:4] != want[2:4]):
            self.clear_boxes()                 # (boxes placed by a test stay until the Param changes)
            if want[2] > 0:
                self.place_box(want[2] / 100.0, arrow=None if want[3] == "none" else want[3])

    # -- obstacles and tricks for tests ------------------------------------------------------------------------
    def place_box(self, ahead_m, w=0.20, d=0.15, height=0.15, colour=(70, 120, 175), arrow=None, side_m=0.0):
        """A cardboard box standing on the tape `ahead_m` in front of the car's front axle (along the track).
        [M] arrow: "left" / "right" = a white sign with a black block arrow on the face the car sees (which side
        to pass on); side_m: the box this far to the right of the tape (0 = on it)."""
        with self._lock:
            s = self.progress()[0] + ahead_m
            tr = self.track
            i = int(np.clip(np.searchsorted(tr.s, s % tr.length if tr.closed else s), 0, len(tr.pts) - 1))
            x, z = tr.pts[i]
            x += side_m
            box = (x - w / 2, x + w / 2, z - d / 2, z + d / 2, height, colour)
            self.boxes.append(box)
            if arrow in ("left", "right"):
                self.box_arrows[box] = arrow
            return box

    def clear_boxes(self):
        with self._lock:
            self.boxes = []
            self.box_arrows = {}

    # [M] the car's body against the boxes (ground truth for the "go around the obstacle" tests)
    BODY_HALF_W, BODY_REAR, BODY_FRONT = 0.095, 0.04, 0.05     # half width; behind the rear axle; ahead of the front axle

    def body_clearance_m(self):
        """Smallest distance (m) between the car's body outline and any box (0 = touching), inf without boxes."""
        if not self.boxes:
            return float("inf")
        L = self.truth["wheelbase_cm"] / 100.0
        along = np.linspace(-self.BODY_REAR, L + self.BODY_FRONT, 14)
        across = np.linspace(-self.BODY_HALF_W, self.BODY_HALF_W, 9)
        a = np.concatenate([along, along, np.full(9, along[0]), np.full(9, along[-1])])
        c = np.concatenate([np.full(14, across[0]), np.full(14, across[-1]), across, across])
        sn, cs = math.sin(self.psi), math.cos(self.psi)
        px, pz = self.rx + a * sn + c * cs, self.rz + a * cs - c * sn
        best = float("inf")
        for x0, x1, z0, z1, _, _ in self.boxes:
            dx = np.maximum(np.maximum(x0 - px, px - x1), 0.0)
            dz = np.maximum(np.maximum(z0 - pz, pz - z1), 0.0)
            best = min(best, float(np.hypot(dx, dz).min()))
            # a box corner inside the body
            for bx, bz in ((x0, z0), (x0, z1), (x1, z0), (x1, z1)):
                u = (bx - self.rx) * sn + (bz - self.rz) * cs
                w = (bx - self.rx) * cs - (bz - self.rz) * sn
                if -self.BODY_REAR <= u <= L + self.BODY_FRONT and abs(w) <= self.BODY_HALF_W:
                    best = 0.0
        return best

    def cover(self, seconds):
        """The lens is covered for this long (frames are dark): the line disappears."""
        self.cover_until = self.clock() + seconds

    # -- commands (SimHardware) ----------------------------------------------------------------------------------
    def command(self, now=None, **kw):
        """left / right (wheel %, physical), steer (servo deg), pan / tilt (servo deg). Physics first runs up to
        `now` with the previous commands (zero-order hold, as the motor driver does)."""
        with self._lock:
            self.advance(self.clock() if now is None else now)
            for k in ("left", "right", "steer"):
                if k in kw:
                    self.cmd[k] = float(kw[k])
            if "pan" in kw or "tilt" in kw:
                last = self._head_cmds[-1]
                pan = float(kw.get("pan", last[1]))
                tilt = float(kw.get("tilt", last[2]))
                if (pan, tilt) != last[1:]:
                    self._head_cmds.append((self.t, pan, tilt))

    # -- physics -----------------------------------------------------------------------------------------------
    def advance(self, now):
        """Integrate the car up to time `now` (steps of at most 5 ms)."""
        with self._lock:
            self._watch_cfg()
            if now <= self.t:
                return
            if now - self.t > 2.0:                 # paused for long (debugger, a stalled thread): no catch-up
                self.t = now - 2.0
            while self.t < now - 1e-9:
                h = min(0.005, now - self.t)
                self._substep(h)
                self.t += h
                self.hist.append((self.t, self.rx, self.rz, self.psi, self.pan, self.tilt))
            self._update_progress()
            if self.boxes:
                self.min_clear_m = min(self.min_clear_m, self.body_clearance_m())

    def _head_cmd_at(self, t):
        cmds = self._head_cmds
        for k in range(len(cmds) - 1, -1, -1):
            if cmds[k][0] <= t:
                return cmds[k][1], cmds[k][2]
        return cmds[0][1], cmds[0][2]

    def _substep(self, h):
        tr = self.truth
        # head: the servo reaches the command after the lag, at its own slew rate
        pan_t, tilt_t = self._head_cmd_at(self.t - tr["cam_servo_lag_s"])
        step = tr["head_slew_deg_s"] * h
        self.pan += max(-step, min(step, pan_t - self.pan))
        self.tilt += max(-step, min(step, tilt_t - self.tilt))
        # steering servo -> front wheel angle (+ right); below 90 deg = right (Freenove convention)
        lock = tr["steer_lock_deg"]
        want = max(-lock, min(lock, 90.0 + tr["steer_trim_deg"] - self.cmd["steer"]))
        step = tr["steer_slew_deg_s"] * h
        self.delta += max(-step, min(step, want - self.delta))
        # rear motors with static friction
        cl, cr = self.cmd["left"], self.cmd["right"]
        if not self.rolling and max(abs(cl), abs(cr)) >= tr["breakaway_pct"]:
            self.rolling = True
        vmax = tr["car_speed_mps"]
        if self.rolling:
            a = 1.0 - math.exp(-h / tr["motor_tau_s"])
            tl = cl / 100.0 * vmax if abs(cl) >= tr["roll_pct"] else 0.0
            tr_ = cr / 100.0 * vmax if abs(cr) >= tr["roll_pct"] else 0.0
            self.vl += a * (tl - self.vl)
            self.vr += a * (tr_ - self.vr)
            if tl == 0.0 and tr_ == 0.0 and abs(self.vl) < 0.01 and abs(self.vr) < 0.01:
                self.rolling, self.vl, self.vr = False, 0.0, 0.0
        else:
            self.vl = self.vr = 0.0
        # kinematic bicycle about the rear axle, plus the share of an over-driven wheel difference
        L, track = tr["wheelbase_cm"] / 100.0, tr["track_width_cm"] / 100.0
        v = 0.5 * (self.vl + self.vr)
        w_geom = v * math.tan(math.radians(self.delta)) / L
        w_diff = (self.vl - self.vr) / track
        omega = w_geom + tr["axle_yaw_share"] * (w_diff - w_geom)
        mid = self.psi + 0.5 * omega * h
        self.rx += v * math.sin(mid) * h
        self.rz += v * math.cos(mid) * h
        self.psi += omega * h
        self.odo_m += abs(v) * h

    # -- ground truth ------------------------------------------------------------------------------------------
    def speed_mps(self):
        return 0.5 * (self.vl + self.vr)

    def pose(self):
        """(x, z, heading) of the car frame's origin: the front axle, on the floor under the lens."""
        L = self.truth["wheelbase_cm"] / 100.0
        return self.rx + L * math.sin(self.psi), self.rz + L * math.cos(self.psi), self.psi

    def _nearest(self, x, z, window=None):
        P = self.track.pts
        idx = np.arange(len(P)) if window is None else window
        d = np.hypot(P[idx, 0] - x, P[idx, 1] - z)
        return int(idx[int(np.argmin(d))])

    def cross_track_m(self, point="front"):
        """Signed distance of the car (front axle, or "rear" axle) to the tape's centre line (+ = car on the right)."""
        if point == "rear":
            x, z = self.rx, self.rz
        else:
            x, z, _ = self.pose()
        P = self.track.pts
        i = self._nearest(x, z, self._window())
        j = min(i + 1, len(P) - 1)
        i = j - 1
        tx, tz = P[j] - P[i]
        n = math.hypot(tx, tz) or 1.0
        return float(((x - P[i, 0]) * tz - (z - P[i, 1]) * tx) / n)

    def _window(self):
        P, i = self.track.pts, self._i_prog
        if i is None:
            return None
        if self.track.closed:
            return (i + np.arange(-30, 60)) % len(P)
        return np.arange(max(i - 30, 0), min(i + 60, len(P)))

    def _update_progress(self):
        tr = self.track
        x, z, _ = self.pose()
        if self._i_prog is None:
            self._i_prog = self._nearest(x, z)
            return
        j = self._nearest(x, z, self._window())
        ds = tr.s[j] - tr.s[self._i_prog]
        if tr.closed and abs(ds) > tr.length / 2:
            ds -= math.copysign(tr.length, ds)
        self.travelled += ds
        self._i_prog = j
        self.laps = int(self.travelled // tr.length) if tr.closed else 0
        self.max_err = max(self.max_err, abs(self.cross_track_m()))

    def progress(self):
        """(arc length of the point of the tape nearest the front axle, track length)."""
        x, z, _ = self.pose()
        i = self._i_prog if self._i_prog is not None else self._nearest(x, z)
        return float(self.track.s[i]), self.track.length

    def remaining_m(self):
        """Tape left ahead of the front axle (open tracks), inf on a loop."""
        if self.track.closed:
            return float("inf")
        s, total = self.progress()
        return total - s

    def truth_dict(self):
        x, z, psi = self.pose()
        s, total = self.progress()
        return {"track": self.track.name, "x": round(x, 3), "z": round(z, 3), "heading_deg": round(math.degrees(psi), 1),
                "speed_mps": round(self.speed_mps(), 3), "cross_track_cm": round(100 * self.cross_track_m(), 1),
                "s_m": round(s, 2), "length_m": round(total, 2), "travelled_m": round(self.travelled, 2),
                "laps": self.laps, "rolling": self.rolling, "wheel_deg": round(self.delta, 1),
                "head": [round(self.pan, 1), round(self.tilt, 1)], "max_err_cm": round(100 * self.max_err, 1)}

    # -- sensors -------------------------------------------------------------------------------------------------
    def _state_at(self, t):
        """(rx, rz, psi, pan, tilt) at time t, interpolated in the physics history."""
        hist = self.hist
        if not hist or t >= hist[-1][0]:
            return hist[-1][1:] if hist else (self.rx, self.rz, self.psi, self.pan, self.tilt)
        if t <= hist[0][0]:
            return hist[0][1:]
        lo, hi = 0, len(hist) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hist[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        a, b = hist[lo], hist[hi]
        f = (t - a[0]) / max(b[0] - a[0], 1e-9)
        return tuple(a[k] + f * (b[k] - a[k]) for k in range(1, 6))

    def camera_at(self, t=None):
        """The TRUE camera (CameraModel in world coordinates) at time t."""
        with self._lock:
            rx, rz, psi, pan, tilt = self._state_at(self.t if t is None else t)
        return self._world_camera(rx, rz, psi, pan, tilt)

    def _world_camera(self, rx, rz, psi, pan, tilt):
        tr = self.truth
        pose = servo_to_pose(tr, pan, tilt)
        cam = camera_for_pose(tr, pose, W, H)         # car frame: lens offsets, height, yaw, pitch, roll
        L = tr["wheelbase_cm"] / 100.0
        ox, oz = rx + L * math.sin(psi), rz + L * math.cos(psi)
        c, s = math.cos(psi), math.sin(psi)
        wx = ox + cam.lens_x_m * c + cam.lens_z_m * s
        wz = oz - cam.lens_x_m * s + cam.lens_z_m * c
        return CameraModel(width=W, height=H, hfov_deg=cam.hfov_deg, height_m=cam.height_m, pitch_deg=cam.pitch_deg,
                           yaw_deg=cam.yaw_deg + math.degrees(psi), x_m=wx, z_m=wz, roll_deg=cam.roll_deg)

    def sonic_cm(self, now=None):
        """Ultrasonic echo (cm) or None: the nearest box or the floor inside the beam (sensor on the head)."""
        with self._lock:
            if now is not None:
                self.advance(now)
            tr = self.truth
            rx, rz, psi, pan, tilt = self.rx, self.rz, self.psi, self.pan, self.tilt
            pose = servo_to_pose(tr, pan, tilt)
            L = tr["wheelbase_cm"] / 100.0
            o = np.array([rx + L * math.sin(psi), tr["sonic_height_cm"] / 100.0, rz + L * math.cos(psi)])
            best = None
            for dyaw, dpitch in ((0, 0), (-6, 0), (6, 0), (0, -6), (0, 6)):
                yaw = math.radians(math.degrees(psi) + pose.yaw_deg + dyaw)
                pitch = math.radians(pose.pitch_deg + dpitch)
                d = np.array([math.cos(pitch) * math.sin(yaw), -math.sin(pitch), math.cos(pitch) * math.cos(yaw)])
                hit = None
                if d[1] < -1e-6:
                    hit = o[1] / -d[1]                     # the floor
                for x0, x1, z0, z1, hb, _ in self.boxes:
                    t = _ray_box(o, d, (x0, 0.0, z0), (x1, hb, z1))
                    if t is not None and (hit is None or t < hit):
                        hit = t
                if hit is not None and hit <= 3.0 and (best is None or hit < best):
                    best = hit
            return None if best is None else round(best * 100.0, 1)

    # -- rendering -----------------------------------------------------------------------------------------------
    def exposure_s(self):
        """Exposure time: the camera's automatic exposure indoors, or the console's exposure mode (car/camera.py)."""
        mode = self.cfg["cam_exposure"] if self.cfg is not None else "normal"
        if mode == "sport":
            return float(self.cfg["cam_exposure_max_ms"]) / 1000.0
        if mode == "short":
            return 0.5 * self.truth["exposure_ms"] / 1000.0
        return self.truth["exposure_ms"] / 1000.0

    def render(self, t=None):
        """The camera picture taken at time t (end of the exposure): BGR uint8, 640 x 480."""
        t0 = _time.perf_counter()
        with self._lock:
            t = self.t if t is None else t
            self.advance(t)
            exp = self.exposure_s()
            mid = self._state_at(t - 0.5 * exp)
            cam = self._world_camera(*mid)
            covered = t < self.cover_until
            if covered:
                img = np.full((H, W, 3), 12, np.uint8)
            else:
                img = self._draw(cam)
                img = self._motion_blur(img, cam, [self._world_camera(*self._state_at(t - f * exp)) for f in (1.0, 0.0)])
            gain = math.sqrt(max(self.truth["exposure_ms"] / 1000.0 / max(exp, 1e-4), 1.0))
            sigma = self.truth["noise"] * gain
            noise = self._noise[self.frames % len(self._noise)]
            img = np.clip(img.astype(np.float32) * (1.0 if covered else min(1.0, exp / (self.truth["exposure_ms"] / 1000.0)) ** 0.25)
                          + sigma * noise, 0, 255).astype(np.uint8)
            self.frames += 1
        self.render_ms = 0.9 * self.render_ms + 0.1 * (_time.perf_counter() - t0) * 1000.0 if self.frames > 1 else \
            (_time.perf_counter() - t0) * 1000.0
        return img

    def _floor_matrix(self, cam):
        """Floor texture pixel -> image pixel (homogeneous 3x3)."""
        x0, _, _, z1 = self.room
        A = np.array([[1.0 / self.PPM, 0.0, x0 - cam.x_m], [0.0, -1.0 / self.PPM, z1 - cam.z_m], [0.0, 0.0, 1.0]])
        return cam.ground_homography() @ A

    def _draw(self, cam):
        img = cv2.warpPerspective(self.texture, self._floor_matrix(cam), (W, H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=self.FLOOR)
        floor = self._room_layer(cam, img)
        self._draw_tape(cam, img)
        if self.reflections and self.truth["gloss"] > 0:      # (the silver tape is shiny too: it reflects as well)
            self._reflections(cam, img, floor)
        for box in sorted(self.boxes, key=lambda b: -math.hypot(0.5 * (b[0] + b[1]) - cam.x_m, 0.5 * (b[2] + b[3]) - cam.z_m)):
            self._draw_box(cam, img, box)
        return img

    def _room_layer(self, cam, img):
        """Walls, windows and ceiling where the picture does not see the floor of the room (computed on a 4x
        smaller grid). Returns the floor mask (full size, bool)."""
        q = 4
        us, vs = np.meshgrid(np.arange(W // q) * q + q / 2, np.arange(H // q) * q + q / 2)
        d = cam.ray(us, vs)
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        d = d / n
        C = cam.C()
        x0, x1, z0, z1 = self.room
        with np.errstate(divide="ignore", invalid="ignore"):
            t_floor = np.where(d[..., 1] < -1e-6, -C[1] / d[..., 1], np.inf)
            fx, fz = C[0] + t_floor * d[..., 0], C[2] + t_floor * d[..., 2]
            on_floor = np.isfinite(t_floor) & (fx > x0) & (fx < x1) & (fz > z0) & (fz < z1)
            if not self.reflections:
                on_floor = np.isfinite(t_floor)            # an endless matte floor
                mask = cv2.resize(on_floor.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                img[~mask] = self.WALL
                return mask
            ts = []
            for axis, lim in ((0, x0), (0, x1), (2, z0), (2, z1)):
                ts.append(np.where(np.abs(d[..., axis]) > 1e-9, (lim - C[axis]) / d[..., axis], np.inf))
            ts = np.stack(ts, -1)
            ts[ts <= 0] = np.inf
            t_wall = ts.min(-1)
            y = C[1] + t_wall * d[..., 1]
            hx, hz = C[0] + t_wall * d[..., 0], C[2] + t_wall * d[..., 2]
        wall = np.empty(d.shape[:2] + (3,), np.float32)
        wall[:] = self.WALL
        wall[y > 2.7] = self.CEILING
        for win in self.windows:
            xs, zs, ys = win[:, 0], win[:, 2], win[:, 1]
            inside = (y > ys.min()) & (y < ys.max()) & (hx >= xs.min() - 1e-3) & (hx <= xs.max() + 1e-3) \
                & (hz >= zs.min() - 1e-3) & (hz <= zs.max() + 1e-3)
            wall[inside] = (250, 250, 248)
        skirting = (y < 0.06) & (y > 0.0)
        wall[skirting] = (215, 220, 222)
        mask_small = on_floor.astype(np.uint8)
        mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        wall_full = cv2.resize(wall.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        img[~mask] = wall_full[~mask]
        return mask

    def _reflections(self, cam, img, floor):
        """Soft mirror images of the ceiling lights and windows on the glossy floor (they move with the camera)."""
        h2, w2 = H // 2, W // 2
        layer = np.zeros((h2, w2), np.float32)
        half = cam.for_size(w2, h2)
        for quads, level in ((self.lights, 150.0), (self.windows, 170.0)):
            for q in quads:
                P = q * np.array([1.0, -1.0, 1.0])            # mirrored below the floor
                uv, depth = half.project(P)
                if (depth <= 0.05).any():
                    continue
                cv2.fillConvexPoly(layer, np.clip(uv, -4000, 4000).astype(np.int32), level)
        if not layer.any():
            return
        # (glossy floor: the mirror images are only a little soft - the real recordings measure no blur at rest)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.5) * float(self.truth["gloss"])
        layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_LINEAR)
        add = layer[..., None] * floor[..., None]
        base = img.astype(np.float32)
        img[:] = np.clip(base + add * (255.0 - base) / 255.0 * 1.2, 0, 255).astype(np.uint8)

    def _draw_tape(self, cam, img):
        tr = self.track
        P, keep = tr.pts, tr.keep
        near = np.hypot(P[:, 0] - cam.x_m, P[:, 1] - cam.z_m) < 3.0
        if near.sum() < 2:
            return
        half = self.truth["tape_cm"] / 200.0
        seg = np.diff(P, axis=0)
        n = np.hypot(*seg.T)
        tng = seg / np.maximum(n, 1e-9)[:, None]
        nrm = np.stack([tng[:, 1], -tng[:, 0]], 1) * half
        a, b = P[:-1], P[1:]
        ok = near[:-1] & near[1:] & keep[:-1] & keep[1:]
        idx = np.nonzero(ok)[0]
        if not len(idx):
            return
        quads = np.stack([a[idx] - nrm[idx], b[idx] - nrm[idx], b[idx] + nrm[idx], a[idx] + nrm[idx]], 1)
        flat = quads.reshape(-1, 2)
        P3 = np.stack([flat[:, 0], np.zeros(len(flat)), flat[:, 1]], 1)
        uv, depth = cam.project(P3)
        uv, depth = uv.reshape(-1, 4, 2), depth.reshape(-1, 4)
        vis = (depth > 0.03).all(1) & (np.abs(uv) < 6000).all((1, 2))
        base = np.array(self.TAPE, np.float32)
        for k in np.nonzero(vis)[0]:
            col = tuple(int(c) for c in np.clip(base + self.tape_shade[idx[k]], 0, 255))
            cv2.fillConvexPoly(img, np.round(uv[k] * 16).astype(np.int32), col, cv2.LINE_AA, shift=4)
        # sharp corners: a round joint so the band keeps its width
        turn = np.abs(np.arctan2(tng[1:, 0] * tng[:-1, 1] - tng[1:, 1] * tng[:-1, 0], (tng[1:] * tng[:-1]).sum(1)))
        ang = np.linspace(0, 2 * math.pi, 13)[:-1]
        for k in np.nonzero((turn > math.radians(5)) & keep[1:-1] & near[1:-1])[0] + 1:
            ring = P[k] + half * np.stack([np.cos(ang), np.sin(ang)], 1)
            uv_r, d_r = cam.project(np.stack([ring[:, 0], np.zeros(len(ring)), ring[:, 1]], 1))
            if (d_r > 0.03).all():
                col = tuple(int(c) for c in np.clip(base + self.tape_shade[k], 0, 255))
                cv2.fillConvexPoly(img, np.round(np.clip(uv_r, -6000, 6000) * 16).astype(np.int32), col, cv2.LINE_AA, shift=4)

    def _draw_box(self, cam, img, box):
        x0, x1, z0, z1, hb, colour = box
        corners = {(i, j, k): ((x0, x1)[i], hb if k else 0.0, (z0, z1)[j]) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        faces = [((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), 1.0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1), 0.95),
                 ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), 1.15), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), 0.85),
                 ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1), 0.85)]
        C = cam.C()
        order = []
        for *ids, shade in faces:
            Q = np.array([corners[i] for i in ids])
            order.append((-float(np.linalg.norm(Q.mean(0) - C)), Q, shade))
        for _, Q, shade in sorted(order, key=lambda o: o[0]):
            uv, depth = cam.project(Q)
            if (depth <= 0.02).any():
                continue
            col = tuple(int(min(255, c * shade)) for c in colour)
            cv2.fillConvexPoly(img, np.clip(uv, -5000, 5000).astype(np.int32), col)
        arrow = self.box_arrows.get(box)
        if arrow:
            self._draw_arrow_sign(cam, img, box, arrow)

    ARROW_CM = [(-5.0, -1.2), (0.5, -1.2), (0.5, -3.0), (5.0, 0.0), (0.5, 3.0), (0.5, 1.2), (-5.0, 1.2)]   # points right

    def _draw_arrow_sign(self, cam, img, box, arrow):
        """[M] A white 13 x 9 cm sheet with a black block arrow (10 cm long) on the vertical face nearest the camera;
        "left" / "right" as the viewer facing that face sees it."""
        x0, x1, z0, z1, hb, _ = box
        C = cam.C()
        cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        faces = [((cx, z0), (0.0, -1.0)), ((cx, z1), (0.0, 1.0)), ((x0, cz), (-1.0, 0.0)), ((x1, cz), (1.0, 0.0))]
        seen = [(math.hypot(fx - C[0], fz - C[2]), (fx, fz), n) for (fx, fz), n in faces
                if (C[0] - fx) * n[0] + (C[2] - fz) * n[1] > 0.0]
        if not seen:
            return
        _, (fx, fz), n = min(seen, key=lambda f: f[0])
        right = (-n[1], n[0])                     # the viewer's right along the face
        y_mid = min(0.55 * hb, hb - 0.05)
        flip = -1.0 if arrow == "left" else 1.0

        def poly(pts_cm):
            Q = np.array([(fx + 0.001 * n[0] + right[0] * u / 100.0, y_mid + v / 100.0,
                           fz + 0.001 * n[1] + right[1] * u / 100.0) for u, v in pts_cm])
            uv, depth = cam.project(Q)
            return None if (depth <= 0.02).any() else np.clip(uv, -5000, 5000).astype(np.int32)
        sheet = poly([(-6.5, -4.5), (6.5, -4.5), (6.5, 4.5), (-6.5, 4.5)])
        shape = poly([(flip * u, v) for u, v in self.ARROW_CM])
        if sheet is None or shape is None:
            return
        cv2.fillConvexPoly(img, sheet, (236, 238, 238))
        cv2.fillPoly(img, [shape], (28, 28, 30))

    def _motion_blur(self, img, cam_mid, cams):
        """Average of the picture moved like the floor between the start and the end of the exposure."""
        G_mid = cam_mid.ground_homography()
        try:
            inv = np.linalg.inv(G_mid)
        except np.linalg.LinAlgError:
            return img
        # mid image -> floor (relative to the mid camera) -> floor relative to camera k -> image of camera k
        Hs = [cam.ground_homography() @ np.array([[1, 0, cam_mid.x_m - cam.x_m], [0, 1, cam_mid.z_m - cam.z_m],
                                                   [0, 0, 1]]) @ inv for cam in cams]
        # how far the bottom-middle pixel moves during the exposure
        p = np.array([W / 2, H - 1, 1.0])
        q = [Hk @ p for Hk in Hs]
        if any(abs(v[2]) < 1e-9 for v in q):
            return img
        move = math.hypot(*(q[0][:2] / q[0][2] - q[1][:2] / q[1][2]))
        n = int(min(5, math.ceil(move / 1.5)))
        if n <= 1:
            return img
        acc = np.zeros(img.shape, np.float32)
        for k in range(n):
            f = k / (n - 1)
            Hk = (1 - f) * Hs[0] / Hs[0][2, 2] + f * Hs[1] / Hs[1][2, 2]
            acc += cv2.warpPerspective(img, Hk, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return (acc / n).astype(np.uint8)


def _ray_box(o, d, lo, hi):
    """Distance along the ray o + t d (t > 0) to an axis-aligned box, or None."""
    t0, t1 = 0.0, float("inf")
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if o[k] < lo[k] or o[k] > hi[k]:
                return None
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return None
    return t0 if t0 > 0 else None


# ---- hardware and camera glue ----------------------------------------------------------------------------------
class SimHardware(NullHardware):
    """NullHardware whose motor, steering and head commands drive a SimCar, and whose distance sensor reads it.
    Everything is still remembered in `state` (as NullHardware) for tests."""

    def __init__(self, sim=None):
        super().__init__()
        self.sim = sim

    def attach(self, sim):
        self.sim = sim
        return self

    def steer(self, angle_deg):
        super().steer(angle_deg)
        if self.sim is not None:
            self.sim.command(steer=angle_deg)

    def camera(self, pan_deg, tilt_deg):
        super().camera(pan_deg, tilt_deg)
        if self.sim is not None:
            self.sim.command(pan=pan_deg, tilt=tilt_deg)

    def drive(self, left_pct, right_pct):
        super().drive(left_pct, right_pct)
        if self.sim is not None:
            self.sim.command(left=left_pct, right=right_pct)

    def stop(self):
        super().stop()
        if self.sim is not None:
            self.sim.command(left=0.0, right=0.0)

    def sonic_cm(self):
        if "sonic_cm" in self.state:               # a test forces a reading
            return self.state["sonic_cm"]
        return None if self.sim is None else self.sim.sonic_cm()


def sim_camera_info(sim):
    """What CameraSource.info says on the simulated car (like picamera2's: the field of view of the picture)."""
    return {"model": "sim", "sensor_mode": [W, H], "full_fov_mode": [W, H], "pixel_array": [W, H],
            "hfov_deg": float(sim.truth["cam_hfov_deg"]), "crop_fraction": 1.0}


def run_camera(source, sim):
    """CameraSource backend "sim" (its thread): renders at the simulated camera's frame rate, publishes each frame
    `latency_s` after it was taken (stamped at publication, as the picamera2 backend does)."""
    source.backend = "sim"
    source.error = ""
    source.info = sim_camera_info(sim)
    period = 1.0 / max(float(sim.truth["fps"]), 1.0)
    nxt = _time.time()
    while not source._halt.is_set():
        t_cap = _time.time()
        frame = sim.render(t_cap)
        wait = t_cap + float(sim.truth["latency_s"]) - _time.time()
        if wait > 0 and source._halt.wait(wait):
            return
        source._publish(frame, {"exposure_us": int(sim.exposure_s() * 1e6), "sim": sim.truth_dict()})
        nxt += period
        delay = nxt - _time.time()
        if delay < -period:                          # rendering too slow: do not try to catch up
            nxt, delay = _time.time(), 0.0
        if delay > 0 and source._halt.wait(delay):
            return


def make_sim_core(config_path, track=None, truth=None, seed=0, sessions_root=None):
    """A CarCore on the simulated car: SimHardware + the "sim" camera, wired together. `track` overrides the
    Param sim_track. Not started (core.start() runs the threads; SimStepper steps it instead)."""
    from .core import CarCore
    hw = SimHardware()
    core = CarCore(config_path, hw, "sim")
    if track is not None:
        core.cfg.set("sim_track", track)
    sim = core.camera.sim
    if truth:
        sim.truth.update(truth)
    sim.seed = seed
    sim.load_track(core.cfg["sim_track"])
    hw.attach(sim)
    core.camera.info = sim_camera_info(sim)
    if sessions_root:
        core.sessions.root = sessions_root
    return core


# ---- deterministic stepping (tests, tools) ---------------------------------------------------------------------
class SimClock:
    def __init__(self, t0):
        self.t = float(t0)

    def __call__(self):
        return self.t


class _TimeShim:
    """Stands in for the `time` module inside car.core while stepping: time() is the simulated clock."""

    def __init__(self, clock):
        self._clock = clock

    def time(self):
        return self._clock.t

    def __getattr__(self, name):
        return getattr(_time, name)


@contextmanager
def simulated_time(clock):
    """car.core reads time.time() in a few places (manual commands, start assist, sessions): give it the clock."""
    from . import core as core_mod
    old = core_mod.time
    core_mod.time = _TimeShim(clock)
    try:
        yield
    finally:
        core_mod.time = old


class SimStepper:
    """Runs a CarCore built by make_sim_core in simulated time, without its threads, faster than real time:

        every tick (20 ms): physics up to now, the console's heartbeat, the distance sensor (every 65 ms), camera
        frames (taken every frame_dt, published latency_s later), the vision step (one frame at a time, busy for
        proc_s = the Pi's processing time; frames arriving meanwhile are dropped except the newest, like the real
        thread), then core._tick.
    Records a trace (t, mode, state, commanded and true speed, cross-track, progress, ...) and the CPU time of the
    real tick and vision step (`cpu`)."""

    def __init__(self, core, frame_dt=None, proc_s=0.06, tick_s=0.02, t0=None):
        self.core, self.sim = core, core.camera.sim
        self.clock = SimClock(_time.time() if t0 is None else t0)
        self.sim.clock = self.clock
        self.sim.reset()
        self.frame_dt = frame_dt or 1.0 / float(self.sim.truth["fps"])
        self.proc_s, self.tick_s = proc_s, tick_s
        self.next_frame = self.clock.t
        self.published = deque()          # (t_pub, frame, fid) waiting for the vision
        self.taken = deque()              # (t_pub, frame, fid) taken, not yet published
        self.job = None                   # (t_done, frame, ts, fid) being processed
        self.fid = 0
        self.next_sonic = self.clock.t
        self.trace, self.cpu = [], {"tick_ms": [], "vision_ms": [], "render_ms": []}
        self.cid = None
        self.log = []                     # every event of the core (core.events keeps only the last 30)
        self._ev_id = max((e["id"] for e in core.events), default=0)
        with simulated_time(self.clock):
            self.cid = core.client_connected()
        core.last_client = self.clock.t

    @property
    def t(self):
        return self.clock.t

    def send(self, msg):
        """A console message (as from the browser of the driving client)."""
        with simulated_time(self.clock):
            self.core.handle(msg, self.cid)

    def step(self):
        core, sim, t = self.core, self.sim, self.clock.t + self.tick_s
        self.clock.t = t
        with simulated_time(self.clock):
            core.last_client = t
            sim.advance(t)
            if t >= self.next_sonic:
                core.sonic.poll(t)
                self.next_sonic += 0.065
            while t >= self.next_frame:
                c0 = _time.perf_counter()
                frame = sim.render(self.next_frame)
                self.cpu["render_ms"].append((_time.perf_counter() - c0) * 1000.0)
                self.fid += 1
                self.taken.append((self.next_frame + float(sim.truth["latency_s"]), frame, self.fid))
                self.next_frame += self.frame_dt
            while self.taken and self.taken[0][0] <= t:
                self.published.append(self.taken.popleft())
            if self.job is not None and t >= self.job[0]:
                _, frame, ts, fid = self.job
                c0 = _time.perf_counter()
                core.vision.step(frame, ts, fid)
                self.cpu["vision_ms"].append((_time.perf_counter() - c0) * 1000.0)
                self.job = None
            if self.job is None and self.published:
                t_pub, frame, fid = self.published[-1]
                self.published.clear()
                self.job = (max(t_pub, t) + self.proc_s, frame, t_pub, fid)
            c0 = _time.perf_counter()
            core._tick(t, self.tick_s)
            self.cpu["tick_ms"].append((_time.perf_counter() - c0) * 1000.0)
        self._record()

    def _record(self):
        core, sim = self.core, self.sim
        r = core.vision.result
        self.trace.append({
            "t": round(self.clock.t, 3), "mode": core.mode, "state": core.auto_state, "cmd": round(core.speed, 1),
            "wheels": tuple(round(w, 1) for w in core.wheels), "v": round(sim.speed_mps(), 3),
            "err": round(sim.cross_track_m(), 4), "s": round(sim.progress()[0], 3), "travelled": round(sim.travelled, 3),
            "found": bool(r.found), "steer": round(core.steer, 3), "pan": round(core.pan, 1), "tilt": round(core.tilt, 1),
            "blocked": core.blocked, "kicks": core.start_assist.kicks, "gaze": core.gaze.state,
            "req": (core.head_request or {}).get("reason"), "limit": (core.plan or {}).get("limit"),
            "v_plan": (core.plan or {}).get("v"), "vodo": core.vodo.speed_at(self.clock.t),
            "moving": core.vodo.moving_at(self.clock.t), "map": str(getattr(core.pilot, "status", "") or "")[:60]})
        for e in list(core.events):
            if e["id"] > self._ev_id:
                self._ev_id = e["id"]
                self.log.append(dict(e, t=round(self.clock.t, 2)))

    def run(self, seconds, until=None):
        end = self.clock.t + seconds
        while self.clock.t < end - 1e-9:
            self.step()
            if until is not None and until(self):
                break
        return self

    def events(self, kind=None):
        return [e for e in self.log if kind is None or e["kind"] == kind]

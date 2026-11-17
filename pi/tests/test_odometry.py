"""Visual odometry (car/odometry.py): the car's ground speed from consecutive frames of the simulated floor."""
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

import sim_world as W
from car.camera_pose import CameraPose
from car.config import Config
from car.core import CarCore
from car.hardware import NullHardware
from car.odometry import DriveCalibrator, VisualOdometry
from car.perception import Perception

# our beige rough tape on a glossy floor that has only a faint grain
TRACK = W.TexturedFloor(W.straight(), grain=3, tape_grain=10)


def measure(floor, speed, fps=20.0, n=12, yaw_rate=0.0, cam=None):
    vo = VisualOdometry()
    raw = []
    for img, ts in W.drive_frames(floor, speed, fps=fps, n=n, yaw_rate=yaw_rate):
        r = vo.update(img, ts, cam or W.CAMERA)
        if r is not None:
            raw.append(r)
    return vo, ts, raw


@pytest.mark.parametrize("speed", [0.1, 0.3, 0.6])
def test_speed_on_a_straight_line(speed):
    vo, ts, raw = measure(TRACK, speed)
    assert len(raw) >= 8                                     # nearly every frame gives an answer
    assert vo.speed_at(ts) == pytest.approx(speed, rel=0.15)
    assert vo.moving_at(ts) is True


@pytest.mark.parametrize("speed", [0.1, 0.3, 0.6])
def test_speed_on_an_s_curve(speed):
    vo, ts, _ = measure(W.TexturedFloor(W.s_curve(), grain=3, tape_grain=10, seed=4), speed)
    assert vo.speed_at(ts) == pytest.approx(speed, rel=0.15)


def test_speed_while_turning():
    vo, ts, _ = measure(TRACK, 0.3, yaw_rate=1.0)            # about 1 m radius at 0.3 m/s
    assert vo.speed_at(ts) == pytest.approx(0.3, rel=0.15)


def test_fast_car_at_15_fps():
    vo, ts, _ = measure(W.TexturedFloor(W.straight(), grain=6, tape_grain=20), 1.0, fps=15.0)
    assert vo.speed_at(ts) == pytest.approx(1.0, rel=0.15)


def test_a_standing_car_is_not_moving():
    vo, ts, _ = measure(TRACK, 0.0)
    assert vo.moving_at(ts) is False
    assert abs(vo.speed_at(ts)) < 0.01


def test_a_featureless_floor_gives_unknown():
    vo, ts, raw = measure(W.TexturedFloor(None, grain=0), 0.3)
    assert raw == [] and vo.speed_at(ts) is None and vo.moving_at(ts) is None


def test_a_smooth_tape_along_the_car_on_a_plain_floor_gives_unknown_not_zero():
    # sliding along a smooth straight line changes nothing in the picture: the motion cannot be seen
    vo, ts, raw = measure(W.TexturedFloor(W.straight(), grain=0, tape_grain=0), 0.3)
    assert raw == [] and vo.moving_at(ts) is None


def test_camera_noise_alone_is_not_a_speed():
    rng = np.random.default_rng(0)
    plain = W.TexturedFloor(None, grain=0)
    vo = VisualOdometry()
    for i in range(12):
        img = np.clip(plain.render((0, 0, 0)).astype(np.int16) + rng.integers(-8, 9, (480, 640, 1)), 0, 255)
        vo.update(img.astype(np.uint8), i * 0.05, W.CAMERA)
    assert vo.good <= 1 and vo.moving_at(0.55) is None


def test_glare_over_the_floor_patch_gives_unknown():
    vo = VisualOdometry()
    for img, ts in W.drive_frames(TRACK, 0.3):
        cv2.ellipse(img, (320, 380), (300, 110), 0, 0, 360, (255, 255, 255), -1)   # burnt-out reflection
        assert vo.update(img, ts, W.CAMERA) is None
    assert "glare" in vo.reason and vo.moving_at(ts) is None


def test_estimation_is_skipped_while_the_head_moves():
    vo = VisualOdometry()
    for i, (img, ts) in enumerate(W.drive_frames(TRACK, 0.3, n=6)):
        assert vo.update(img, ts, W.CAMERA, pose=(0.0, 20.0 + i)) is None      # tilting 1 deg per frame
    assert vo.reason == "head moving"


def test_a_panned_head_still_measures_the_speed():
    cam = replace(W.CAMERA, yaw_deg=15.0)
    with W.using_camera(cam):
        vo, ts, _ = measure(TRACK, 0.3, cam=cam)
    assert vo.speed_at(ts) == pytest.approx(0.3, rel=0.15)


def test_process_uses_the_head_pose_of_each_frame(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("cam_pitch_deg", 35.0)                          # the static calibration is wrong ...
    perception = Perception(cfg)
    perception.pose_at = lambda ts: CameraPose(0.0, 20.0)  # ... but the pose history knows the real pitch
    vo = VisualOdometry(cfg)
    for img, ts in W.drive_frames(TRACK, 0.3):
        vo.process(img, ts, perception)
    assert vo.speed_at(ts) == pytest.approx(0.3, rel=0.15)
    cfg.set("vodo_enabled", False)
    assert vo.process(img, ts + 0.05, perception) is None and vo.reason == "off"
    assert vo.speed_at(ts) is None


def test_estimates_expire():
    vo, ts, _ = measure(TRACK, 0.3)
    assert vo.moving_at(ts + 1.0) is None and vo.speed_at(ts + 1.0) is None


def test_cost_per_frame_is_small():
    frames = W.drive_frames(TRACK, 0.3, n=40)
    vo = VisualOdometry()
    vo.update(*frames[0], W.CAMERA)                        # geometry is cached after the first frame
    t0 = time.perf_counter()
    for img, ts in frames[1:]:
        vo.update(img, ts, W.CAMERA)
    ms = (time.perf_counter() - t0) * 1000 / (len(frames) - 1)
    print(f"visual odometry: {ms:.2f} ms per frame")
    assert ms < 5.0                                         # target < 3 ms here, ~3x more on a Pi 4


# ---- passive drive calibration ------------------------------------------------------------------------------
def feed(cal, power, speed, seconds=2.0, t0=0.0, steer=0.0, assisted=False):
    t = t0
    while t < t0 + seconds:
        cal.observe(t, power, steer, speed, assisted)
        t += 0.02
    return t


def test_drive_calibration_learns_the_speed_and_the_minimum_power():
    cal = DriveCalibrator()
    t = feed(cal, 30, 0.0075 * (30 - 12))                  # real car: rolls from 12 %, 0.66 m/s at 100 %
    feed(cal, 50, 0.0075 * (50 - 12), t0=t)
    speed, min_drive, n = cal.suggestion()
    assert n >= 20
    assert 0.40 < speed < 0.60                             # what the pilot's linear model should use at 30-50 %
    assert min_drive == pytest.approx(12, abs=1)


def test_drive_calibration_ignores_turns_kicks_and_changing_power():
    cal = DriveCalibrator()
    feed(cal, 30, 0.2, steer=0.5)
    feed(cal, 30, 0.2, assisted=True)
    for i in range(100):
        cal.observe(i * 0.02, 20 + i, 0.0, 0.2)            # accelerating: never steady
    assert cal.suggestion() == (None, None, 0)


def test_apply_drive_cal_message(tmp_path):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.handle({"t": "apply_drive_cal"}, cid=None)
    assert core.events[-1]["kind"] == "blocked"            # nothing learned yet
    feed(core.drive_cal, 40, 0.32, seconds=3.5)
    core.handle({"t": "apply_drive_cal"}, cid=None)
    assert core.events[-1]["kind"] == "saved"
    assert core.cfg["car_speed_mps"] == pytest.approx(0.8)
    assert core.snapshot()["vodo"]["suggest_car_speed_mps"] == pytest.approx(0.8)


def test_core_reads_the_vision_thread_estimate(tmp_path):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    assert core.vision.vodo is core.vodo
    perception = core.vision.perception
    perception.pose_at = None                              # no servo history in this test
    base = time.time() - 0.6
    for img, ts in W.drive_frames(TRACK, 0.3):
        core.vodo.process(img, base + ts, perception)
    snap = core.snapshot()["vodo"]
    assert snap["speed_mps"] == pytest.approx(0.3, rel=0.15) and snap["moving"] is True
    assert snap["quality"] > 0.3

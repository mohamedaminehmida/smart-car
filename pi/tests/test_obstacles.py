"""Obstacles: camera detector, distance sensor ("radar") coverage, fusion, and what the autopilot does."""
import numpy as np
import pytest

import sim_world as W
from car.config import Config
from car.core import CarCore
from car.hardware import NullHardware
from car.obstacles import ObstacleColour, ObstacleDetector, lateral_gap
from car.ranging import fuse, sonic_coverage_m
from car.tracker import TrackResult


def _floor(tape=True):
    path = W.straight() if tape else W.straight()[:0]
    return W.render(path, (0.0, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)


# ---- camera ----------------------------------------------------------------------------------------
def test_a_box_is_measured_in_centimetres():
    img = W.draw_box(_floor(), 0.02, 0.55, w=0.20, h=0.15)
    obs = ObstacleDetector(W.CAMERA).detect(img)
    assert len(obs) == 1
    o = obs[0]
    assert o.distance_m == pytest.approx(0.55, abs=0.03)
    assert o.width_m == pytest.approx(0.20, abs=0.03)
    assert o.height_m == pytest.approx(0.15, abs=0.03)
    assert lateral_gap(o, None, 0.12) <= 0                          # in the way


def test_a_flat_brown_stain_is_not_an_obstacle():
    img = W.draw_floor_stain(_floor(), -0.05, 0.40)
    assert ObstacleDetector(W.CAMERA).detect(img) == []


def test_a_box_beside_the_line_is_not_in_the_way():
    img = W.draw_box(_floor(), 0.40, 0.60, w=0.15)
    o = ObstacleDetector(W.CAMERA).detect(img)[0]
    assert lateral_gap(o, [(0.0, 0.2), (0.0, 1.0)], 0.12) > 0.1


def test_a_learned_colour_finds_a_blue_box_the_cardboard_range_misses():
    blue = (170, 90, 40)                                            # BGR
    img = W.draw_box(_floor(), 0.0, 0.55, colour=blue)
    assert ObstacleDetector(W.CAMERA).detect(img) == []
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    obj = np.all(np.abs(img.astype(int) - np.array(blue)) < 40, axis=2)   # "the user drew a box around it"
    floor = ~obj
    floor[:200] = False
    colour = ObstacleColour.learn([hsv], [obj], [floor])
    obs = ObstacleDetector(W.CAMERA, colour=colour).detect(img)
    assert len(obs) == 1 and obs[0].distance_m == pytest.approx(0.55, abs=0.04)


# ---- distance sensor ---------------------------------------------------------------------------------
def test_a_head_mounted_sensor_looking_down_only_covers_a_short_distance(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("sonic_height_cm", 10)
    cfg.set("sonic_mount", "head")
    down = sonic_coverage_m(cfg)                                    # camera 20 deg down: the beam meets the floor
    cfg.set("sonic_mount", "fixed")
    level = sonic_coverage_m(cfg)
    assert 0.12 < down < 0.25 < 0.5 < level
    cfg.set("sonic_mount", "head")
    assert sonic_coverage_m(cfg, pan_deg=float(cfg["cam_center_pan"]) + 40) == 0.0    # looking sideways


def test_fusion_rules():
    cam = {"distance_m": 0.60, "kind": "cardboard_box", "hits": 3}
    v = fuse(58.0, True, 1.0, cam)
    assert v.source == "camera+sensor" and v.confirmed and v.distance_m == pytest.approx(0.586, abs=0.01)
    v = fuse(40.0, True, 1.0, None)
    assert v.source == "sensor" and v.distance_m == pytest.approx(0.40)
    v = fuse(None, True, 1.0, cam)                                  # sensor covers 1 m and sees nothing there
    assert v.distance_m is None and "ignored" in v.note
    v = fuse(None, True, 0.18, cam)                                 # beyond what the sensor covers: trust the camera
    assert v.source == "camera" and v.confirmed
    v = fuse(None, False, 0.0, dict(cam, hits=1))                   # one detection only: slow down, do not stop
    assert v.source == "camera" and not v.confirmed
    v = fuse(35.0, True, 0.18, None)                                # 35 cm with a beam reaching the floor at 21 cm:
    assert v.distance_m is None                                     # that echo is the floor


# ---- the autopilot -------------------------------------------------------------------------------------------
def _core(tmp_path, **cfg):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    for k, v in cfg.items():
        core.cfg.set(k, v)
    return core


def _drive(core, now, sonic_cm=None, cam=None):
    core.hw.state["sonic_cm"] = sonic_cm
    core.sonic.poll(now)
    core.link_ok, core.last_client, core._link_was_ok = True, now, True
    core.mode = "auto"
    core.vision.result = TrackResult(found=True, metric=True, coef=(0.0, 0.0, 0.0), z_span=(0.2, 0.8), conf=0.9,
                                     frame_id=int(now * 50), ts=now, reason="ok", obstacle=cam)
    core._tick(now, 0.02)
    return core


def test_the_autopilot_slows_then_waits_before_an_obstacle_and_drives_on_when_it_goes(tmp_path):
    core = _core(tmp_path, sonic_mount="fixed")
    t = 100.0
    _drive(core, t, sonic_cm=None)
    assert core.plan["limit"] != "" and not core.blocked
    for i in range(10):
        _drive(core, t + 0.02 * i, sonic_cm=28.0)
    assert "obstacle" in core.plan["limit"] and not core.blocked     # slower, still driving
    for i in range(10):
        _drive(core, t + 1 + 0.02 * i, sonic_cm=17.0)
    assert core.blocked and core.auto_state == "blocked" and core.hw.state["drive"] == (0, 0)
    assert core.mode == "auto"                                        # waits, the autopilot stays on
    for i in range(80):
        _drive(core, t + 2 + 0.02 * i, sonic_cm=None)                 # the obstacle is taken away
    assert not core.blocked and core.hw.state["drive"][0] > 0


def test_a_camera_only_obstacle_is_checked_by_raising_the_head(tmp_path):
    core = _core(tmp_path, sonic_mount="head")
    core.pan = core.pan_t = float(core.cfg["line_pan"])        # driving: the head looks down at the line
    core.tilt = core.tilt_t = float(core.cfg["line_tilt"])
    cam = {"distance_m": 0.19, "kind": "cardboard_box", "hits": 4}
    t = 200.0
    for i in range(5):                                                # floor echo: the sensor works, sees no obstacle
        _drive(core, t + 0.02 * i, sonic_cm=24.0, cam=cam)
    assert core._look is not None and core.auto_state == "checking"
    # [M] the head is raised to LEVEL (camera geometry), not to the servos' centre any more: with the kit's head the
    # centre is 15 deg up and the sensor's beam passed over a low box 40 cm away
    assert core.tilt_t == pytest.approx(core._level_head()[1])
    assert core.tilt_t < float(core.cfg["line_tilt"])
    for i in range(60):                                               # head up: nothing straight ahead
        _drive(core, t + 0.1 + 0.02 * i, sonic_cm=150.0, cam=None)
    assert core._look is None and not core.blocked
    assert any("flat" in e["text"] for e in core.events)
    _drive(core, t + 1.5, sonic_cm=24.0, cam=cam)                     # the same stain again: ignored for a while
    assert not core.blocked

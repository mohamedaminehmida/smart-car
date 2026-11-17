"""Guided camera calibration ([B]): solvers on synthetic renders, and the whole state machine on a simulated head."""
import json
import math

import numpy as np
import pytest

import sim_world as W
from car.calibration import BIT, find_strips, pitch_from_strip, tape_line
from car.camera_pose import CameraPose, camera_for_pose, servo_to_pose
from car.config import Config
from car.core import CarCore
from car.geometry import CameraModel
from car.hardware import NullHardware
from car.perception import solve_pitch_fov

STRIPS = (0.30, 0.60)


def strips_scene(cam, rng):
    return W.render_with(cam, strips=STRIPS, rng=rng)


def tape_scene(cam, rng):
    return W.render_with(cam, path=W.straight(), rng=rng)


def make_core(tmp_path, head, scene, tilt=None, lag_s=0.08, frame_dt=0.1, **cfg):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    for k, v in cfg.items():
        core.cfg.set(k, v)
    sim = W.HeadSim(core, head, scene, frame_dt=frame_dt, lag_s=lag_s)
    core.pan_t = 90.0
    core.tilt_t = tilt if tilt is not None else float(head["cam_calib_tilt"])     # the line-view tilt
    sim.run(1.0)
    return core, sim


def send(core, **msg):
    core.handle(msg, core.driver)


def run_step(core, sim, step, limit=40.0, **kw):
    send(core, t="calib_run", step=step, **kw)
    assert core.calib.running, core.calib.error
    sim.run(until=lambda: not core.calib.running, limit=limit)
    assert not core.calib.running, f"{step} did not finish"
    assert not core.calib.error, core.calib.error
    return core.calib.results[step]


# ---- solvers ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw", [0.0, 8.0, -12.0])
def test_two_strips_give_pitch_and_field_of_view(yaw):
    cam = CameraModel(hfov_deg=63.0, height_m=0.125, pitch_deg=27.0, yaw_deg=yaw)
    marks = []
    for d, u in ((0.30, 250.0), (0.60, 400.0)):               # clicked anywhere along each strip
        # the image point of the strip at column u: intersect the strip's image line with that column
        xs = np.linspace(-0.5, 0.5, 2001)
        uv = cam.ground_to_pixel(xs, np.full_like(xs, d))
        i = int(np.argmin(np.abs(uv[:, 0] - u)))
        marks.append((uv[i, 0], uv[i, 1], d))
    pitch, fov = solve_pitch_fov(0.125, 640, 480, marks, yaw)
    assert pitch == pytest.approx(27.0, abs=0.05) and fov == pytest.approx(63.0, abs=0.1)
    assert solve_pitch_fov(0.125, 640, 480, [(240.0, 0.3), (300.0, 0.6)]) is None     # far strip lower: impossible


def test_strips_are_found_where_the_camera_sees_them():
    cam = CameraModel(hfov_deg=62.0, height_m=0.12, pitch_deg=28.0, yaw_deg=4.0)
    frame = W.render_with(cam, path=W.straight(), strips=(0.28, 0.55), rng=np.random.default_rng(0))
    found = find_strips(frame)
    assert len(found) == 2                                     # (the tape along the car is not a strip)
    for s, d in zip(found, (0.28, 0.55)):                      # nearest first
        _, Z = cam.pixel_to_ground(np.array([s["u"]]), np.array([s["v"]]))
        assert Z[0] == pytest.approx(d, abs=0.004)


def test_pitch_from_one_strip_with_the_lever_arm(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    for k, v in W.TRUE_HEAD.items():
        cfg.set(k, v)
    for pitch in (18.0, 30.0, 41.0):
        cam = camera_for_pose(cfg, CameraPose(0.0, pitch))
        (u, v), = cam.ground_to_pixel(np.array([0.05]), np.array([0.32]))
        assert pitch_from_strip(cfg, 0.0, u, v, 0.32, 640, 480) == pytest.approx(pitch, abs=0.02)


def test_tape_line_fit():
    z = np.linspace(0.1, 0.8, 20)
    pts = np.stack([0.02 + math.tan(math.radians(-7)) * z, z], 1)
    line = tape_line(pts)
    assert line["heading"] == pytest.approx(-7.0, abs=1e-6) and line["x0"] == pytest.approx(0.02, abs=1e-9)
    assert tape_line(pts[:2]) is None


# ---- the whole procedure on a simulated head --------------------------------------------------------------------------
def test_the_guided_calibration_finds_the_true_head(tmp_path):
    head = dict(W.TRUE_HEAD)                 # pitch 30 at tilt 120, tilt gain 1.1, straight at pan 93, pan gain -0.9
    core, sim = make_core(tmp_path, head, strips_scene)
    cfg = core.cfg
    send(core, t="calib_open")
    send(core, t="calib_height", cm=W.head_camera(head, core.pan, core.tilt).height_m * 100)   # ruler
    r = run_step(core, sim, "pitch_fov", d1_cm=30, d2_cm=60)
    true = servo_to_pose(head, core.pan, core.tilt)
    assert r["pitch"] == pytest.approx(true.pitch_deg, abs=0.3)
    assert cfg["cam_hfov_deg"] == pytest.approx(62.0, abs=1.0)
    assert cfg["cam_calib_tilt"] == pytest.approx(core.tilt)
    run_step(core, sim, "tilt_gain", d1_cm=30, d2_cm=60)
    assert cfg["cam_tilt_gain"] == pytest.approx(1.1, abs=0.04)
    sim.scene = tape_scene                   # strips away, car on a straight tape
    run_step(core, sim, "straight")
    assert cfg["cam_calib_pan"] == pytest.approx(93.0, abs=0.6)
    run_step(core, sim, "pan_gain")
    assert cfg["cam_pan_gain"] == pytest.approx(-0.9, abs=0.04)
    assert cfg["cam_calib_pan"] == pytest.approx(93.0, abs=0.6)
    r = run_step(core, sim, "verify")
    assert r["ok"] and r["spread_cm"] <= 1.0 and len(r["poses"]) >= 4
    assert r["width_cm"] == pytest.approx(5.0, abs=0.8)
    assert cfg["cam_calib_done"] == 127 - BIT["lag"]
    assert cfg["cam_calibrated"]
    snap = core.snapshot()
    json.dumps(snap)                                            # the state message stays serialisable
    assert not snap["calib_off"]
    # and the head may now go anywhere: still no "camera moved" warning
    core.pan_t, core.tilt_t = 70.0, 110.0
    sim.run(0.5)
    assert not core.snapshot()["calib_off"]


def test_reversed_servos_are_found(tmp_path):
    """Servos mounted the other way round: more pan = right, more tilt = UP. The defaults (-1, +1) are both wrong."""
    head = dict(W.TRUE_HEAD, cam_pan_gain=0.95, cam_tilt_gain=-1.05, cam_calib_tilt=60.0)
    core, sim = make_core(tmp_path, head, strips_scene)
    cfg = core.cfg
    send(core, t="calib_height", cm=W.head_camera(head, core.pan, core.tilt).height_m * 100)
    run_step(core, sim, "pitch_fov", d1_cm=30, d2_cm=60)
    run_step(core, sim, "tilt_gain", d1_cm=30, d2_cm=60)
    assert cfg["cam_tilt_gain"] == pytest.approx(-1.05, abs=0.04)
    sim.scene = tape_scene
    run_step(core, sim, "pan_gain")                             # (without the straight-ahead step first)
    assert cfg["cam_pan_gain"] == pytest.approx(0.95, abs=0.04)
    assert cfg["cam_calib_pan"] == pytest.approx(93.0, abs=0.6)


def test_servo_lag_is_measured(tmp_path):
    head = dict(W.TRUE_HEAD)
    core, sim = make_core(tmp_path, head, tape_scene, lag_s=0.15, frame_dt=1 / 30, vision_mode="simple")
    r = run_step(core, sim, "lag")
    assert r["lag_s"] == pytest.approx(0.15, abs=0.04)
    assert core.cfg["cam_servo_lag_s"] == pytest.approx(r["lag_s"], abs=1e-3)


# ---- safety and the small fixes -------------------------------------------------------------------------------------
def test_the_car_never_drives_while_a_step_runs(tmp_path):
    core, sim = make_core(tmp_path, dict(W.TRUE_HEAD), tape_scene)
    send(core, t="calib_run", step="pan_gain")
    assert core.calib.running
    send(core, t="drive", throttle=1.0, steer=0.5, nitro=True)
    assert core.drive["throttle"] == 0.0 and core.drive["steer"] == 0.0
    core.line_ready = True
    send(core, t="autopilot", on=True)
    assert core.mode == "manual"
    pan_t = core.pan_t
    send(core, t="cam", pan=10.0, tilt=10.0)                    # the calibration owns the head
    assert core.pan_t == pan_t
    sim.run(0.5)
    assert max(map(abs, core.hw.state.get("drive", (0, 0)))) == 0
    send(core, t="calib_cancel")
    assert not core.calib.running
    send(core, t="drive", throttle=1.0, steer=0.0)
    assert core.drive["throttle"] == 1.0                        # back to normal


def test_a_failing_step_says_why_and_puts_the_head_back(tmp_path):
    core, sim = make_core(tmp_path, dict(W.TRUE_HEAD), lambda cam, rng: W.render_with(cam, rng=rng))   # empty floor
    home = (core.pan_t, core.tilt_t)
    send(core, t="calib_run", step="tilt_gain", d1_cm=30, d2_cm=60)
    sim.run(until=lambda: not core.calib.running, limit=20)
    assert "strips" in core.calib.error
    assert (core.pan_t, core.tilt_t) == home
    assert any("Calibration" in e["text"] for e in core.events)


def test_reversing_a_servo_keeps_the_head_and_the_calibration(tmp_path):
    core, sim = make_core(tmp_path, dict(W.TRUE_HEAD), tape_scene, cam_calib_pan=93.0, cam_pan_gain=-0.9,
                          cam_calib_tilt=120, cam_tilt_gain=1.1, cam_pitch_deg=30.0)
    cfg = core.cfg
    core.pan_t, core.tilt_t = 80.0, 115.0
    sim.run(1.0)
    before = servo_to_pose(cfg, core.pan, core.tilt)
    phys = core.hw.state["cam"]
    send(core, t="set", key="cam_pan_reversed", value=True)
    send(core, t="set", key="cam_tilt_reversed", value=True)
    sim.run(0.5)
    assert cfg["cam_pan_reversed"] and cfg["cam_tilt_reversed"]
    assert core.hw.state["cam"] == phys                      # the head did not jump
    after = servo_to_pose(cfg, core.pan, core.tilt)
    assert after.yaw_deg == pytest.approx(before.yaw_deg, abs=1e-6)
    assert after.pitch_deg == pytest.approx(before.pitch_deg, abs=1e-6)
    assert cfg["cam_center_pan"] == 90 and cfg["line_tilt"] == 60   # presets point at the same place


def test_set_current_as_centre(tmp_path):
    core, sim = make_core(tmp_path, dict(W.TRUE_HEAD), tape_scene)
    core.pan_t, core.tilt_t = 94.0, 118.0
    calib_tilt = core.cfg["cam_calib_tilt"]
    send(core, t="cam_set_center")
    assert core.cfg["cam_center_pan"] == 94 and core.cfg["cam_calib_pan"] == 94.0     # = looks straight ahead
    assert core.cfg["cam_calib_tilt"] == calib_tilt                                      # belongs with the pitch
    core.cfg.set("cam_calib_done", BIT["straight"])
    core.pan_t = 80.0
    send(core, t="cam_set_center")
    assert core.cfg["cam_calib_pan"] == 94.0                    # a measured straight-ahead is not overwritten


def test_clicked_strips_from_the_old_dialog_still_work(tmp_path):
    head = dict(W.TRUE_HEAD)
    core, sim = make_core(tmp_path, head, strips_scene)
    true_cam = sim.true_camera(sim.t)
    send(core, t="calib_height", cm=true_cam.height_m * 100)
    marks = []
    for d in STRIPS:
        (u, v), = true_cam.ground_to_pixel(np.array([0.0]), np.array([d]))
        marks.append({"v": (v + 0.5) / 480, "u": (u + 0.5) / 640, "d_cm": d * 100})
    send(core, t="calibrate_geometry", marks=marks)
    true = servo_to_pose(head, core.pan, core.tilt)
    assert core.cfg["cam_pitch_deg"] == pytest.approx(true.pitch_deg, abs=0.4)
    assert core.cfg["cam_hfov_deg"] == pytest.approx(62.0, abs=1.5)
    assert core.cfg["cam_calib_tilt"] == round(core.tilt) and core.cfg["cam_calib_pan"] == pytest.approx(core.pan)
    assert core.cfg["cam_calib_done"] & BIT["pitch_fov"]


def test_camera_moved_chip(tmp_path):
    core, sim = make_core(tmp_path, dict(W.TRUE_HEAD), tape_scene)
    cfg = core.cfg
    assert core.snapshot()["calib_off"]                         # not calibrated
    cfg.set("cam_calibrated", True)
    cfg.set("cam_calib_tilt", round(core.tilt))
    cfg.set("cam_calib_pan", core.pan)
    assert not core.snapshot()["calib_off"]
    core.tilt_t = core.tilt + 10
    sim.run(0.5)
    assert core.snapshot()["calib_off"]                         # moved, tilt gain never measured
    cfg.set("cam_calib_done", BIT["tilt_gain"])
    assert not core.snapshot()["calib_off"]                     # measured: the geometry follows the head

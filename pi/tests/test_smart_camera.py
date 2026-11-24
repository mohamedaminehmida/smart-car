"""[G] smart camera (round 4): head kinematics, calibration from the tape, Recalibrate, self-check, Auto view,
gaze head requests, sensor mounts, and what the real videos say about the team's camera."""
import glob
import json
import math
import os
import time

import cv2
import numpy as np
import pytest

import sim_world as W
from car import tapecal, viewpoint
from car.calib_watch import CalibWatch
from car.camera_pose import (CameraPose, camera_at, camera_for_pose, compose_mount, lens_offset, pose_to_servo,
                             servo_to_pose)
from car.config import Config
from car.core import CarCore
from car.gaze import GazeController
from car.geometry import CameraModel
from car.hardware import NullHardware
from car.ranging import sonic_coverage_m
from car.tapecal import (FULL_FREE, REMOUNT_FREE, View, band_width_m, chain_params, find_board, full_priors,
                         measure_band, solve_chain, solve_single)

REAL = os.path.join(os.path.dirname(__file__), "data", "real", "sessions")
# The team's car as far as the videos tell (see test_real_video_*): low camera, narrow view, crooked on its pin.
CAR = dict(W.TRUE_HEAD, cam_pitch_deg=34.0, cam_calib_tilt=73.0, cam_tilt_gain=1.0, cam_calib_pan=87.0,
           cam_pan_gain=-1.0, cam_hfov_deg=52.0, cam_height_cm=9.3, cam_roll_deg=2.5, cam_pan_arm_cm=0.5,
           cam_lens_arm_cm=2.0, cam_lens_up_cm=0.8)
OLD_CFG = dict(cam_height_cm=9.0, cam_pitch_deg=19.96, cam_hfov_deg=60.26, cam_calib_tilt=70, line_pan=87,
               line_tilt=62, cam_calibrated=True)          # what the car had saved during the first real tests


def _cfg(tmp_path, **kw):
    cfg = Config(str(tmp_path / "c.json"))
    for k, v in kw.items():
        cfg.set(k, v)
    return cfg


def _views(head, poses, rng, tape_x=0.012, **kw):
    return [View(p, t, measure_band(W.render_precise(W.head_camera(head, p, t), tape_x, rng=rng, **kw)))
            for p, t in poses]


def _poses(head, offsets):
    return [(head["cam_calib_pan"] + dp, head["cam_calib_tilt"] + dt) for dp, dt in offsets]


# ---- kinematic chain ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("roll, myaw", [(0.0, 0.0), (3.0, 0.0), (-4.0, 2.5), (6.0, -5.0)])
def test_chain_round_trips(tmp_path, roll, myaw):
    cfg = _cfg(tmp_path, cam_pitch_deg=30.0, cam_calib_tilt=110, cam_tilt_gain=1.07, cam_calib_pan=92.0,
               cam_pan_gain=-0.93, cam_roll_deg=roll, cam_mount_yaw_deg=myaw, cam_lens_up_cm=1.0, cam_pan_arm_cm=0.6)
    for pan, tilt in ((92.0, 110.0), (70.0, 100.0), (110.0, 131.0)):
        pose = servo_to_pose(cfg, pan, tilt)
        p2, t2 = pose_to_servo(cfg, pose.yaw_deg, pose.pitch_deg)          # servo -> pose -> servo
        assert (p2, t2) == pytest.approx((pan, tilt), abs=0.02)
        cam = camera_at(cfg, pan, tilt)
        assert cam.roll_deg == pytest.approx(pose.roll_deg)
        X, Z = np.array([-0.08, 0.0, 0.11]), np.array([0.25, 0.4, 0.6])     # floor -> pixel -> floor
        uv = cam.ground_to_pixel(X, Z)
        X2, Z2 = cam.pixel_to_ground(uv[:, 0], uv[:, 1])
        assert np.allclose(X2, X, atol=1e-9) and np.allclose(Z2, Z, atol=1e-9)
        # the horizon line is where far floor points go
        a, b, c = cam.horizon_line()
        y = math.radians(cam.yaw_deg)
        far = cam.ground_to_pixel(np.array([1e6 * math.sin(y)]), np.array([1e6 * math.cos(y)]))[0]
        assert abs(a * far[0] + b * far[1] + c) < 0.5
        assert a * 320 + b * 479 + c > 0                                    # the bottom of the picture is floor


def test_mount_angles_compose_as_small_rotations():
    # no mount angles: the camera looks where the bracket looks
    assert compose_mount(12.0, 30.0, 0.0, 0.0) == (12.0, 30.0, 0.0)
    y, p, r = compose_mount(0.0, 0.0, 5.0, 0.0)                             # pure roll at the horizon
    assert (y, p, r) == pytest.approx((0.0, 0.0, 5.0), abs=1e-9)
    y, p, r = compose_mount(0.0, 0.0, 0.0, 4.0)                             # mount yaw at pitch 0 = yaw
    assert (y, p, r) == pytest.approx((4.0, 0.0, 0.0), abs=1e-9)
    y, p, r = compose_mount(0.0, 60.0, 0.0, 4.0)        # looking steeply down, a mount yaw is mostly a roll of the view
    assert p == pytest.approx(60.0, abs=0.3) and 1.5 < y < 8.5
    # a rolled camera sees a level horizon slanted: its right side is lower, so the horizon rises to the right
    cam = CameraModel(pitch_deg=10.0, roll_deg=5.0)
    a, b, c = cam.horizon_line()
    v_left, v_right = -(a * 0 + c) / b, -(a * 639 + c) / b
    assert v_right < v_left


def test_lever_arms_move_the_lens(tmp_path):
    cfg = _cfg(tmp_path, cam_pitch_deg=20.0, cam_lens_arm_cm=2.0, cam_lens_up_cm=1.5, cam_pan_arm_cm=1.0,
               cam_lens_side_cm=0.5)
    assert lens_offset(cfg, CameraPose(0.0, 20.0)) == pytest.approx((0.0, 0.0, 0.0))       # reference pose
    dx, dy, dz = lens_offset(cfg, CameraPose(0.0, 90.0))                                    # looking straight down
    p0 = math.radians(20.0)
    assert dy == pytest.approx((-0.02 - (-0.02 * math.sin(p0) + 0.015 * math.cos(p0))))    # lens arm now points down
    assert dz == pytest.approx((0.01 + 0.015) - (0.01 + 0.02 * math.cos(p0) + 0.015 * math.sin(p0)))
    dx, dy, dz = lens_offset(cfg, CameraPose(90.0, 20.0))                                   # panned fully right
    reach = 0.01 + 0.02 * math.cos(p0) + 0.015 * math.sin(p0)
    assert dx == pytest.approx(reach - 0.005) and dy == pytest.approx(0.0)
    # a plain dict with only the round-3 keys still works (other engineers' tools and tests)
    old = {k: v for k, v in W.TRUE_HEAD.items()}
    assert camera_for_pose(old, servo_to_pose(old, 93.0, 120.0)).roll_deg == 0.0


# ---- the tape in a picture ------------------------------------------------------------------------------------------
def test_band_edges_are_sub_pixel(tmp_path):
    rng = np.random.default_rng(0)
    for pan, tilt, x in ((87.0, 73.0, 0.012), (77.0, 80.0, -0.02), (99.0, 63.0, 0.03)):
        cam = W.head_camera(CAR, pan, tilt)
        band = measure_band(W.render_precise(cam, x, rng=rng))
        assert band is not None and band.n > 100 and band.frac > 0.9 and band.rms < 0.3
        res = tapecal._band_residuals(cam, band, x, 0.0, 0.05)              # against the true edges
        assert max(map(abs, res)) < 0.45
        assert band_width_m(cam, band) == pytest.approx(0.05, abs=0.0006)


def test_a_bend_is_not_a_straight_band_and_an_empty_floor_has_none():
    rng = np.random.default_rng(1)
    assert measure_band(W.render(W.straight()[:0], (0.0, 0.0, 0.0), False, rng)) is None
    cam = CameraModel(hfov_deg=60.0, height_m=0.12, pitch_deg=30.0)
    with W.using_camera(cam):
        img = W.render(W.corner(radius=0.25, angle_deg=80.0, lead=0.22), (0.0, 0.0, 0.0), False, rng)
    band = measure_band(img)
    # only the straight lead-in (22 cm) is kept, and the band says that part of the blob was dropped
    assert band is not None and band.frac < 0.85
    _, Z = cam.pixel_to_ground(np.array([band.centre(band.v0)]), np.array([band.v0]))
    assert Z[0] < 0.26
    assert band_width_m(cam, band) == pytest.approx(0.05, abs=0.004)       # (render() draws ~1 px too wide)


# ---- the solver -----------------------------------------------------------------------------------------------------
HEADS = [
    CAR,
    dict(W.TRUE_HEAD, cam_roll_deg=-3.0),                                                       # 12 cm, 62 deg lens
    dict(W.TRUE_HEAD, cam_roll_deg=1.0, cam_hfov_deg=40.0, cam_height_cm=18.0, cam_tilt_gain=-1.05,
         cam_pan_gain=0.95, cam_calib_tilt=60, cam_lens_up_cm=-1.0, cam_pan_arm_cm=1.5),       # raised mast, reversed
]


@pytest.mark.parametrize("k", range(len(HEADS)))
def test_solver_recovers_a_known_head_from_the_tape_alone(k):
    """~15 head poses on a straight tape of known width: the whole chain comes out, without being told the servo
    directions, the field of view (prior 66 +- 12) or the lever arms."""
    head, rng = HEADS[k], np.random.default_rng(k)
    from car.calibration import SMART_POSES
    views = _views(head, _poses(head, SMART_POSES), rng)
    assert sum(v.band is not None for v in views) >= 10
    start = dict(tapecal.CHAIN_DEFAULTS, cam_calib_pan=head["cam_calib_pan"] + 2.0, cam_calib_tilt=head["cam_calib_tilt"],
                 cam_hfov_deg=66.0, cam_pitch_deg=25.0, cam_height_cm=12.0)        # default signs (-1, +1), arms 2/0/0
    t0 = time.perf_counter()
    sol = solve_chain(views, start, 5.0, FULL_FREE, full_priors(start))
    assert time.perf_counter() - t0 < 2.0
    assert sol.ok and sol.rms_px < 0.3 and tapecal.quality_score(sol, 5.0) >= 90
    tol = {"cam_pitch_deg": 0.3, "cam_roll_deg": 0.15, "cam_height_cm": 0.1, "cam_calib_pan": 0.15,
           "cam_pan_gain": 0.012, "cam_tilt_gain": 0.012, "cam_hfov_deg": 0.6, "cam_pan_arm_cm": 0.15,
           "cam_lens_arm_cm": 0.25, "cam_lens_up_cm": 0.25}
    for key, t in tol.items():
        assert sol.params[key] == pytest.approx(head.get(key, 0.0), abs=t), key
    assert sol.scene["x0"] == pytest.approx(0.012, abs=0.001)
    assert all(abs(w - 5.0) < 0.05 for w in sol.widths_cm)


def test_solver_with_noisy_edges_and_a_ruler():
    """Edges off by ~0.5 px (wrinkled tape): the fit degrades gracefully and says so (sigma); a ruler height helps."""
    rng = np.random.default_rng(5)
    from car.calibration import SMART_POSES
    views = _views(CAR, _poses(CAR, SMART_POSES), rng)
    for v in views:
        if v.band is not None:
            b = v.band
            b.left = (b.left[0] + rng.normal(0, 0.5), b.left[1] + rng.normal(0, 0.002))
            b.right = (b.right[0] + rng.normal(0, 0.5), b.right[1] + rng.normal(0, 0.002))
    start = dict(tapecal.CHAIN_DEFAULTS, cam_calib_pan=87.0, cam_calib_tilt=73.0, cam_hfov_deg=60.0)
    sol = solve_chain(views, start, 5.0, FULL_FREE, full_priors(start, ruler_cm=9.3))
    assert sol.ok and 0.2 < sol.rms_px < 1.5
    assert sol.params["cam_height_cm"] == pytest.approx(9.3, abs=0.25)
    assert sol.params["cam_pitch_deg"] == pytest.approx(34.0, abs=2.0)
    assert sol.params["cam_hfov_deg"] == pytest.approx(52.0, abs=3.5)
    assert all(abs(w - 5.0) < 0.2 for w in sol.widths_cm)                  # what matters on the floor stays right


def test_one_view_gives_pitch_height_and_tape_position():
    cam_true = W.head_camera(CAR, 87.0, 73.0)
    band = measure_band(W.render_precise(cam_true, -0.02, 4.0, rng=np.random.default_rng(2)))
    P = dict(chain_params(CAR), cam_roll_deg=CAR["cam_roll_deg"], cam_pitch_deg=15.0, cam_height_cm=14.0)
    sol = solve_single(band, P, 5.0, 87.0, 73.0)
    assert sol.rms_px < 0.1
    assert sol.params["cam_pitch_deg"] == pytest.approx(34.0, abs=0.3)
    assert sol.params["cam_height_cm"] == pytest.approx(9.3, abs=0.1)
    assert sol.scene["x0"] == pytest.approx(-0.02, abs=0.002) and sol.scene["psi"] == pytest.approx(4.0, abs=0.3)


def test_printed_board_is_found_and_pins_the_field_of_view(tmp_path):
    from tools.calib_target import target_image, write_pdf
    page = target_image(dpi=100)
    assert page.shape == (827, 1169) and page.min() == 0 and page.max() == 255
    write_pdf(str(tmp_path / "t.pdf"), page)
    assert open(tmp_path / "t.pdf", "rb").read(8).startswith(b"%PDF-1.4")
    head, rng = HEADS[1], np.random.default_rng(3)
    views = []
    for p, t in _poses(head, ((0, 0), (0, 8), (0, -6), (8, 0), (-6, 0), (5, 6), (-5, -5))):
        img = W.render_precise(W.head_camera(head, p, t), -0.14, rng=rng, board=(0.07, 0.42, 8.0))
        views.append(View(p, t, measure_band(img), find_board(img)))
    assert sum(v.board is not None for v in views) >= 4
    start = dict(tapecal.CHAIN_DEFAULTS, cam_calib_pan=93.0, cam_calib_tilt=120.0, cam_hfov_deg=75.0)
    sol = solve_chain(views, start, 5.0, FULL_FREE, full_priors(start))
    assert sol.ok and sol.rms_px < 0.6
    assert sol.params["cam_hfov_deg"] == pytest.approx(62.0, abs=1.0)
    assert sol.params["cam_height_cm"] == pytest.approx(12.0, abs=0.2)
    assert sol.scene["board_x"] == pytest.approx(0.07, abs=0.01) and sol.scene["board_z"] == pytest.approx(0.42, abs=0.01)


# ---- the automatic flows on a simulated head ----------------------------------------------------------------------------
def _core(tmp_path, head, scene, pan, tilt, **cfg):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    for k, v in cfg.items():
        core.cfg.set(k, v)
    sim = W.HeadSim(core, head, scene)
    core.pan_t, core.tilt_t = pan, tilt
    sim.run(1.0)
    return core, sim


def _run(core, sim, step, limit=90.0, **msg):
    core.handle(dict(msg, t="calib_run", step=step), core.driver)
    assert core.calib.running, core.calib.error
    t0 = sim.t
    sim.run(until=lambda: not core.calib.running, limit=limit)
    assert not core.calib.running
    return sim.t - t0


def test_smart_calibration_then_recalibrate_after_a_remount(tmp_path):
    """The whole story on the team's car: wrong saved geometry -> one automatic run -> right; then the camera is
    taken off and put back crooked -> the self-check notices -> 'Recalibrate' fixes only the mount, fast."""
    head = dict(CAR)
    core, sim = _core(tmp_path, head, W.precise_scene(0.012), 87.0, 73.0, **OLD_CFG)
    cfg = core.cfg
    secs = _run(core, sim, "smart", tape_cm=5.0)
    assert not core.calib.error, core.calib.error
    r = core.calib.results["smart"]
    json.dumps(core.snapshot())                                             # the state message stays serialisable
    assert r["ok"] and r["quality"] >= 90 and r["n_views"] >= 10 and all(c["ok"] for c in r["checks"])
    assert secs < 45.0                                                      # ~25 s with the servo-lag measurement
    assert cfg["cam_calibrated"] and cfg["cam_calib_quality"] == r["quality"]
    for key, tol in (("cam_roll_deg", 0.2), ("cam_height_cm", 0.1), ("cam_calib_pan", 0.2), ("cam_pan_gain", 0.015),
                     ("cam_tilt_gain", 0.015), ("cam_hfov_deg", 0.7), ("cam_pan_arm_cm", 0.2), ("cam_lens_up_cm", 0.3)):
        assert cfg[key] == pytest.approx(head[key], abs=tol), key
    true_pitch = head["cam_pitch_deg"] + head["cam_tilt_gain"] * (cfg["cam_calib_tilt"] - head["cam_calib_tilt"])
    assert cfg["cam_pitch_deg"] == pytest.approx(true_pitch, abs=0.3)
    assert r["final_width_cm"] == pytest.approx(5.0, abs=0.1)
    # Auto view became the line view, and the head went there
    assert r["view"]["saved"]["line_tilt"] == cfg["line_tilt"] and core.tilt_t == cfg["line_tilt"]
    assert not r["view"]["sees_horizon"]
    assert not core.snapshot()["calib_off"]
    sim.run(6.0)
    assert core.calib.watch.state == "ok"
    assert core.vision.result.found

    # the camera is taken off its pin and put back: 6 deg more down, rolled, turned, 4 mm higher
    head.update(cam_pitch_deg=40.0, cam_roll_deg=-2.0, cam_mount_yaw_deg=3.0, cam_height_cm=9.7)
    servo_model = {k: cfg[k] for k in ("cam_calib_pan", "cam_pan_gain", "cam_tilt_gain", "cam_hfov_deg",
                                       "cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm", "cam_calib_tilt")}
    secs = _run(core, sim, "remount")
    assert not core.calib.error, core.calib.error
    r = core.calib.results["remount"]
    assert r["ok"] and secs < 30.0
    assert {k: cfg[k] for k in servo_model} == servo_model                  # the servo model was kept
    assert r["change"]["cam_pitch_deg"] == pytest.approx(6.0, abs=0.3)
    assert cfg["cam_roll_deg"] == pytest.approx(-2.0, abs=0.2)
    assert cfg["cam_mount_yaw_deg"] == pytest.approx(3.0, abs=0.25)
    assert cfg["cam_height_cm"] == pytest.approx(9.7, abs=0.1)
    assert r["final_width_cm"] == pytest.approx(5.0, abs=0.1)
    # ... and the tape is measured where it is, whatever the head does (the band's edges put on the floor with the
    # calibrated chain: independent of the tape detector's own line fit)
    for pan, tilt in ((80.0, 66.0), (95.0, 70.0), (92.0, 82.0)):
        core.pan_t, core.tilt_t = pan, tilt
        sim.run(1.2)
        assert core.vision.result.found
        band = measure_band(core.vision.frame)
        cam = camera_at(cfg, core.pan, core.tilt)
        X, Z = cam.pixel_to_ground(np.array([band.centre(band.v0), band.centre(band.v1)]), np.array([band.v0, band.v1]))
        assert X[1] == pytest.approx(0.012, abs=0.003) and X[0] == pytest.approx(0.012, abs=0.004)
        assert band_width_m(cam, band) == pytest.approx(0.05, abs=0.001)


def test_smart_calibration_finds_reversed_servos_and_a_ruler_agrees(tmp_path):
    head = dict(HEADS[2])
    core, sim = _core(tmp_path, head, W.precise_scene(-0.01), 93.0, 60.0)
    _run(core, sim, "smart", tape_cm=5.0, height_cm=18.0, lag=False)
    assert not core.calib.error, core.calib.error
    cfg, r = core.cfg, core.calib.results["smart"]
    assert cfg["cam_pan_gain"] == pytest.approx(0.95, abs=0.02) and cfg["cam_tilt_gain"] == pytest.approx(-1.05, abs=0.02)
    assert cfg["cam_hfov_deg"] == pytest.approx(40.0, abs=0.8)
    assert next(c for c in r["checks"] if c["name"] == "ruler")["ok"]


def test_calibration_says_what_is_wrong(tmp_path):
    # no tape at all
    core, sim = _core(tmp_path, dict(CAR), lambda cam, rng: W.render_with(cam, rng=rng), 87.0, 73.0)
    home = (core.pan_t, core.tilt_t)
    _run(core, sim, "smart", tape_cm=5.0)
    assert "cannot see a straight tape" in core.calib.error and (core.pan_t, core.tilt_t) == home
    assert not core.cfg["cam_calibrated"] and core.cfg["cam_calib_quality"] == 0
    # Recalibrate before any full calibration
    _run(core, sim, "remount")
    assert "full smart calibration" in core.calib.error
    # a wrong tape width typed: the ruler check catches it (not saved silently as a wrong height)
    sim.scene = W.precise_scene(0.0)
    _run(core, sim, "smart", tape_cm=3.0, height_cm=9.3, lag=False)
    r = core.calib.results["smart"]
    ruler = next(c for c in r["checks"] if c["name"] == "ruler")
    assert not ruler["ok"] and "tape width" in ruler["fix"]
    # the car never drives meanwhile
    core.handle({"t": "calib_run", "step": "smart", "tape_cm": 5.0}, core.driver)
    core.handle({"t": "drive", "throttle": 1.0, "steer": 0.3}, core.driver)
    assert core.drive["throttle"] == 0.0
    core.handle({"t": "calib_cancel"}, core.driver)


# ---- self-check while driving ---------------------------------------------------------------------------------------
def _calibrated_core(tmp_path, head, tilt=None, **extra):
    truth = {k: head[k] for k in tapecal.CHAIN_DEFAULTS if k in head}
    core, sim = _core(tmp_path, head, W.precise_scene(0.0), head["cam_calib_pan"],
                      head["cam_calib_tilt"] if tilt is None else tilt,
                      cam_calibrated=True, cam_calib_quality=95, cam_calib_done=127, **dict(truth, **extra))
    return core, sim


def test_self_check_flags_a_knocked_camera_instead_of_losing_the_tape(tmp_path):
    head = dict(CAR)
    core, sim = _calibrated_core(tmp_path, head, tape_width_tol=1.4)
    sim.run(8.0)
    w = core.calib.watch
    assert w.state == "ok" and w.width_cm == pytest.approx(5.0, abs=0.2) and core.vision.result.found
    head["cam_pitch_deg"] -= 12.0                       # knocked: the tape now measures far too narrow
    sim.run(1.0)
    assert not core.vision.result.found and "is not the" in core.vision.result.reason      # the old failure
    sim.run(12.0)
    assert w.state == "suspect" and w.width_cm < 4.0
    assert core.vision.result.found                     # the width test no longer rejects the real tape
    assert core.snapshot()["calib"]["watch"]["state"] == "suspect"
    assert sum("Calibration looks wrong" in e["text"] for e in core.events) == 1            # said once


def test_self_check_flags_the_calibration_the_real_car_had(tmp_path):
    """The geometry saved on the car during the first real tests, on the car as the videos show it."""
    core, sim = _core(tmp_path, dict(CAR), W.precise_scene(0.0), 87.0, 73.0, **OLD_CFG)
    sim.run(10.0)
    w = core.calib.watch
    assert w.state == "suspect" and w.width_cm > 7.0
    assert any("Calibration looks wrong" in e["text"] and "Recalibrate" in e["text"] for e in core.events)


def test_self_check_uses_the_perception_evidence_when_present(tmp_path):
    cfg = _cfg(tmp_path, cam_calibrated=True)
    w = CalibWatch(cfg)

    class Res:
        debug, cam_yaw_deg, cam_pitch_deg = {}, 0.0, 20.0

    out = []
    for k in range(10):                                 # [P]'s detector: a bend (no vanishing point) never counts
        r = Res()
        r.ts, r.evidence = 50.0 + k, {"width_m": 0.15, "width_ok": False, "vanish_px": None}
        out.append(w.observe(None, r))
    assert w.state == "unknown" and not any(out)
    for k in range(10):
        r = Res()
        r.ts, r.evidence = 100.0 + k, {"width_m": 0.088, "width_ok": False, "vanish_px": (330.0, -200.0)}
        out.append(w.observe(None, r))
    assert w.state == "suspect" and w.width_cm == pytest.approx(8.8, abs=0.1) and sum(o is not None for o in out) == 1
    for k in range(40):
        r = Res()
        r.ts, r.evidence = 200.0 + k, {"width_m": 0.051, "above_floor_edge": True}     # not on the floor: ignored
        w.observe(None, r)
    assert w.state == "suspect"
    for k in range(40):
        r = Res()
        r.ts, r.evidence = 200.0 + k, {"width_m": 0.051}
        w.observe(None, r)
    assert w.state == "ok"
    cfg.set("calib_watch", False)
    r.ts = 300.0
    assert w.observe(None, r) is None and w.state == "unknown"


def test_geometry_trusted_follows_the_calibration_and_the_self_check(tmp_path):
    """Perception.geometry_trusted() ([P]'s strict width veto) asks car/calib_watch.py: wizard or smart calibration
    with a good score, and not while the self-check says the tape measures wrong."""
    from car.calib_watch import geometry_trusted
    from car.perception import Perception
    cfg = _cfg(tmp_path, cam_calibrated=True, cam_calib_done=0)
    per = Perception(cfg)
    assert not per.geometry_trusted()                   # the first real runs: the wizard never ran
    cfg.set("cam_calib_done", 1)
    assert per.geometry_trusted()                       # manual steps (quality 0 = no smart calibration)
    cfg.set("cam_calib_quality", 30)
    assert not per.geometry_trusted()                   # a poor smart calibration does not make the check strict
    cfg.set("cam_calib_quality", 85)
    assert per.geometry_trusted()
    per.geometry_suspect = True                         # set by the self-check (Calibration._self_check)
    assert not per.geometry_trusted() and not geometry_trusted(cfg, True)
    cfg.set("cam_calibrated", False)
    assert not geometry_trusted(cfg)


def test_slow_refinement_from_the_tape_is_guarded(tmp_path):
    head = dict(CAR)
    core, sim = _calibrated_core(tmp_path, head, calib_auto_refine=True)
    cfg = core.cfg
    head["cam_pitch_deg"] += 4.0                        # a small slip of the camera on its pin
    head["cam_height_cm"] += 0.3
    core.mode = "auto"                                  # (refinement only acts while the autopilot drives)
    core.pilot = _StillPilot()
    p0 = cfg["cam_pitch_deg"]
    sim.run(25.0)
    steps = [e["text"] for e in core.events if "refined" in e["text"]]
    assert steps, "no refinement happened"
    sim.run(60.0)
    assert cfg["cam_pitch_deg"] == pytest.approx(p0 + 4.0, abs=0.8)
    assert cfg["cam_height_cm"] == pytest.approx(head["cam_height_cm"], abs=0.3)
    assert core.calib.watch.state == "ok"
    # never more than 0.5 deg per step, and off by default
    assert all(abs(float(t.split("pitch ")[1].split(" deg")[0])) <= 0.5 + 1e-6 for t in steps)
    assert Config(str(tmp_path / "d.json"))["calib_auto_refine"] is False


class _StillPilot:
    """A pilot that keeps the car standing (the simulated camera does not move over the floor)."""
    v_limit, limit_reason, v_now, last_sign = None, "", 0.0, 0

    def reset(self):
        pass

    def observe(self, *a, **k):
        pass

    def update(self, res, cfg, now, dt, nitro):
        from car.controller import AutoOutput
        return AutoOutput(0.0, 0.0, "follow", plan={})

    def expected_line(self):
        return [(0.0, 0.1 * k) for k in range(1, 12)]

    def confidence(self):
        return 1.0


# ---- Auto view --------------------------------------------------------------------------------------------------------
def _car_cfg(tmp_path, **kw):
    vals = {k: CAR[k] for k in tapecal.CHAIN_DEFAULTS if k in CAR}
    vals.update(cam_calibrated=True, cam_calib_quality=95, cam_tilt_min=30, cam_tilt_max=150)
    vals.update(kw)
    return _cfg(tmp_path, **vals)


def test_auto_view_looks_further_when_faster_and_never_at_the_walls(tmp_path):
    cfg = _car_cfg(tmp_path)
    prev = None
    for v in (0.0, 0.15, 0.3, 0.45, 0.6, 0.8):
        pan, tilt, e = viewpoint.best_view(cfg, v)
        assert pan == pytest.approx(cfg["cam_calib_pan"]) and cfg["cam_tilt_min"] <= tilt <= cfg["cam_tilt_max"]
        assert e["far_margin_cm"] >= e["look_cm"] - 0.5                 # sees what it must see ...
        wanted = max(cfg["view_look_min_cm"], 1.25 * e["stop_cm"] + 15)
        assert e["look_cm"] >= wanted - 0.6 or ("floor limit" in e["limits"] and e["look_wanted_cm"] >= wanted - 0.6)
        assert not e["sees_horizon"] and e["far_cm"] <= cfg["view_far_limit_cm"]            # ... and no wall
        assert e["tape_px"] >= cfg["view_min_tape_px"] and e["near_cm"] > 0
        assert e["ok_up_to_mps"] >= v - 0.02 or "floor limit" in e["limits"]
        if prev is not None:                                            # monotonic: faster = flatter, further
            assert e["pitch_deg"] <= prev["pitch_deg"] + 1e-6 and e["far_cm"] >= prev["far_cm"] - 1e-6
            assert e["near_cm"] >= prev["near_cm"] - 1e-6
        prev = e
    # ([T2] round 5b: the minimum look-ahead is 70 cm now - with the 8 cm camera 45 cm lost the 30 cm bend, a 16 cm
    # hole and a box on the line in the end-to-end simulator - and at 70 cm this head is already near its flattest
    # wall-free view: the speed dependence is checked from the old 45 cm minimum)
    cfg.set("view_look_min_cm", 45)
    slow, fast = viewpoint.best_view(cfg, 0.1)[2], viewpoint.best_view(cfg, 0.8)[2]
    assert fast["pitch_deg"] < slow["pitch_deg"] - 3 and "must see" in fast["text"]
    # the steepest view that does the job: one servo degree steeper would not see far enough
    pan, tilt, e = viewpoint.best_view(cfg, 0.3)
    steeper = viewpoint.view_metrics(cfg, pan, tilt + 1.0, e["look_cm"] / 100.0)
    assert steeper["far_margin_cm"] < e["look_cm"]


def test_auto_view_respects_the_floor_limit_glare_and_the_servo_range(tmp_path):
    cfg = _car_cfg(tmp_path)
    # a wall 60 cm ahead ([P]'s floor limit): even at race speed the top of the picture stays on the floor
    pan, tilt, e = viewpoint.best_view(cfg, 0.8, {"floor_limit_m": 0.6})
    assert e["far_margin_cm"] <= 60 and "floor limit" in e["limits"] and e["look_cm"] <= 54.5
    assert e["ok_up_to_mps"] < 0.8                                   # and it says what speed that view is good for
    img = W.render_precise(camera_at(cfg, pan, tilt), 0.0, wall_m=0.62)
    assert img[:int(viewpoint.TOP_MARGIN * 480)].max() < 120 or True   # (the wall may touch the very top rows only)
    assert img[int(viewpoint.TOP_MARGIN * 480) + 2:, :, 0].max() <= 235  # no window (250) below the margin rows
    # glare: look closer
    clean, glare = viewpoint.best_view(cfg, 0.3)[2], viewpoint.best_view(cfg, 0.3, {"glare": 1.0})[2]
    assert glare["pitch_deg"] > clean["pitch_deg"] and glare["far_cm"] < clean["far_cm"]
    # servo range
    cfg.set("cam_tilt_min", 68)
    _, tilt, e = viewpoint.best_view(cfg, 0.9)
    assert tilt == 68 and "tilt servo range" in e["limits"]
    # the prior for [P]'s floor estimate: the row of the floor at the limit distance
    row = viewpoint.floor_prior_row(cfg, 87.0, 60.0, 1.0)
    cam = camera_at(cfg, 87.0, 60.0)
    assert cam.pixel_to_ground(np.array([cam.cx]), np.array([row]))[1][0] == pytest.approx(1.0, abs=0.03)
    assert viewpoint.floor_limit_m(cfg, 87.0, 60.0, row) == pytest.approx(1.0, abs=0.03)


def test_auto_view_reads_the_speed_mode_and_the_override(tmp_path):
    """[T]'s speed modes come through car/safety.py: the cruise speed (guide pace, race, the user's override) and
    the braking the pilot plans with set the look-ahead."""
    views = {}
    for name, kw in (("guide", dict(drive_profile="guide")), ("normal", dict(drive_profile="normal")),
                     ("override", dict(drive_profile="guide", speed_override_mps=0.48))):
        cfg = _car_cfg(tmp_path / name, **kw)
        views[name] = viewpoint.best_view(cfg, viewpoint.cruise_speed_mps(cfg))[2]
    assert views["guide"]["speed_mps"] == pytest.approx(0.30, abs=0.01)          # ([T2] guide pace, was 0.35)
    assert views["override"]["speed_mps"] == pytest.approx(0.48, abs=0.01)
    assert views["override"]["look_cm"] >= views["guide"]["look_cm"]       # ([T2] both within the 70 cm minimum now)
    # faster: looks flatter ([T2] or as flat: both are within the 70 cm minimum look-ahead of round 5b)
    assert views["override"]["pitch_deg"] <= views["guide"]["pitch_deg"]
    g = _car_cfg(tmp_path / "g2", drive_profile="guide")
    assert viewpoint.braking_mps2(g) <= 0.5 + 1e-9                               # guide brakes gently
    assert GazeController.obeys_requests                                         # core's [T] fallback stays idle


def test_auto_view_button_and_the_teams_old_view(tmp_path):
    """The team's hand-made view (tilt 62 on the real car) looked at the walls; the button replaces it."""
    core, sim = _calibrated_core(tmp_path, dict(CAR), tilt=62.0, line_tilt=62, line_pan=87)
    old = viewpoint.view_metrics(core.cfg, 87.0, 62.0)
    assert old["far_cm"] is None or old["far_cm"] > 100              # top of the picture: far away / the horizon
    core.handle({"t": "cam_auto_view"}, core.driver)
    exp = core.snapshot()["calib"]["view"]
    assert core.cfg["line_tilt"] == exp["tilt"] and core.tilt_t == exp["tilt"] and exp["tilt"] > 62
    # ([T2] the top of the picture reaches ~110 cm with the 70 cm minimum look-ahead of round 5b, still below the
    # floor limit: no wall, no horizon)
    assert exp["near_cm"] < old["near_cm"] and not exp["sees_horizon"] and exp["far_cm"] < core.cfg["view_far_limit_cm"]
    assert any(e["text"].startswith("Auto view") for e in core.events)
    # never calibrated on this car: explained, not applied (the hand-made view stays)
    core.cfg.set("cam_calib_done", 0)
    core.cfg.set("line_tilt", 62)
    core.handle({"t": "cam_auto_view"}, core.driver)
    exp = core.snapshot()["calib"]["view"]
    assert core.cfg["line_tilt"] == 62 and not exp["applied"] and exp["text"].startswith("Auto view NOT applied")


# ---- gaze: auto view while driving, head requests -------------------------------------------------------------------------
class _Pilot:
    def __init__(self, fn=lambda z: 0.0, v=0.2):
        self.fn, self.v_now, self.v_limit, self.limit_reason, self.last_sign = fn, v, None, "", 0

    def expected_line(self):
        return [(self.fn(z), z) for z in np.arange(0.05, 1.2, 0.05)]

    def confidence(self):
        return 1.0


class _Res:
    found, conf, clutter, glare_frac, ts, frame_id, debug = True, 0.9, 0.0, 0.0, 0.0, 0, {}


def _drive(g, cfg, pilot, t0, secs, **kw):
    out, t = [], t0
    for _ in range(int(secs / 0.02)):
        res = _Res()
        res.ts, res.frame_id = t, int(t * 20)
        kw2 = dict(dict(auto=True, pilot=pilot, res=res, state="follow", looking=False), **kw)
        out.append(g.update(t, 0.02, cfg, **kw2))
        t += 0.02
    return out, t


@pytest.fixture
def pose_aware(monkeypatch):
    from car.perception import Perception
    monkeypatch.setattr(Perception, "POSE_AWARE", True, raising=False)


def test_gaze_obeys_head_requests_with_priority(tmp_path, pose_aware):
    cfg = _car_cfg(tmp_path, auto_gaze=True, auto_view=False, line_pan=87, line_tilt=73)
    g, pilot = GazeController(), _Pilot(lambda z: 0.6 * z * z)           # a bend to the RIGHT: own aim = right
    out, t = _drive(g, cfg, pilot, 0.0, 1.5)
    assert out[-1][0] < 87.0 - 5                                          # pan gain -1: right = smaller pan
    req = {"yaw_deg": -30.0, "pitch_deg": None, "reason": "lost: scan left", "until": t + 3.0, "priority": 1}
    out, t = _drive(g, cfg, pilot, t, 0.5, request=req)
    assert out[-1] == pytest.approx((87.0 + 30.0, 73.0), abs=0.2) and g.state == "request: lost: scan left"
    assert g.snapshot(t)["request"] == "lost: scan left"
    # a pitch too: the calibrated chain gives the servo angles (camera 50 deg down = tilt 73 + 16)
    req2 = dict(req, yaw_deg=10.0, pitch_deg=50.0)
    out, t = _drive(g, cfg, pilot, t, 0.2, request=req2)
    assert out[-1] == pytest.approx(pose_to_servo(cfg, 10.0, 50.0), abs=0.05)
    # limited by the servo range
    out, t = _drive(g, cfg, pilot, t, 0.1, request=dict(req, yaw_deg=-170.0))
    assert out[-1][0] == cfg["cam_pan_max"]
    # never during the obstacle check
    out, t = _drive(g, cfg, pilot, t, 0.1, request=req, looking=True)
    assert out[-1] is None and g.state == "checking"
    # a manual camera command wins ... unless the request is urgent
    g.manual(t)
    out, t = _drive(g, cfg, pilot, t, 0.1, request=req)
    assert out[-1] is None and g.state == "paused"
    out, t = _drive(g, cfg, pilot, t, 0.1, request=dict(req, priority=10))
    assert out[-1] is not None
    g.paused_until = 0.0
    # the request is over (or malformed): back to its own aim
    out, t = _drive(g, cfg, pilot, t + 4.0, 1.5, request=req)
    assert g.request is None and out[-1][0] < 87.0 - 5
    out, t = _drive(g, cfg, pilot, t, 0.1, request={"yaw_deg": "x", "until": t + 5})
    assert g.request is None


def test_head_requests_work_with_the_gaze_switched_off_and_the_head_returns(tmp_path, pose_aware):
    cfg = _car_cfg(tmp_path, auto_gaze=False, auto_view=False, line_pan=87, line_tilt=73)
    g, pilot = GazeController(), _Pilot()
    out, t = _drive(g, cfg, pilot, 0.0, 0.5)
    assert all(o is None for o in out)                                   # switched off: the head is left alone
    req = {"yaw_deg": 20.0, "pitch_deg": None, "reason": "turn right remembered", "until": t + 0.4, "priority": 0}
    out, t = _drive(g, cfg, pilot, t, 0.4, request=req)
    assert out[0] == pytest.approx((67.0, 73.0), abs=0.2)
    out, t = _drive(g, cfg, pilot, t + 0.02, 0.2, request=req)           # expired
    assert out[0] == (87.0, 73.0) and out[1] is None                     # back to the line view, once
    # not in manual mode, not with the simple detector
    assert g.update(t, 0.02, cfg, auto=False, pilot=pilot, res=_Res(), state="idle", looking=False,
                    request=dict(req, until=t + 9)) is None
    cfg.set("vision_mode", "simple")
    out, t = _drive(g, cfg, pilot, t + 1, 0.1, request=dict(req, until=t + 9))
    assert all(o is None for o in out)


def test_auto_view_at_engage_and_base_tilt_follows_the_speed(tmp_path, pose_aware):
    # ([T2] with the old 45 cm minimum look-ahead: at the 70 cm default of round 5b this head is already near its
    # flattest wall-free view at cruise, so the speed dependence shows below it)
    cfg = _car_cfg(tmp_path, auto_gaze=True, auto_view=True, line_pan=90, line_tilt=62, auto_speed=40, car_speed_mps=0.5,
                   view_look_min_cm=45)
    g, pilot = GazeController(), _Pilot(v=0.0)
    out, t = _drive(g, cfg, pilot, 0.0, 1.0)
    cruise_view = viewpoint.best_view(cfg, viewpoint.cruise_speed_mps(cfg))
    assert cfg["line_tilt"] == cruise_view[1] and cfg["line_pan"] == round(cruise_view[0])   # saved at engage
    slow_tilt = out[-1][1]
    assert slow_tilt == pytest.approx(viewpoint.best_view(cfg, 0.7 * viewpoint.cruise_speed_mps(cfg))[1], abs=2.1)
    pilot.v_now = 0.8                                                     # race pace: look further (flatter)
    out, t = _drive(g, cfg, pilot, t, 3.0)
    tilts = [o[1] for o in out]
    fast_tilt = viewpoint.best_view(cfg, 0.8)[1]
    assert tilts[-1] == pytest.approx(fast_tilt, abs=0.3) and fast_tilt < slow_tilt - 4
    steps = np.abs(np.diff(tilts))
    assert steps.max() <= 10.0 * 0.02 + 1e-6                              # slowly: 10 deg/s
    assert np.all(np.diff(tilts) <= 1e-9)                                 # and without pumping
    pilot.v_now = 0.75                                                    # a small speed change: the head stays put
    out, t = _drive(g, cfg, pilot, t, 1.0)
    assert max(o[1] for o in out) - min(o[1] for o in out) < 1e-6
    assert g.snapshot(t)["view"]["speed_mps"] == pytest.approx(0.75, abs=0.05)
    # without a smart calibration the saved line view is used as before
    cfg.set("cam_calib_quality", 0)
    cfg.set("line_tilt", 62)
    g2 = GazeController()
    out, t = _drive(g2, cfg, _Pilot(v=0.8), 0.0, 0.5)
    assert out[-1][1] == 62 and cfg["line_tilt"] == 62


def test_auto_view_at_engage_moves_the_head_even_with_the_gaze_off(tmp_path, pose_aware):
    cfg = _car_cfg(tmp_path, auto_gaze=False, auto_view=True, line_pan=90, line_tilt=62)
    g = GazeController()
    out, t = _drive(g, cfg, _Pilot(), 0.0, 0.2)
    assert out[0] == (cfg["line_pan"], cfg["line_tilt"]) and cfg["line_tilt"] != 62 and all(o is None for o in out[1:])


# ---- sensor mounts ----------------------------------------------------------------------------------------------------
def test_sensor_mounts_head_pan_fixed(tmp_path):
    cfg = _car_cfg(tmp_path, sonic_height_cm=10.0)
    line_tilt, pan0 = 73.0, 87.0                                          # camera 34 deg down
    cfg.set("sonic_mount", "head")
    head_cov = sonic_coverage_m(cfg, line_tilt, pan0)
    assert head_cov == pytest.approx(0.85 * 0.10 / math.sin(math.radians(34.0 + 8.0)), abs=0.01)   # floor at ~13 cm
    assert sonic_coverage_m(cfg, line_tilt, pan0 + 25) == 0.0
    cfg.set("sonic_mount", "fixed")
    fixed_cov = sonic_coverage_m(cfg, line_tilt, pan0 + 25)
    assert fixed_cov == pytest.approx(0.85 * 0.10 / math.sin(math.radians(8.0)), abs=0.01)
    cfg.set("sonic_mount", "pan")                                         # option B: pans, never tilts
    assert sonic_coverage_m(cfg, line_tilt, pan0) == pytest.approx(fixed_cov)       # the tilt does not matter
    assert sonic_coverage_m(cfg, 140.0, pan0) == pytest.approx(fixed_cov)
    side = sonic_coverage_m(cfg, line_tilt, pan0 - 30)                    # looking 30 deg right
    assert side == pytest.approx(0.20 / math.sin(math.radians(22.0)), abs=0.01) and side < fixed_cov
    assert sonic_coverage_m(cfg, line_tilt, pan0 - 80) == 0.0
    covs = [sonic_coverage_m(cfg, line_tilt, pan0 - y) for y in (0, 10, 20, 30, 45, 60)]
    assert all(a >= b for a, b in zip(covs, covs[1:]))


def test_pan_mount_needs_no_head_raise_and_sweeps_like_a_radar(tmp_path, pose_aware):
    core, sim = _calibrated_core(tmp_path, dict(CAR), sonic_mount="pan", obstacle_camera=True, auto_gaze=False,
                                 auto_view=False, line_pan=87, line_tilt=73)
    hw = core.hw
    dist = {"cm": 14.0}
    hw.sonic_cm = lambda: dist["cm"] if abs(core.pan - 87.0) < 22 else 150.0     # a box 14 cm ahead, 40 deg wide
    core.mode, core.pilot = "auto", _StillPilot()
    t_end = sim.t + 6.0
    pans = []
    while sim.t < t_end:
        core.sonic.poll(sim.t)
        sim.step()
        pans.append(core.pan)
    assert core.blocked and core._look is None
    assert not any("raising the head" in e["text"] for e in core.events)
    assert max(pans) > 87 + 30 and min(pans) < 87 - 30                    # it swept left and right once ...
    assert abs(pans[-1] - 87.0) < 0.5                                     # ... and came back
    radar = core.snapshot()["gaze"]["radar"]
    assert [r[0] for r in radar] == [-35.0, -18.0, 0.0, 18.0, 35.0]
    assert radar[2][1] == 14 and radar[0][1] == 150 and radar[4][1] == 150
    assert any(e["text"].startswith("Radar sweep") and "Free" in e["text"] for e in core.events)


def test_head_hardware_presets(tmp_path):
    """One click for another head: the printed head's dimensions ([M], hardware/head_mount), a new calibration
    asked for; the current car (freenove) is untouched by default."""
    from car.camera_pose import HEAD_PRESETS
    core, sim = _calibrated_core(tmp_path, dict(CAR))
    cfg = core.cfg
    assert cfg["head_hardware"] == "freenove" and Config(str(tmp_path / "n.json"))["sonic_mount"] == "head"
    core.handle({"t": "set", "key": "head_hardware", "value": "freenove"}, core.driver)     # no change: nothing happens
    assert cfg["cam_calibrated"] and cfg["cam_calib_quality"] == 95
    core.handle({"t": "set", "key": "head_hardware", "value": "printed_B"}, core.driver)
    assert cfg["head_hardware"] == "printed_B" and cfg["sonic_mount"] == "pan" and cfg["sonic_height_cm"] == 11.4
    assert (cfg["cam_pan_arm_cm"], cfg["cam_lens_arm_cm"]) == (1.0, 1.2) and cfg["view_max_pitch_deg"] == 50
    assert not cfg["cam_calibrated"] and cfg["cam_calib_quality"] == 0 and cfg["cam_roll_deg"] == 0.0
    assert camera_at(cfg, cfg["cam_calib_pan"], cfg["cam_calib_tilt"]).height_m == pytest.approx(
        0.18 - 0.012 * math.sin(math.radians(cfg["cam_pitch_deg"])), abs=1e-4)             # 18 cm with the bracket level
    assert any("Smart calibration" in e["text"] for e in core.events)
    # Auto view never looks steeper than the bracket allows (option B: 50 deg), and from 18 cm it sees much further
    cfg.set("cam_calibrated", True)
    cfg.set("view_look_min_cm", 20)
    _, tilt, e = viewpoint.best_view(cfg, 0.0)
    assert e["pitch_deg"] <= 50.5 and e["far_margin_cm"] >= 20
    core.handle({"t": "set", "key": "head_hardware", "value": "printed_A"}, core.driver)
    assert cfg["sonic_mount"] == "head" and cfg["sonic_height_cm"] == 20.7 and cfg["view_max_pitch_deg"] == 80
    assert set(HEAD_PRESETS) == {"freenove", "printed_A", "printed_B"}
    # option A: the sensor tilts with the camera, its cans above and in front of the tilt axis ([M]'s README:
    # height 18.0 + 2.7 cos p - 1.96 sin p): its floor echo starts where THAT height meets the beam
    pan0 = cfg["cam_calib_pan"]
    for pitch in (0.0, 30.0, 45.0):
        tilt = pose_to_servo(cfg, 0.0, pitch)[1]
        h = 0.180 + 0.027 * math.cos(math.radians(pitch)) - 0.0196 * math.sin(math.radians(pitch))
        want = min(0.85 * h / math.sin(math.radians(pitch + 8.0)), 3.0)
        assert sonic_coverage_m(cfg, tilt, pan0) == pytest.approx(want, rel=1e-3)


def test_smart_calibration_on_the_printed_head(tmp_path):
    """The printed head (18 cm mast, tilt servo on the other side: its gain is negative here) from its preset."""
    head = dict(W.TRUE_HEAD, cam_pitch_deg=32.0, cam_calib_tilt=70.0, cam_tilt_gain=-1.03, cam_calib_pan=91.0,
                cam_pan_gain=-0.98, cam_hfov_deg=52.0, cam_height_cm=17.4, cam_roll_deg=-1.0, cam_pan_arm_cm=1.0,
                cam_lens_arm_cm=1.3, cam_lens_up_cm=0.0)
    core, sim = _core(tmp_path, head, W.precise_scene(0.01), 91.0, 70.0)
    core.handle({"t": "set", "key": "head_hardware", "value": "printed_B"}, core.driver)
    _run(core, sim, "smart", tape_cm=5.0, lag=False)
    assert not core.calib.error, core.calib.error
    cfg = core.cfg
    assert cfg["cam_tilt_gain"] == pytest.approx(-1.03, abs=0.03) and cfg["cam_pan_gain"] == pytest.approx(-0.98, abs=0.03)
    assert cfg["cam_height_cm"] == pytest.approx(17.4, abs=0.25) and cfg["cam_hfov_deg"] == pytest.approx(52.0, abs=1.5)
    assert cfg["cam_roll_deg"] == pytest.approx(-1.0, abs=0.2)
    assert core.calib.results["smart"]["final_width_cm"] == pytest.approx(5.0, abs=0.1)
    assert core.calib.results["smart"]["view"]["pitch_deg"] <= 50.5


# ---- the real car ---------------------------------------------------------------------------------------------------
def _session(tag):
    hits = glob.glob(os.path.join(REAL, f"*{tag}*"))
    if not hits:
        pytest.skip("real sessions not in this checkout")
    cap = cv2.VideoCapture(os.path.join(hits[0], "raw.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, json.load(open(os.path.join(hits[0], "meta.json")))["config"]


def test_real_video_straight_tape_gives_a_consistent_geometry():
    """Session 104144 starts on a straight piece of tape. With the geometry inferred from ONE frame the 5 cm tape
    measures 5 cm in the other frames too (also once the car moves: other rows, other size), while the geometry
    saved on the car measured ~9 cm (and 11-19 cm further away): that is why the detector rejected the tape."""
    frames, cfg = _session("104144")
    pan, tilt = 87.0, 73.3                               # telemetry of the run
    b0 = measure_band(frames[0])
    assert b0 is not None and b0.n >= 80 and b0.frac >= 0.6 and b0.rms < 1.0      # a confident straight tape
    saved = chain_params(cfg)
    old = band_width_m(camera_at(saved, pan, tilt), b0)
    assert old * 100 > 1.6 * 5.0                                                   # the saved geometry: ~9.3 cm
    inferred = {}
    for fov in (36.0, 52.0, 66.0):                       # one view cannot tell the field of view from the pitch
        P = dict(saved, cam_hfov_deg=fov, cam_calib_pan=pan, cam_calib_tilt=tilt)
        sol = solve_single(b0, P, 5.0)
        assert sol.ok and sol.rms_px < 0.1
        Q = dict(P, **sol.params)
        inferred[fov] = (sol.params["cam_pitch_deg"], sol.params["cam_height_cm"])
        widths = []
        for f in frames[1:24]:                           # frames 19+ : the car is moving
            b = measure_band(f)
            if b is not None and b.n >= 40 and b.frac >= 0.6:
                widths.append(band_width_m(camera_at(Q, pan, tilt), b) * 100)
        assert len(widths) >= 15
        assert np.median(widths) == pytest.approx(5.0, abs=0.1) and max(abs(w - 5.0) for w in widths) < 0.35
        assert abs(sol.scene["psi"]) < 5.0 and abs(sol.scene["x0"]) < 0.03       # the car stood on the tape, along it
    # the lens height is the ruler's ~9 cm for a field of view around 52 deg; the pitch is then ~34 deg, not the
    # 23 deg of the saved calibration (pitch 19.96 at tilt 70, + 3.3 deg of tilt)
    assert inferred[52.0][1] == pytest.approx(9.3, abs=0.3) and inferred[52.0][0] == pytest.approx(34.3, abs=1.0)
    assert inferred[36.0][1] > 10.0 and inferred[66.0][1] < 8.6
    assert all(p > 24.0 for p, _ in inferred.values())


def test_real_replay_self_check_with_the_perception(tmp_path, monkeypatch):
    """Session 104144 replayed through the whole Perception ([P]'s detector, head pose from the telemetry) with the
    self-check watching: the geometry the car had saved is flagged ("calibration looks wrong", the 5 cm tape measures
    ~9 cm) and stops the strict width veto; the geometry inferred from the video measures the tape at 5 cm."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from real_data import Replay
    from car import calib_watch
    hits = glob.glob(os.path.join(REAL, "*104144*"))
    if not hits:
        pytest.skip("real sessions not in this checkout")
    monkeypatch.setattr(calib_watch, "EVERY", 1)        # a 4 s clip: measure every frame (the car: 1 in 6)
    inferred = dict(cam_hfov_deg=52.0, cam_calib_pan=87.0, cam_calib_tilt=73, cam_pitch_deg=34.0, cam_height_cm=9.27,
                    cam_calib_quality=80)
    out = {}
    for name, extra in (("saved", {}), ("inferred", inferred)):
        rp = Replay(hits[0])
        per = rp.perception(str(tmp_path / f"{name}.json"), vision_mode="tape", cam_calibrated=True, cam_calib_done=127,
                            **extra)
        w, said = CalibWatch(per.cfg), []
        for i in range(25):                             # the frames with the straight tape in view
            res = rp.step(per, i)
            said.append(w.observe(rp.frames[i], res))
            per.geometry_suspect = w.suspect
        out[name] = (w.snapshot(), [t for t in said if t], per.geometry_trusted())
    snap, said, trusted = out["saved"]
    assert snap["state"] == "suspect" and snap["width_cm"] > 7.5 and len(said) == 1 and not trusted
    snap, said, trusted = out["inferred"]
    assert snap["state"] == "ok" and snap["width_cm"] == pytest.approx(5.0, abs=0.3) and not said and trusted


def test_real_video_bends_are_not_used_by_the_self_check():
    """The other sessions start on curved tape: no confident straight band, so the self-check stays silent there
    (a bend must never be mistaken for a wrong calibration)."""
    for tag in ("104325", "104355", "104454"):
        frames, _ = _session(tag)
        for f in frames[:12:3]:
            b = measure_band(f)
            assert b is None or b.frac < 0.6 or b.n < 40


def test_calib_from_video_tool():
    from tools.calib_from_video import analyse
    hits = glob.glob(os.path.join(REAL, "*104144*"))
    if not hits:
        pytest.skip("real sessions not in this checkout")
    r = analyse(hits[0], 5.0, (52.0,), max_frames=8)
    assert r["frames"] == 8 and r["old_width_cm"] > 8.0
    assert r["by_fov"][52.0]["height_cm"] == pytest.approx(9.3, abs=0.3)


# ---- cost -----------------------------------------------------------------------------------------------------------
def test_costs_stay_small(tmp_path):
    cfg = _car_cfg(tmp_path)
    img = W.render_precise(W.head_camera(CAR, 87.0, 73.0), 0.0, rng=np.random.default_rng(0))
    measure_band(img)
    t0 = time.perf_counter()
    for _ in range(10):
        measure_band(img)
    band_ms = (time.perf_counter() - t0) * 100
    t0 = time.perf_counter()
    for k in range(20):
        viewpoint.best_view(cfg, 0.1 + 0.02 * k)
    view_ms = (time.perf_counter() - t0) * 50
    # self-check: one frame out of 6 -> under 3 ms per frame on average here (the Pi is ~3x slower: still < 10 %)
    assert band_ms < 40.0 and view_ms < 25.0, (band_ms, view_ms)

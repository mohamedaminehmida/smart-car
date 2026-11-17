"""Pose-aware geometry ([B]): the camera on its pan-tilt head, and perception that stays right while the head moves."""
import dataclasses
import math
import threading

import numpy as np
import pytest

import sim_world as W
from car.camera_pose import (CameraPose, ServoHistory, camera_for_pose, lens_offset, pose_to_servo,
                             reference_pose, servo_to_pose)
from car.config import Config
from car.geometry import CameraModel
from car.perception import Perception
from car.ranging import sonic_coverage_m

POSES = [(y, p) for y in (-40.0, -15.0, 0.0, 10.0, 35.0) for p in (5.0, 20.0, 45.0, 70.0)]


def _cfg(tmp_path, **kw):
    cfg = Config(str(tmp_path / "c.json"))
    for k, v in kw.items():
        cfg.set(k, v)
    return cfg


# ---- CameraModel with yaw, pitch and a displaced lens ------------------------------------------------------------
@pytest.mark.parametrize("yaw,pitch", POSES)
def test_floor_pixel_round_trips(yaw, pitch):
    cam = CameraModel(hfov_deg=66, height_m=0.13, pitch_deg=pitch, yaw_deg=yaw, lens_x_m=0.012, lens_z_m=-0.007)
    u, v = np.meshgrid(np.linspace(0, 639, 9), np.linspace(0, 479, 7))
    X, Z = cam.pixel_to_ground(u.ravel(), v.ravel())
    ok = np.isfinite(Z)
    assert ok.any()
    uv = cam.ground_to_pixel(X[ok], Z[ok])
    assert np.allclose(uv[:, 0], u.ravel()[ok], atol=1e-6) and np.allclose(uv[:, 1], v.ravel()[ok], atol=1e-6)
    # the other way round, for floor points in front of the lens
    gx, gz = np.meshgrid(np.linspace(-0.5, 0.5, 11), np.linspace(0.05, 1.5, 11))
    front = cam.ground_depth(gx.ravel(), gz.ravel()) > 0.01
    uv = cam.ground_to_pixel(gx.ravel()[front], gz.ravel()[front])
    X2, Z2 = cam.pixel_to_ground(uv[:, 0], uv[:, 1])
    assert np.allclose(X2, gx.ravel()[front], atol=1e-9) and np.allclose(Z2, gz.ravel()[front], atol=1e-9)


@pytest.mark.parametrize("yaw,pitch", POSES)
def test_ray_project_height_and_birdseye_agree(yaw, pitch):
    cam = CameraModel(hfov_deg=60, height_m=0.12, pitch_deg=pitch, yaw_deg=yaw, lens_x_m=-0.01, lens_z_m=0.02)
    # a point on a box face 0.3 m ahead, 6 cm up: project, then recover its height from the pixel
    P = np.array([[0.05, 0.06, 0.30]])
    uv, depth = cam.project(P)
    if depth[0] > 0:
        assert cam.height_at(uv[0, 0], uv[0, 1], 0.30) == pytest.approx(0.06, abs=1e-9)
        d = cam.ray(uv[0, 0], uv[0, 1])
        assert np.allclose(np.cross(d, P[0] - cam.C()), 0, atol=1e-9)     # the ray goes through the point
    # the bird's-eye homography maps the floor exactly like ground_to_pixel, even when part of it is behind
    Hm, (w, h) = cam.birdseye_homography((-0.5, 0.5), (0.1, 1.2), 100)
    gx, gz = np.array([-0.3, 0.0, 0.25, 0.4]), np.array([0.2, 0.5, 0.9, 1.1])
    uv = cam.ground_to_pixel(gx, gz)
    top = (np.linalg.inv(Hm) @ np.c_[(gx + 0.5) * 100, (1.2 - gz) * 100, np.ones(4)].T).T
    assert np.allclose(top[:, :2] / top[:, 2:], uv, atol=1e-6)


def test_yaw_and_pitch_signs():
    straight = CameraModel(pitch_deg=20)
    right = CameraModel(pitch_deg=20, yaw_deg=15)
    (u0, v0), = straight.ground_to_pixel(np.array([0.0]), np.array([0.5]))
    (u1, _), = right.ground_to_pixel(np.array([0.0]), np.array([0.5]))
    assert u0 == pytest.approx(straight.cx) and u1 < straight.cx - 50      # looking right: the axis moves left
    down = CameraModel(pitch_deg=35)
    (_, v2), = down.ground_to_pixel(np.array([0.0]), np.array([0.5]))
    assert v2 < v0                                                          # looking down: the point moves up
    assert right.horizon_v() == pytest.approx(straight.horizon_v())         # (pan does not move the horizon)


def test_birdseye_valid_excludes_the_floor_behind_the_lens():
    cam = CameraModel(hfov_deg=66, height_m=0.12, pitch_deg=20, yaw_deg=40)
    valid = cam.birdseye_valid((-0.6, 0.6), (0.1, 1.2), 50)
    X = -0.6 + (np.arange(valid.shape[1]) + 0.5) / 50
    Z = 1.2 - (np.arange(valid.shape[0]) + 0.5) / 50
    depth = cam.ground_depth(X[None, :], Z[:, None])
    assert valid.any() and not (valid & (depth <= 0)).any()
    assert not valid[-1, 0]                              # near-left floor: behind a head looking 40 deg right


# ---- the servo -> pose mapping and the lever arm --------------------------------------------------------------------
def test_servo_pose_round_trip_and_lever_arm(tmp_path):
    cfg = _cfg(tmp_path, cam_pitch_deg=25, cam_calib_tilt=110, cam_tilt_gain=-1.1, cam_calib_pan=95, cam_pan_gain=0.9,
               cam_lens_arm_cm=2.5, cam_pan_arm_cm=1.0)
    for pan, tilt in ((70, 100), (95, 110), (120, 125)):
        pose = servo_to_pose(cfg, pan, tilt)
        assert pose_to_servo(cfg, pose.yaw_deg, pose.pitch_deg) == pytest.approx((pan, tilt))
    assert servo_to_pose(cfg, 95, 110) == CameraPose(0.0, 25.0)
    assert lens_offset(cfg, CameraPose(0.0, 25.0)) == pytest.approx((0, 0, 0))
    # independent construction: pan axis at the origin, tilt axis 1 cm ahead, lens 2.5 cm along the optical axis
    for yaw, pitch in ((30.0, 25.0), (-20.0, 45.0), (0.0, 10.0)):
        def lens(y, p):
            y, p = math.radians(y), math.radians(p)
            fwd = np.array([math.sin(y), 0.0, math.cos(y)])
            axis = np.array([math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)])
            return 0.01 * fwd + 0.025 * axis
        want = lens(yaw, pitch) - lens(0.0, 25.0)
        dx, dy, dz = lens_offset(cfg, CameraPose(yaw, pitch))
        assert (dx, dy, dz) == pytest.approx(tuple(want), abs=1e-12)
    cam = camera_for_pose(cfg, CameraPose(30.0, 45.0))
    assert cam.height_m == pytest.approx(float(cfg["cam_height_cm"]) / 100 + lens_offset(cfg, CameraPose(30, 45))[1])


def test_servo_history_is_safe_across_threads():
    hist, errors, stop = ServoHistory(keep_s=0.5), [], threading.Event()

    def writer():
        t = 0.0
        while not stop.is_set():
            t += 0.001
            hist.record(t, 90 + t, 100 - t)

    th = threading.Thread(target=writer)
    th.start()
    try:
        for _ in range(3000):
            try:
                hist.at(1e9, 0.08)
            except Exception as e:      # "deque mutated during iteration" before the lock
                errors.append(e)
    finally:
        stop.set()
        th.join()
    assert not errors


def test_head_mounted_sensor_follows_the_calibrated_head(tmp_path):
    cfg = _cfg(tmp_path, sonic_mount="head", cam_calib_pan=100, cam_pan_gain=-1.0, cam_calib_tilt=90,
               cam_tilt_gain=-1.0, cam_pitch_deg=20)
    # (arguments: tilt, pan)
    assert sonic_coverage_m(cfg, 90, 100) > 0                    # pan 100 is straight ahead now
    assert sonic_coverage_m(cfg, 90, 130) == 0.0                 # 30 deg to the side
    assert sonic_coverage_m(cfg, 100, 100) > sonic_coverage_m(cfg, 90, 100)   # reversed tilt: 100 looks HIGHER


# ---- perception with the head moving --------------------------------------------------------------------------------
def _scene(cam, heading_deg):
    """A straight tape through the floor point seen at the image centre, at this heading (car frame)."""
    xc, zc = (float(a) for a in cam.pixel_to_ground(320.0, 360.0))
    t = math.tan(math.radians(heading_deg))
    z = np.arange(-0.5, 3.0, 0.01)
    return np.stack([xc + t * (z - zc), z], 1), (xc - t * zc, t)


def _x_at(points, z, lo=0.08):
    P = np.asarray(points, float)
    P = P[(P[:, 1] > z - lo) & (P[:, 1] < z + lo)]
    assert len(P) >= 2, "no detection near that distance"
    b, a = np.polyfit(P[:, 1], P[:, 0], 1)
    return a + b * z


@pytest.mark.parametrize("mode", ["tape", "birdseye"])
@pytest.mark.parametrize("yaw", [-30.0, -15.0, 0.0, 15.0, 30.0])
@pytest.mark.parametrize("pitch", [12.0, 25.0, 40.0])
def test_tape_in_the_car_frame_whatever_the_head_does(tmp_path, mode, yaw, pitch):
    cfg = _cfg(tmp_path, vision_mode=mode, cam_hfov_deg=W.CAMERA.hfov_deg, cam_height_cm=W.CAMERA.height_m * 100,
               cam_lens_arm_cm=0.0, cam_pan_arm_cm=0.0)
    perc = Perception(cfg)
    perc.pose_at = lambda ts: CameraPose(yaw, pitch)
    cam = dataclasses.replace(W.CAMERA, yaw_deg=yaw, pitch_deg=pitch)
    path, (x0, slope) = _scene(cam, 0.6 * yaw)
    with W.using_camera(cam):
        frame = W.render(path, (0.0, 0.0, 0.0), False, np.random.default_rng(1), colour=W.BEIGE)
    res = perc.process(frame, 5.0, 1)
    assert res.found, res.reason
    assert (res.cam_yaw_deg, res.cam_pitch_deg) == (yaw, pitch)
    pts = res.path_m or res.points_m
    z = 0.40 if pitch < 35 else 0.30            # (a 40 deg camera sees the floor up to ~45 cm)
    assert _x_at(pts, z) == pytest.approx(x0 + slope * z, abs=0.01)
    assert res.heading_deg == pytest.approx(0.6 * yaw, abs=2.0)


def test_offset_stays_put_while_the_head_moves_with_a_lever_arm(tmp_path):
    """The real head: lens 2 cm in front of the tilt axis, tilt axis 0.5 cm in front of the pan axis. The same
    floor seen from five head poses gives the same line in the car frame."""
    head = dict(W.TRUE_HEAD)
    cfg = _cfg(tmp_path, **head)
    perc = Perception(cfg)
    path = np.stack([np.full(350, 0.03), np.arange(-0.5, 3.0, 0.01)], 1)       # 3 cm right of the axis
    xs, wrong = [], []
    for pan, tilt in ((93, 120), (78, 120), (108, 120), (93, 110), (93, 132)):
        perc.pose_at = lambda ts, a=(pan, tilt): servo_to_pose(cfg, *a)
        frame = W.render_with(W.head_camera(head, pan, tilt), path=path, rng=np.random.default_rng(2))
        res = perc.process(frame, 1.0, 1)
        assert res.found, res.reason
        xs.append(_x_at(res.path_m, 0.30))
        # the same frame measured as if the head had not moved (the old behaviour)
        perc2 = Perception(cfg)
        perc2.pose_at = lambda ts: reference_pose(cfg)
        r2 = perc2.process(frame, 1.0, 1)
        wrong.append(_x_at(r2.path_m, 0.30) if r2.found and len(r2.path_m) > 3 else 1.0)
    assert np.allclose(xs, 0.03, atol=0.006)
    assert max(abs(w - 0.03) for w in wrong) > 0.05                             # without the pose: way off


def test_lever_arm_matters_and_is_modelled(tmp_path):
    """Lens 3 cm in front of the tilt axis, tilt axis 1 cm in front of the pan axis: panning 27 deg moves the lens
    1.6 cm sideways, tilting 15 deg moves it up by 0.7 cm (2 cm of error at 30 cm). Modelled: errors stay < 6 mm."""
    from car.calibration import find_strips
    head = dict(W.TRUE_HEAD, cam_lens_arm_cm=3.0, cam_pan_arm_cm=1.0)
    errs = {}
    for arms in ("modelled", "ignored"):
        cfg = _cfg(tmp_path, **(head if arms == "modelled" else dict(head, cam_lens_arm_cm=0, cam_pan_arm_cm=0)))
        perc = Perception(cfg)
        e = []
        for pan, x in ((63, 0.12), (123, -0.12)):   # sideways: the tape's position (a tape where the head looks)
            path = np.stack([np.full(350, x), np.arange(-0.5, 3.0, 0.01)], 1)
            perc.pose_at = lambda ts, a=(pan, 120): servo_to_pose(cfg, *a)
            res = perc.process(W.render_with(W.head_camera(head, pan, 120), path=path,
                                             rng=np.random.default_rng(3)), 1.0, 1)
            assert res.found
            e.append(abs(_x_at(res.path_m, 0.30) - x))
        for tilt in (106, 130):                     # along: the distance of a strip across the floor
            perc.pose_at = lambda ts, a=(93, tilt): servo_to_pose(cfg, *a)
            frame = W.render_with(W.head_camera(head, 93, tilt), strips=(0.30,), rng=np.random.default_rng(3))
            res = perc.process(frame, 1.0, 1)
            s, = find_strips(frame)
            _, Z = res.debug["cam"].pixel_to_ground(np.array([s["u"]]), np.array([s["v"]]))
            e.append(abs(float(Z[0]) - 0.30))
        errs[arms] = max(e)
    assert errs["modelled"] < 0.006
    assert errs["ignored"] > 0.012


def test_obstacle_distance_with_the_head_panned(tmp_path):
    cfg = _cfg(tmp_path, cam_hfov_deg=W.CAMERA.hfov_deg, cam_height_cm=12, cam_lens_arm_cm=0, cam_pan_arm_cm=0,
               obstacle_learned=False)
    perc = Perception(cfg)
    for yaw in (-20.0, 0.0, 20.0):
        perc.pose_at = lambda ts, y=yaw: CameraPose(y, 20.0)
        cam = dataclasses.replace(W.CAMERA, yaw_deg=yaw)
        with W.using_camera(cam):
            img = W.render(W.straight()[:0], (0, 0, 0), False, np.random.default_rng(0), colour=W.BEIGE)
            W.draw_box(img, 0.15 if yaw > 0 else (-0.15 if yaw < 0 else 0.0), 0.55, w=0.2, h=0.15)
        res = perc.process(img, 1.0, 1)
        perc.obstacles(img, res, 1.0, corridor_half_m=0.5)
        o = res.debug["obstacles"]
        assert len(o) == 1 and o[0].distance_m == pytest.approx(0.55, abs=0.03), yaw
        assert o[0].x_m == pytest.approx(0.15 if yaw > 0 else (-0.15 if yaw < 0 else 0.0), abs=0.03)


def test_rings_are_drawn_on_the_floor_of_this_frame(tmp_path):
    """The distance lines use the frame's own head pose: their pixels map back to the right distance."""
    cfg = _cfg(tmp_path, show_rings=False, cam_lens_arm_cm=0, cam_pan_arm_cm=0)
    perc = Perception(cfg)
    perc.marks = [0.45]
    perc.pose_at = lambda ts: CameraPose(25.0, 30.0)
    black = np.zeros((480, 640, 3), np.uint8)
    res = perc.process(black, 1.0, 1)
    shown = perc.render("raw", black, res)
    ys, xs = np.nonzero((shown[..., 2] > 200) & (shown[..., 0] < 50))          # the orange D1 line
    keep = ys > 40                                                               # (not the label text)
    cam = res.debug["cam"]
    _, Z = cam.pixel_to_ground(xs[keep].astype(float), ys[keep].astype(float))
    assert len(Z) > 50 and np.median(Z) == pytest.approx(0.45, abs=0.02)


def test_tracking_memory_follows_or_forgets_the_head(tmp_path):
    cfg = _cfg(tmp_path, cam_lens_arm_cm=0, cam_pan_arm_cm=0)
    perc = Perception(cfg)
    pose = {"p": CameraPose(0.0, 20.0)}
    perc.pose_at = lambda ts: pose["p"]
    frame = W.render(W.straight(), (0, 0, 0), False, np.random.default_rng(0), colour=W.BEIGE)
    perc.process(frame, 1.0, 1)
    det = perc._tape
    assert det.prev_mask is not None
    cols = np.nonzero(det.prev_mask.any(0))[0].mean()
    perc._move_tape_camera(det, perc.camera_model(640, 480, CameraPose(1.5, 20.0)))   # small move: shifted
    assert det.prev_mask is not None and np.nonzero(det.prev_mask.any(0))[0].mean() < cols - 4
    perc._move_tape_camera(det, perc.camera_model(640, 480, CameraPose(8.0, 20.0)))   # big move: forgotten
    assert det.prev_mask is None
    assert Perception.POSE_AWARE is True


def test_without_a_servo_history_the_reference_pose_is_used(tmp_path):
    cfg = _cfg(tmp_path, cam_pitch_deg=23.0)
    perc = Perception(cfg)
    res = perc.process(W.render(W.straight(), (0, 0, 0), False, None), 1.0, 1)
    assert (res.cam_yaw_deg, res.cam_pitch_deg) == (0.0, 23.0)
    perc.pose_at = lambda ts: None
    res = perc.process(W.render(W.straight(), (0, 0, 0), False, None), 1.0, 1)
    assert (res.cam_yaw_deg, res.cam_pitch_deg) == (0.0, 23.0)

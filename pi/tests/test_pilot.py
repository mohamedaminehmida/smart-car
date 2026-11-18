import math

import numpy as np
import pytest

import sim_world as W
from car.config import Config
from car.controller import PathFollower
from car.drive import mix_differential
from car.line_detector import LineMeasurement
from car.perception import Perception
from car.tracker import TrackResult


# ---- perception on the simulated floor ------------------------------------------------
def measure(tmp_path, pose, path=None, glare=False, mode="birdseye"):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("vision_mode", mode)
    p = Perception(cfg)
    frame = W.render(path if path is not None else W.straight(), pose, glare, np.random.default_rng(0))
    return p.process(frame, 0.0, 0)


def test_metric_detector_reads_offset_in_centimetres(tmp_path):
    res = measure(tmp_path, (-0.06, 0.0, 0.0))     # car 6 cm left of the line -> line is 6 cm to the right
    assert res.found and res.metric
    assert res.offset_m == pytest.approx(0.06, abs=0.012)


def test_metric_detector_reads_the_angle(tmp_path):
    res = measure(tmp_path, (0.0, 0.0, math.radians(-12)))   # car turned left of the line -> line heads right
    assert res.found
    assert res.heading_deg == pytest.approx(12, abs=4)


def test_reflections_do_not_hide_the_line(tmp_path):
    res = measure(tmp_path, (0.03, 0.0, 0.0), glare=True)
    assert res.found
    assert res.offset_m == pytest.approx(-0.03, abs=0.015)


def test_empty_floor_finds_nothing(tmp_path):
    res = measure(tmp_path, (1.0, 0.0, 0.0))   # line is far outside the view
    assert not res.found


@pytest.mark.parametrize("mode", ["birdseye", "tape"])
def test_every_view_renders(tmp_path, mode):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("vision_mode", mode)
    p = Perception(cfg)
    frame = W.render(W.s_curve(), (0.0, 0.0, 0.0), True, np.random.default_rng(0))
    res = p.process(frame, 0.0, 0)
    for view in ("raw", "overlay", "mask", "pipeline"):
        img = p.render(view, frame, res)
        assert img.ndim == 3 and img.shape[2] == 3
    assert p.render("pipeline", frame, res).shape == (480, 960, 3)


# ---- the tape detector (Aymen, November 2026 version) ----------------------------------
def test_tape_detector_reads_offset_in_centimetres(tmp_path):
    for car_x, sign in ((-0.06, 1), (0.06, -1)):
        res = measure(tmp_path, (car_x, 0.0, 0.0), mode="tape")
        assert res.found and res.metric
        assert res.offset_m == pytest.approx(sign * 0.06, abs=0.012)


def test_tape_detector_reads_the_angle(tmp_path):
    res = measure(tmp_path, (0.0, 0.0, math.radians(-12)), mode="tape")
    assert res.found
    assert res.heading_deg == pytest.approx(12, abs=4)


def test_tape_detector_ignores_soft_reflections(tmp_path):
    res = measure(tmp_path, (0.03, 0.0, 0.0), glare=True, mode="tape")
    assert res.found
    assert res.offset_m == pytest.approx(-0.03, abs=0.015)


def test_tape_detector_finds_nothing_on_an_empty_floor(tmp_path):
    assert not measure(tmp_path, (1.0, 0.0, 0.0), mode="tape").found


def test_tape_detector_rejects_a_reflection_brighter_than_the_tape(tmp_path):
    """The case that motivated it: on a glossy floor a reflection can be brighter than the tape."""
    import cv2
    img = W.render(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    layer = img.copy()
    cv2.ellipse(layer, (520, 230), (60, 150), 0, 0, 360, (252, 252, 252), -1)     # a bright vertical streak
    img = cv2.GaussianBlur(layer, (0, 0), 7)
    cv2.line(img, (330, 479), (322, 100), (150, 150, 150), 80)                    # the tape, dimmer than the streak
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("vision_mode", "tape")
    res = Perception(cfg).process(img, 0.0, 0)
    assert res.found and abs(res.offset_m) < 0.10          # on the tape, not on the streak (about 30 cm to the right)


# ---- the width check (needs the calibrated camera) ----------------------------------------
def _tape_scene(tmp_path, width_m, calibrated):
    cfg = Config(str(tmp_path / "w.json"))
    cfg.set("vision_mode", "tape")
    cfg.set("cam_calibrated", calibrated)
    cfg.set("cam_calib_done", 1 if calibrated else 0)     # [P] round 4: the width check is strict only once the
    #                                                       calibration wizard has run (Perception.geometry_trusted)
    img = W.render(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0), tape=width_m)
    return Perception(cfg).process(img, 0.0, 0)


def test_a_tape_wide_band_is_accepted_when_calibrated(tmp_path):
    assert _tape_scene(tmp_path, 0.05, True).found


def test_a_band_five_times_wider_than_the_tape_is_rejected_when_calibrated(tmp_path):
    res = _tape_scene(tmp_path, 0.25, True)
    assert not res.found and "wide band" in res.reason


def test_the_width_check_waits_for_the_calibration(tmp_path):
    assert _tape_scene(tmp_path, 0.25, False).found       # distances cannot be trusted yet: do not reject


def test_camera_angle_calibration_recovers_the_pitch(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    p = Perception(cfg)
    cam = W.CAMERA
    _, v = cam.ground_to_pixel(np.array([0.0]), np.array([0.50]))[0]
    cfg.set("cam_pitch_deg", 5.0)   # wrong on purpose
    assert p.calibrate_pitch(v / (cam.height - 1), 0.50) == pytest.approx(cam.pitch_deg, abs=0.2)


# ---- pilot unit behaviour --------------------------------------------------------------
def fake_result(coef, z_span=(0.2, 1.0), ts=0.0, fid=0, conf=0.9, **kw):
    r = TrackResult(found=True, metric=True, coef=coef, z_span=z_span, ts=ts, frame_id=fid, conf=conf,
                    reason="ok", **kw)
    r.heading_deg = math.degrees(math.atan(coef[-2])) if len(coef) > 1 else 0.0
    return r


def cfg_of(tmp_path, **over):
    c = Config(str(tmp_path / "p.json"))
    for k, v in over.items():
        c.set(k, v)
    return c


def test_line_on_the_right_steers_right(tmp_path):
    cfg, pilot = cfg_of(tmp_path), PathFollower()
    out = pilot.update(fake_result((0.0, 0.0, 0.10)), cfg, 0.05, 0.02)   # X = 0.10 m everywhere
    assert out.state == "follow" and out.steer > 0


def test_line_on_the_left_steers_left(tmp_path):
    cfg, pilot = cfg_of(tmp_path), PathFollower()
    out = pilot.update(fake_result((0.0, 0.0, -0.10)), cfg, 0.05, 0.02)
    assert out.steer < 0


def test_centred_line_goes_straight_at_cruise_speed(tmp_path):
    cfg, pilot = cfg_of(tmp_path, auto_speed=40), PathFollower()
    for i in range(30):
        out = pilot.update(fake_result((0.0, 0.0, 0.0), fid=i, ts=i * 0.05), cfg, i * 0.05, 0.02)
    assert out.steer == pytest.approx(0.0, abs=0.01)
    assert out.speed == pytest.approx(40 * 1.0, abs=2)


def test_curve_slows_the_car_down(tmp_path):
    cfg = cfg_of(tmp_path, auto_speed=60, car_speed_mps=1.5)   # a fast car: 60 % = 0.9 m/s
    straight, bend = PathFollower(), PathFollower()
    a = straight.update(fake_result((0.0, 0.0, 0.0)), cfg, 0.05, 0.02)
    b = bend.update(fake_result((1.2, 0.0, 0.0)), cfg, 0.05, 0.02)    # X = 1.2 Z^2: radius ~ 0.4 m
    assert b.speed < 0.8 * a.speed


def test_nitro_ignores_the_speed_plan(tmp_path):
    cfg = cfg_of(tmp_path, auto_speed=30)
    out = PathFollower().update(fake_result((0.5, 0.0, 0.0)), cfg, 0.05, 0.02, nitro=True)
    assert out.speed == pytest.approx(100, abs=0.1)


def test_steering_inverts_the_wheel_mix(tmp_path):
    """Differential mode: the curvature the pilot asks for is the curvature the wheel mix produces."""
    cfg = cfg_of(tmp_path, steer_mode="differential")
    pilot = PathFollower()
    out = pilot.update(fake_result((0.0, 0.0, 0.08)), cfg, 0.05, 1.0)   # large dt: no slew limiting
    out = pilot.update(fake_result((0.0, 0.0, 0.08), fid=1, ts=0.05), cfg, 0.10, 1.0)
    left, right = mix_differential(out.speed, out.steer, float(cfg["turn_ratio"]), float(cfg["turn_floor"]))
    track = float(cfg["track_width_cm"]) / 100.0
    kappa_wheels = (left - right) / ((left + right) / 2.0) / track
    assert kappa_wheels == pytest.approx(out.plan["kappa"], rel=0.12)


def test_servo_steering_follows_the_bicycle_model(tmp_path):
    """Servo mode: the steering angle asked for gives tan(delta) = curvature x wheelbase."""
    cfg = cfg_of(tmp_path, steer_mode="servo", pursuit_gain=1.0, steer_smooth=1.0)
    pilot = PathFollower()
    pilot.update(fake_result((0.0, 0.0, 0.08)), cfg, 0.05, 1.0)
    out = pilot.update(fake_result((0.0, 0.0, 0.08), fid=1, ts=0.05), cfg, 0.10, 1.0)
    delta = out.steer * math.radians(float(cfg["steer_max_deg"]))
    assert math.tan(delta) == pytest.approx(out.plan["kappa"] * float(cfg["wheelbase_cm"]) / 100.0, rel=0.05)
    assert out.steer > 0


def test_dead_reckoning_moves_the_path_into_the_current_frame(tmp_path):
    pilot = PathFollower()
    cfg = cfg_of(tmp_path, steer_mode="differential", car_speed_mps=0.5)
    # 0.1 s at 0.5 m/s straight ahead -> the car is 5 cm further along the path
    pilot.observe(0.1, 0.1, cfg, 100.0, 100.0)
    x, z, th = pilot._motion_since(0.0)
    assert (x, z, th) == pytest.approx((0.0, 0.05, 0.0), abs=1e-6)
    (px, pz), = pilot._to_current_frame([(0.0, 0.50)], x, z, th)
    assert (px, pz) == pytest.approx((0.0, 0.45), abs=1e-6)


def test_line_just_lost_is_followed_from_memory_then_the_car_stops(tmp_path):
    cfg, pilot = cfg_of(tmp_path, lost_stop_s=1.0), PathFollower()
    pilot.update(fake_result((0.0, 0.0, 0.10)), cfg, 0.0, 0.02)           # was seen on the right
    lost = TrackResult(found=False, metric=True, ts=0.05, frame_id=1, reason="no line in view")
    out = pilot.update(lost, cfg, 0.1, 0.02)
    assert out.state == "memory" and out.steer >= 0      # keeps driving along the line it remembers, carefully
    assert out.speed < float(cfg["auto_speed"])
    out = pilot.update(lost, cfg, 1.5, 0.02)
    assert out.stop and out.state == "lost"


def test_never_having_seen_a_line_it_does_not_drive_blind(tmp_path):
    cfg, pilot = cfg_of(tmp_path, lost_stop_s=1.0), PathFollower()
    nothing = TrackResult(found=False, metric=True, ts=0.0, frame_id=0, reason="no line in view")
    out = pilot.update(nothing, cfg, 0.1, 0.02)
    assert out.state == "search" and out.speed == 0.0       # nothing to search towards: stay put
    out = pilot.update(nothing, cfg, 0.7, 0.02)
    assert out.stop and out.state == "lost"


# ---- the whole chain, in closed loop, for both steering methods -------------------------------
MODES = ["servo", "differential"]


def _run(path, tmp_path, mode, **kw):
    overrides = dict(kw.pop("overrides", {}), steer_mode=mode)
    return W.run(path, tmp_path, overrides=overrides, **kw)


def _aligned(amplitude, wavelength):
    """Start on a gentle S-curve already pointing along it, as a car on the track would be."""
    return (0.0, 0.0, math.atan(amplitude * 2 * math.pi / wavelength))


@pytest.mark.parametrize("mode", MODES)
def test_converges_from_an_offset_without_overshoot(tmp_path, mode):
    r = _run(W.straight(), tmp_path, mode, start=(0.06, 0.0, 0.0))
    assert abs(r["err"][-100:]).max() < 0.012
    assert -r["err"].min() < 0.25 * 0.06


@pytest.mark.parametrize("mode", MODES)
def test_converges_from_the_other_side(tmp_path, mode):
    r = _run(W.straight(), tmp_path, mode, start=(-0.06, 0.0, 0.0))
    assert abs(r["err"][-100:]).max() < 0.012
    assert r["err"].max() < 0.25 * 0.06


@pytest.mark.parametrize("mode", MODES)
def test_recovers_from_a_crooked_start(tmp_path, mode):
    r = _run(W.straight(), tmp_path, mode, start=(0.0, 0.0, math.radians(15)))
    assert abs(r["err"][-100:]).max() < 0.02


@pytest.mark.parametrize("mode", MODES)
def test_follows_a_gentle_s_curve(tmp_path, mode):
    path = W.s_curve(amplitude=0.12, wavelength=1.8)
    r = _run(path, tmp_path, mode, start=_aligned(0.12, 1.8), seconds=12.0)
    assert r["end_time"] is None                      # never gave up
    assert r["pose"][1] > 1.5                         # and made progress
    assert abs(r["err"]).max() < 0.045
    assert np.sqrt((r["err"][100:] ** 2).mean()) < 0.03


@pytest.mark.parametrize("mode", MODES)
def test_follows_a_90_degree_corner_and_stops_at_the_end(tmp_path, mode):
    r = _run(W.corner(radius=0.6), tmp_path, mode, seconds=18.0)
    assert r["states"][-1] == "end"                   # got round the corner, then stopped at the line end
    assert abs(r["err"]).max() < 0.05


def test_differential_follows_a_tight_s_curve_through_reflections(tmp_path):
    r = _run(W.s_curve(), tmp_path, "differential", seconds=10.0, glare=True)
    assert r["end_time"] is None
    assert abs(r["err"]).max() < 0.06


@pytest.mark.parametrize("mode", MODES)
def test_stable_at_nitro(tmp_path, mode):
    r = _run(W.straight(8.0), tmp_path, mode, start=(0.05, 0.0, 0.0), nitro=True, seconds=6.0)
    assert abs(r["err"][-60:]).max() < 0.03


@pytest.mark.parametrize("mode", MODES)
def test_stops_at_the_end_of_the_line(tmp_path, mode):
    path = W.straight(2.2)
    r = _run(path, tmp_path, mode, seconds=30.0)
    assert r["states"][-1] == "end"
    assert r["pose"][1] < path[-1, 1] + 0.45    # did not run far past the end


def test_latency_compensation_helps(tmp_path):
    kw = dict(path=W.s_curve(amplitude=0.12, wavelength=1.8), tmp_path=tmp_path, seconds=12.0, latency=0.25,
              start=_aligned(0.12, 1.8), overrides={"auto_speed": 60, "steer_mode": "servo"})
    with_comp = abs(W.run(compensate=True, **kw)["err"]).max()
    without = abs(W.run(compensate=False, **kw)["err"]).max()
    assert with_comp <= without

def test_two_strips_recover_the_tilt_and_the_field_of_view(tmp_path):
    from car.perception import solve_pitch_fov
    cam = W.CAMERA
    rows = [float(cam.ground_to_pixel(np.array([0.0]), np.array([z]))[0][1]) for z in (0.30, 0.60)]
    pitch, hfov = solve_pitch_fov(cam.height_m, cam.width, cam.height, [(rows[0], 0.30), (rows[1], 0.60)])
    assert pitch == pytest.approx(cam.pitch_deg, abs=0.3)
    assert hfov == pytest.approx(cam.hfov_deg, abs=1.5)


def test_two_strip_calibration_rejects_impossible_marks():
    from car.perception import solve_pitch_fov
    assert solve_pitch_fov(0.12, 640, 480, [(300, 0.30), (350, 0.60)]) is None    # the farther strip is lower: wrong
    assert solve_pitch_fov(0.12, 640, 480, [(300, 0.30), (300, 0.60)]) is None    # same row: cannot solve


@pytest.mark.parametrize("scene", ["straight", "s_curve", "s_curve_soft_glare", "corner", "end_of_line"])
def test_closed_loop_with_the_tape_detector(tmp_path, scene):
    a = _aligned(0.12, 1.8)
    runs = {
        "straight": dict(path=W.straight(), start=(0.06, 0.0, 0.0), seconds=12.0),
        "s_curve": dict(path=W.s_curve(amplitude=0.12, wavelength=1.8), start=a, seconds=12.0),
        "s_curve_soft_glare": dict(path=W.s_curve(amplitude=0.12, wavelength=1.8), start=a, seconds=12.0, glare=True),
        "corner": dict(path=W.corner(radius=0.6), seconds=18.0),
        "end_of_line": dict(path=W.straight(2.2), seconds=30.0),
    }
    kw = runs[scene]
    path = kw.pop("path")
    r = W.run(path, tmp_path, overrides={"vision_mode": "tape", "steer_mode": "servo"}, **kw)
    assert abs(r["err"]).max() < (0.065 if scene == "straight" else 0.045)
    if scene in ("corner", "end_of_line"):
        assert r["states"][-1] == "end"
    else:
        assert r["end_time"] is None
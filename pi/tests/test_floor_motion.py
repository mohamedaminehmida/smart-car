"""[P] round 4 unit tests: floor limit (floor_model.py), ground-motion check (ground_motion.py), blur, exposure,
the "starts at the top" policy and the shared TrackResult fields - on synthetic pictures (the real footage is
tested in test_real_perception.py)."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

import sim_world as W
from car.camera import exposure_controls, exposure_hint_ms
from car.config import Config
from car.floor_model import FloorModel
from car.geometry import CameraModel
from car.ground_motion import GroundMotion, MotionHistory
from car.perception import Perception
from car.tape_detector import TapeDetector
from car.tracker import LineTracker, TrackResult

CAM = CameraModel(width=640, height=480, hfov_deg=66.0, height_m=0.12, pitch_deg=20.0)


def _room(wall_row=150, slope=0.0, tape=True, seed=0, wall=205):
    """A grey floor with a bright wall above a (possibly slanted) boundary, and a tape running up the floor."""
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 70, np.uint8)
    rows = wall_row + slope * (np.arange(640) - 320)
    img[np.arange(480)[:, None] < rows[None, :]] = wall
    if tape:
        cv2.fillPoly(img, [np.array([[280, 479], [360, 479], [335, wall_row + 20], [305, wall_row + 20]])], (225, 225, 225))
    return np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------- floor limit
def test_floor_limit_finds_the_wall_even_when_the_geometry_is_wrong():
    wrong = replace(CAM, pitch_deg=40.0)                 # geometric horizon far above the picture
    assert wrong.horizon_v() < 0
    fl = FloorModel().update(_room(150), wrong, 0.0)
    assert fl.source == "image" and abs(fl.v - 150) < 12 and fl.conf > 0.6
    slanted = FloorModel().update(_room(150, slope=0.08), wrong, 0.0)
    assert abs(slanted.v - 150) < 14 and abs(slanted.slope - 0.08) < 0.03
    assert abs(float(slanted.row_at(600)) - (150 + 0.08 * 280)) < 16


def test_a_tape_across_the_picture_is_not_the_end_of_the_floor():
    img = np.full((480, 640, 3), 70, np.uint8)
    img[200:270] = 225                                   # a wide band right across, floor again above it
    img = np.clip(img.astype(np.int16) + np.random.default_rng(1).integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    up = replace(CAM, pitch_deg=40.0)
    fl = FloorModel().update(img, up, 0.0)
    assert fl.v < 20 and fl.source != "image"            # nothing is cut off
    # ... and with a horizon inside the picture the geometry is used, not the band
    fl = FloorModel().update(img, CAM, 0.0)
    assert fl.v < 150


def test_floor_limit_falls_back_to_the_geometry_and_never_trusts_it_blindly():
    plain = np.full((480, 640, 3), 70, np.uint8)
    # horizon in the picture, nothing to see: an uncalibrated geometry is NOT believed (the top looks like floor)
    fl = FloorModel().update(plain, CAM, 0.0, calibrated=False)
    assert fl.source == "open floor" and fl.v == 0.0 and fl.conf < 0.5
    # a calibrated one is
    fl = FloorModel().update(plain, CAM, 0.0, calibrated=True)
    assert fl.source == "geometry" and abs(fl.v - CAM.horizon_v()) < 1


def test_floor_limit_memory_moves_with_the_head():
    """A boundary seen a moment ago is remembered RELATIVE to the geometric horizon: when the head tilts and the
    new frame shows nothing clear (blur), the remembered limit moves with the picture."""
    fm = FloorModel()
    a = replace(CAM, pitch_deg=10.0)
    for k in range(3):
        fl = fm.update(_room(180, seed=k), a, 0.1 * k)
    assert fl.source == "image" and abs(fl.v - 180) < 12
    b = replace(CAM, pitch_deg=14.0)                     # head tilted 4 deg down: everything moves up ~34 px
    shift = b.horizon_v() - a.horizon_v()
    blurred = cv2.GaussianBlur(_room(int(180 + shift), tape=False, wall=95), (0, 0), 25)   # no clear edge any more
    fl2 = fm.update(blurred, b, 0.3)
    assert fl2.source == "memory"
    assert abs(fl2.v - (180 + shift)) < 14
    # after a while without evidence the memory is dropped
    fl3 = fm.update(blurred, b, 5.0)
    assert fl3.source != "memory"


def test_floor_limit_is_cheap():
    import time
    fm, img = FloorModel(), _room(150)
    fm.update(img, CAM, 0.0)
    t0 = time.perf_counter()
    for k in range(30):
        fm.update(img, CAM, 0.1 * k)
    assert (time.perf_counter() - t0) / 30 * 1000 < 6.0   # measured: about 1.5 ms


# ---------------------------------------------------------------------------------------------- ground motion
class _Blob:
    def __init__(self, contour):
        self.contour, self.feats = contour, {}


def _blobs(img, top=0):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (g > 150).astype(np.uint8) * 255
    mask[:top] = 0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = sorted((c for c in cnts if cv2.contourArea(c) > 300), key=cv2.contourArea, reverse=True)
    return [_Blob(c) for c in cnts], mask


def _with_reflection(img, centre=(130, 330)):
    out = img.copy()
    cv2.ellipse(out, centre, (40, 70), 10, 0, 360, (215, 215, 215), -1)     # same place in EVERY picture
    return out


def _gm_pair(path, pose0, pose1, cam0=None, cam1=None, reflection=True, believed=None, yaw=0.0, trusted=True):
    cam0, cam1 = cam0 or W.CAMERA, cam1 or W.CAMERA
    with W.using_camera(cam0):
        a = W.render(path, pose0)
    with W.using_camera(cam1):
        b = W.render(path, pose1)
    if reflection:
        a, b = _with_reflection(a), _with_reflection(b)
    gm = GroundMotion()
    d = pose1[1] - pose0[1] if believed is None else believed
    motion = lambda t0, t1: (d, yaw, trusted)
    ca, ma = _blobs(a)
    gm.score(ca, ma, cam0, 0.0, motion)
    cb, mb = _blobs(b)
    gm.score(cb, mb, cam1, 0.1, motion)
    return cb, b


def _nearest(blobs, centre):
    return min(blobs, key=lambda k: np.hypot(*(k.contour.reshape(-1, 2).mean(0) - centre)))


def test_ground_motion_tape_moves_with_the_floor_and_a_reflection_does_not():
    path = W.s_curve(amplitude=0.06, wavelength=0.9)
    blobs, img = _gm_pair(path, (0.0, 0.0, 0.0), (0.0, 0.05, 0.0))
    refl = _nearest(blobs, (130, 330))
    tape = max((k for k in blobs if k is not refl), key=lambda k: len(k.contour))
    assert tape.feats["ground_motion"] is not None and tape.feats["ground_motion"] >= 0.9
    assert 0.6 <= tape.feats["gm_ratio"] <= 1.5
    assert refl.feats["ground_motion"] is not None and refl.feats["ground_motion"] <= 0.2


def test_ground_motion_survives_a_wrong_speed_and_a_moving_head():
    path = W.s_curve(amplitude=0.06, wavelength=0.9)
    # the believed travel is half / twice the real one (wheel power x a guessed top speed)
    for believed in (0.025, 0.10):
        blobs, _ = _gm_pair(path, (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), believed=believed, trusted=False)
        refl = _nearest(blobs, (130, 330))
        tape = max((k for k in blobs if k is not refl), key=lambda k: len(k.contour))
        assert tape.feats["ground_motion"] is not None and tape.feats["ground_motion"] >= 0.8, believed
        assert refl.feats["ground_motion"] is not None and refl.feats["ground_motion"] <= 0.25, believed
        assert tape.feats["gm_trusted"] is False
    # the head tilts and pans between the two frames: each frame is measured with its own camera
    cam1 = replace(W.CAMERA, pitch_deg=24.0, yaw_deg=5.0)
    with W.using_camera(W.CAMERA):
        a = W.render(path, (0.0, 0.0, 0.0))
    with W.using_camera(cam1):
        b = W.render(path, (0.0, 0.05, 0.0))
    gm = GroundMotion()
    motion = lambda t0, t1: (0.05, 0.0, True)
    ca, ma = _blobs(a)
    gm.score(ca, ma, W.CAMERA, 0.0, motion)
    cb, mb = _blobs(b)
    gm.score(cb, mb, cam1, 0.1, motion)
    tape = max(cb, key=lambda k: len(k.contour))
    assert tape.feats["ground_motion"] is not None and tape.feats["ground_motion"] >= 0.9
    assert 0.6 <= tape.feats["gm_ratio"] <= 1.5


def test_ground_motion_says_nothing_when_it_cannot_tell():
    # the car did not move although the speed says it did (stalled, or the same frame twice): no verdict
    path = W.s_curve(amplitude=0.06, wavelength=0.9)
    blobs, _ = _gm_pair(path, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), believed=0.05)
    assert all(k.feats.get("ground_motion") is None for k in blobs)
    # believed standing still: no reference frame at all
    blobs, _ = _gm_pair(path, (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), believed=0.0)
    assert all(k.feats.get("ground_motion") is None for k in blobs)
    # a straight tape along the direction of travel slides along itself (aperture problem): its outline hardly
    # changes, so it gets no "it did not move" verdict
    blobs, _ = _gm_pair(W.straight(), (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), reflection=False)
    tape = max(blobs, key=lambda k: len(k.contour))
    assert tape.feats.get("ground_motion") is None or tape.feats["ground_motion"] >= 0.5


def test_motion_history_integrates_and_ignores_stale_speed(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("car_speed_mps", 0.5)
    h = MotionHistory()
    assert h.between(0.0, 0.1, cfg) is None
    for k in range(21):                                  # 1 s at 50 % power, measured 0.3 m/s, fresh
        t = 10.0 + 0.05 * k
        h.record(t, 50.0, 0.0, 0.3, speed_ts=t - 0.02)
    d, yaw, trusted = h.between(10.2, 10.4, cfg)
    assert abs(d - 0.06) < 0.01 and abs(yaw) < 1e-9 and trusted
    h2 = MotionHistory()
    for k in range(21):                                  # the measurement is 0.5 s old: wheel power is used instead
        t = 10.0 + 0.05 * k
        h2.record(t, 50.0, 0.5, 0.3, speed_ts=t - 0.5)
    d, yaw, trusted = h2.between(10.2, 10.4, cfg)
    assert abs(d - 0.05) < 0.01 and not trusted
    assert yaw > 0                                       # steering right turns the car right


# ---------------------------------------------------------------------------------------------- detector policy
def _perception(tmp_path, **over):
    cfg = Config(str(tmp_path / "p.json"))
    for k, v in over.items():
        cfg.set(k, v)
    return Perception(cfg)


def test_track_result_carries_the_round4_fields(tmp_path):
    res = TrackResult()
    assert res.alternatives == [] and res.evidence == {} and res.floor_limit_v is None and res.blur == 0.0
    per = _perception(tmp_path)
    img = W.render(W.s_curve(), (0.0, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)
    res = per.process(img, 0.0, 0)
    assert res.found
    for key in ("ground_motion", "above_floor_edge", "top_start", "width_ok", "blur"):
        assert key in res.evidence, key
    assert res.evidence["top_start"] is False and res.evidence["above_floor_edge"] is False
    assert res.evidence["width_ok"] is True and abs(res.evidence["width_m"] - 0.05) < 0.02
    assert res.floor_limit_v is not None and 0.0 <= res.blur < 0.2
    assert isinstance(res.alternatives, list)


def test_a_line_that_starts_at_the_top_is_only_a_hypothesis(tmp_path):
    """The tape starts 80 cm ahead (nothing near the car): reported as an alternative, not followed. With the
    policy off (or once it continues a line being followed) it is the line."""
    far = W.straight()
    far = far[far[:, 1] > 0.8]
    img = W.render(far, (0.0, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)
    per = _perception(tmp_path)
    res = per.process(img, 0.0, 0)
    assert not res.found and "top of the picture" in res.reason
    assert res.alternatives and res.alternatives[0]["why"] == "starts at the top of the picture"
    path = np.array(res.alternatives[0]["path_m"])
    assert path[:, 1].min() > 0.6 and abs(path[:, 0]).max() < 0.08       # car frame: straight ahead, far
    off = _perception(tmp_path, tape_top_start=False)
    assert off.process(img, 0.0, 0).found
    # followed from close by, then the near part leaves the picture: still the line (it continues the tape)
    per2 = _perception(tmp_path)
    near = W.render(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)
    assert per2.process(near, 0.0, 0).found
    res2 = per2.process(img, 0.05, 1)
    assert res2.found and res2.evidence["top_start"] and res2.evidence["tracked"]


def test_alternatives_list_other_lines_in_the_car_frame(tmp_path):
    per = _perception(tmp_path)
    draw = W.with_distractor(offset=0.20, width=0.03)
    img = draw(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    res = per.process(img, 0.0, 0)
    assert res.found and abs(res.offset_m) < 0.03
    assert 1 <= len(res.alternatives) <= 3
    alt = res.alternatives[0]
    assert set(alt) >= {"path_m", "score", "p_tape", "why"}
    xs = np.array(alt["path_m"])[:, 0]
    assert abs(abs(np.median(xs)) - 0.20) < 0.05                          # the other line, 20 cm to the side


def test_width_is_evidence_not_a_veto_when_the_geometry_is_wrong(tmp_path):
    """The picture is rendered with the real camera, the car believes a camera three times as high: the tape
    measures 12 cm or more. It is still followed (strong, reaches the car), with evidence.width_ok False and the measured width."""
    img = W.render(W.s_curve(), (0.0, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)
    per = _perception(tmp_path, cam_height_cm=36.0, cam_calibrated=True, check_tape_width=True)
    res = per.process(img, 0.0, 0)
    assert res.found and res.evidence["width_ok"] is False
    assert 0.11 < res.evidence["width_m"] < 0.20
    assert res.conf <= 0.8


def test_blur_metric_grows_with_motion_blur(tmp_path):
    img = W.render(W.s_curve(), (0.0, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)
    blurs = []
    for k in (0, 9, 25):
        per = _perception(tmp_path)
        f = img if k == 0 else cv2.blur(img, (k, 1))                      # horizontal motion blur of k pixels
        for i in range(3):
            res = per.process(f, 0.05 * i, i)
        blurs.append(res.blur)
    assert blurs[0] < 0.1 < blurs[1] < blurs[2] and blurs[2] > 0.4


def test_simple_detector_ignores_what_is_above_the_floor_limit(tmp_path):
    """A bright wall above the floor was 'the line' for the plain threshold detector."""
    img = _room(170, tape=False)
    cfg = Config(str(tmp_path / "s.json"))
    cfg.set("vision_mode", "simple")
    assert LineTracker().process(img, cfg, 0.0, 0).reason in ("ok", "too bright / no contrast")
    per = Perception(cfg)
    res = per.process(img, 0.0, 0)
    assert not res.found and res.floor_limit_v is not None and abs(res.floor_limit_v - 170) < 14
    cfg.set("floor_limit_auto", False)
    assert Perception(cfg).process(img, 0.0, 0).floor_limit_v is None
    # with a tape on the floor the tape is followed, not the wall
    cfg.set("floor_limit_auto", True)
    res = Perception(cfg).process(_room(170, tape=True), 0.0, 0)
    assert res.found and abs(res.err) < 0.2 and min(p[1] for p in res.points) * (480 / res.size[1]) > 170


# ---------------------------------------------------------------------------------------------- exposure
def test_exposure_hint_and_controls():
    assert exposure_hint_ms(0.0) is None
    assert 4.0 < exposure_hint_ms(0.5) < 6.0              # 3 px of blur at 0.5 m/s: about 5 ms
    assert exposure_hint_ms(1.0) == pytest.approx(exposure_hint_ms(0.5) / 2)
    assert exposure_controls("sport", 5.0) == {"ExposureTime": 5000}
    assert exposure_controls("short", 5.0)["AeExposureMode"] == 1
    assert exposure_controls("normal", 5.0)["ExposureTime"] == 0       # back to automatic


def test_vanishing_point_of_a_straight_tape_is_on_the_horizon(tmp_path):
    """evidence.vanish_px: where the borders of a straight tape meet = a point of the horizon (calibration signal)."""
    img = W.render(W.straight(), (0.03, 0.0, 0.0), False, np.random.default_rng(0), colour=W.BEIGE)
    res = _perception(tmp_path).process(img, 0.0, 0)
    assert res.found and res.evidence["vanish_px"] is not None
    u, v = res.evidence["vanish_px"]
    assert abs(v - W.CAMERA.horizon_v()) < 25 and abs(u - 320) < 60

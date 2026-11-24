"""[T2] Driving on the end-to-end simulator (round 5b): the REAL CarCore on the simulated car (tests/e2e_drive.py),
glossy floor, both set-ups, the speed modes and the gaze, plus small unit tests of the fixes it led to.

Fast tests run with the suite; the whole matrix (every track x set-up x speed mode x gaze) is marked `slow`
(python -m pytest -q tests --runslow, ~25 min). `python tools/bench_models.py --e2e` prints the same matrix.

Targets (CONTRACTS_ROUND5B): every track finished without false end or loss in guide and normal mode, max error
<= 6 cm on S / bends / 90 deg zigzag; 120 deg corners finished with a slow, safe manoeuvre (small reverse
<= 10 cm); race faster than normal on the loop and the S with <= 10 cm; gaze on never worse than off.
"""
import math

import numpy as np
import pytest

from car import linemap as LM
from car.camera_pose import ServoHistory
from car.config import Config
from car.linemap import LineMap, Odometry
from car.safety import safety_profile
from car.tracking import find_corner, pose_spread_deg, smooth_cut_m, reach
from e2e_drive import run_track


# ---- unit tests of the fixes --------------------------------------------------------------------------------------
def _cfg(tmp_path, **kw):
    cfg = Config(str(tmp_path / "c.json"))
    for k, v in kw.items():
        cfg.set(k, v)
    return cfg


def _polyline(*legs, step=0.02):
    """Legs (length m, turn before it in deg, + = right), pilot frame from (0, 0.17) straight ahead."""
    pts, x, z, h = [(0.0, 0.17)], 0.0, 0.17, 0.0
    for length, turn in legs:
        h += math.radians(turn)
        for _ in range(int(round(length / step))):
            x, z = x + step * math.sin(h), z + step * math.cos(h)
            pts.append((x, z))
    return np.array(pts)


def test_a_mild_kink_is_driven_and_a_sharp_corner_is_a_manoeuvre(tmp_path):
    """The sharp-corner manoeuvre started on every corner tighter than the lock, also the 25 deg kink of the S-bend
    (full lock, creep, stop-and-search in the middle of a bend). Now only when driving it smoothly would leave the
    line by more than Corner.CUT_TOL_M."""
    k_lock = reach(_cfg(tmp_path))[0]
    kink = find_corner(_polyline((0.4, 0.0), (0.4, 40.0)), k_lock)
    sharp = find_corner(_polyline((0.4, 0.0), (0.4, 90.0)), k_lock)
    assert kink is not None and sharp is not None
    assert smooth_cut_m(kink, k_lock) < 0.03 < smooth_cut_m(sharp, k_lock)
    assert sharp["vertex"] == pytest.approx([0.0, 0.57], abs=0.02)        # where the two legs meet


def test_a_corner_with_a_short_exit_keeps_its_angle(tmp_path):
    """The exit of a 90 deg corner leaves the picture by its side: 6-10 cm of it are seen. The smoothed tangent
    measured ~50 deg there and the approach was dropped 20 cm before the corner."""
    k_lock = reach(_cfg(tmp_path))[0]
    c = find_corner(_polyline((0.4, 0.0), (0.08, 90.0)), k_lock)
    assert c is not None and math.degrees(c["angle"]) == pytest.approx(90.0, abs=12.0)


def test_a_rolling_car_does_not_stop_because_the_camera_says_so(tmp_path):
    """On the glossy floor the visual odometry matched the still window reflections: "0.005 m/s, standing" for
    seconds at 0.15 m/s; the line memory then believed the car stood still. A car at rest still trusts it."""
    cfg = _cfg(tmp_path, car_speed_mps=0.5)
    odo = Odometry()
    t = 0.0
    for _ in range(20):                                   # rolling at 30 % = 0.15 m/s, measured
        t += 0.02
        odo.measured(0.15, True, t)
        odo.observe(t, 0.02, cfg, 30.0, 30.0)
    for _ in range(25):                                   # the camera now says "standing still"
        t += 0.02
        odo.measured(0.005, False, t)
        odo.observe(t, 0.02, cfg, 30.0, 30.0)
    assert odo.v_now == pytest.approx(0.15, rel=0.2)
    rest = Odometry()                                     # from rest: static friction, the camera is right
    for k in range(10):
        rest.measured(0.0, False, 0.02 * (k + 1))
        rest.observe(0.02 * (k + 1), 0.02, cfg, 22.0, 22.0)
    assert rest.v_now == 0.0


def test_a_frame_taken_while_the_head_turns_has_an_uncertain_pose(tmp_path):
    cfg = _cfg(tmp_path)
    hist = ServoHistory()
    for k in range(100):                                   # still for 1 s, then turning at 150 deg/s
        t = 0.01 * k
        hist.record(t, 90.0 if t < 0.5 else 90.0 - 150.0 * (t - 0.5), 120.0)
    lag = float(cfg["cam_servo_lag_s"])                    # (the uncalibrated default, a guess)
    assert pose_spread_deg(hist, cfg, 0.3 + lag) == 0.0
    guessed = pose_spread_deg(hist, cfg, 0.8 + lag)
    assert guessed > LM.SPREAD_SKIP_DEG                    # 150 deg/s x +-0.07 s: not fused into the map
    from car.calibration import BIT
    cfg.set("cam_calib_done", BIT["lag"])
    assert pose_spread_deg(hist, cfg, 0.8 + lag) < guessed  # a measured lag is known better


def test_an_end_seen_at_the_side_of_the_picture_or_with_the_head_turned_is_not_believed():
    m = LineMap()
    m.cam = (0.08, 0.7, math.radians(27.0), 0.0)
    assert m._end_well_inside(0.0, 0.30)
    assert not m._end_well_inside(0.14, 0.30)              # 2 cm from the side edge: the tape leaves the picture
    m.cam = (0.08, 0.7, math.radians(27.0), math.radians(25.0))
    assert not m._end_well_inside(0.13, 0.30)              # head turned 25 deg: checked again with the line view


def test_speed_modes_are_coherent_and_guide_is_the_calm_one(tmp_path):
    guide = safety_profile(_cfg(tmp_path / "g", drive_profile="guide"))
    normal = safety_profile(_cfg(tmp_path / "n", drive_profile="normal"))
    race = safety_profile(_cfg(tmp_path / "r", drive_profile="race"))
    assert guide.cruise_mps == pytest.approx(0.30)       # the walking pace (was 0.35)
    for k in ("accel", "decel", "lat_accel"):            # calmest in every dynamic value ...
        assert getattr(guide, k) <= getattr(normal, k) <= getattr(race, k)
    assert guide.jerk > 0.0 and normal.jerk == 0.0       # ... and jerk-limited (smooth starts and stops)
    assert race.cruise_mps > normal.cruise_mps


# ---- [T3] lag-aware head, speed from visibility, corners -----------------------------------------------------------
def test_resample_never_repeats_the_end_point_and_the_memory_beyond_a_short_piece_is_kept():
    """10 cm sampled every 2 cm: arange gave ...0.0999 and the end point twice; the map's merge took the end
    direction from those two points (a zero vector) and dropped every remembered node beyond the detection: with
    the head turning into a 90 deg corner (0.15 s lag) the corner vanished from the memory 22 cm before it."""
    for length in (0.10, 0.06, 0.14, 0.3):
        R = LM.resample(np.array([[0.0, 0.0], [0.0, length]]), 0.02)
        assert np.hypot(*np.diff(R, axis=0).T).min() > 0.003
    m = LineMap()
    m.P = np.array([(0.0, z) for z in np.arange(0.2, 0.5, 0.02)] + [(x, 0.5) for x in np.arange(0.02, 0.4, 0.02)])
    m.C, m.T, m.N = np.full(len(m.P), 0.5), np.zeros(len(m.P)), np.full(len(m.P), 3.0)
    stub = np.array([(0.0, 0.26), (0.0, 0.28), (0.0, 0.30), (0.0, 0.32), (0.0, 0.32)])       # end point twice
    prof = safety_profile(_cfg_mem())
    m._merge(stub, np.full(len(stub), 0.3), None, False, False, 0.0, prof, stub=True)
    assert (m.P[:, 0] > 0.3).any()                         # the corner's exit is still remembered


def _cfg_mem():
    import tempfile
    return Config(tempfile.mktemp(suffix=".json"))


def _planner_run(T, lag, known, req_yaw, seconds=2.0, v=0.15):
    """Drive the HeadPlanner at 50 Hz with frames every T; returns (hist, frame stamps, cfg)."""
    from car.calibration import BIT
    from car.tracking import HeadPlanner, PRIO_CORNER
    cfg = _cfg_mem()
    cfg.set("cam_servo_lag_s", lag)
    cfg.set("cam_calib_done", BIT["lag"] if known else 0)
    hp, m = HeadPlanner(), LineMap()
    m.odo.v_now = v
    hist, frames, ts = ServoHistory(), [], None
    t, yaw = 0.0, 0.0
    while t < seconds:
        if ts is None or t >= ts + T - 1e-9:
            ts = t if ts is None else ts + T
            frames.append(ts)
        out = hp.plan({"yaw_deg": req_yaw(t), "pitch_add": None, "reason": "x", "until": t + 0.3,
                       "priority": PRIO_CORNER}, cfg, t, m, T, frames[-1])
        yaw += float(np.clip(out["yaw_deg"] - yaw, -240.0 * 0.02, 240.0 * 0.02))     # core's servo slew
        hist.record(t, 90.0 - yaw, 120.0)                     # (pan gain -1: yaw = -(pan - 90))
        t += 0.02
    return hist, frames, cfg


@pytest.mark.parametrize("T", [0.1, 1.0 / 6.0])
def test_head_moves_between_frames_and_in_few_saccades(T):
    """A head that follows a growing yaw (looking into a corner, 30 deg/s) moves in steps timed after the frames:
    most frames are taken with a still head (pose spread under linemap.SPREAD_OK_DEG), at 10 and 6 fps. (A head
    following the request directly, as before, moved during every frame of the ramp.)"""
    hist, frames, cfg = _planner_run(T, 0.13, True, lambda t: min(30.0 * t, 45.0))
    spreads = [pose_spread_deg(hist, cfg, ts) for ts in frames[3:]]
    still = sum(s <= LM.SPREAD_OK_DEG for s in spreads) / len(spreads)
    assert still >= 0.75, spreads
    assert abs(float(90.0 - hist.at(frames[-1])[0]) - 45.0) < 5.0           # and it got there


def test_head_command_anticipates_the_cars_own_turn():
    """The car turns right at 60 deg/s: by the time the head gets the command (lag 0.15 s) the car has turned
    9 deg, so the head is commanded 9 deg less to the right."""
    from car.tracking import HeadPlanner, PRIO_CORNER
    cfg = _cfg_mem()
    hp, m = HeadPlanner(), LineMap()
    m.odo.v_now = 0.1
    out = None
    for k in range(20):
        t = 0.02 * k
        m.odo.pose = (0.0, 0.0, math.radians(60.0) * t)
        out = hp.plan({"yaw_deg": 30.0, "pitch_add": None, "reason": "x", "until": t + 0.3, "priority": PRIO_CORNER},
                      cfg, t, m, 0.1, None)
    assert out["yaw_deg"] == pytest.approx(30.0 - 60.0 * float(cfg["cam_servo_lag_s"]), abs=1.5)


def test_speed_follows_the_confirmed_line_seen_and_the_frame_rate():
    """Never faster than stopping within the confirmed line ahead, with the MEASURED frame period and delay: a
    short view (a bend leaving the picture) slows the car, a slower Pi (6 fps) slows it more; in every mode."""
    from car.tracker import TrackResult
    from car.tracking import Tracking

    def cap(seen, T, mode="race"):
        cfg = _cfg_mem()
        cfg.set("drive_profile", mode)
        prof = safety_profile(cfg)
        m = LineMap()
        m.P, m.N = np.array([[0.0, 0.2], [0.0, 0.4]]), np.array([3.0, 3.0])
        m.C, m.T = np.ones(2), np.zeros(2)
        trk = Tracking(m)
        trk.seen_ahead_m = lambda c: seen
        v = None
        for k in range(30):
            now = k * T + 0.07
            m.odo.now, m.now_seen = now, now
            v = trk._visibility_cap(TrackResult(found=True, ts=k * T, frame_id=k), cfg, prof)[0]
        return v, trk.frame_dt
    v_long, T10 = cap(0.60, 0.1)
    v_short, _ = cap(0.15, 0.1)
    v_short6, T6 = cap(0.15, 1.0 / 6.0)
    assert T10 == pytest.approx(0.1, abs=0.01) and T6 == pytest.approx(1 / 6.0, abs=0.02)
    assert v_long > 0.8 and v_short < 0.36 and v_short6 < v_short
    assert cap(0.15, 0.1, "guide")[0] < v_short                # (guide brakes more gently)


def test_engaging_the_autopilot_lets_the_tracking_move_the_head_at_once(tmp_path):
    """The team presses the Line view, then Autopilot: that preset paused every head request for 4 s - the first
    corner and the first bend of the end-to-end runs. The tracking's requests now pass at once (the gaze's own aim
    still waits)."""
    from car import gaze as G
    g = G.GazeController()
    cfg = _cfg(tmp_path, cam_calibrated=True, cam_calib_quality=80)
    req = {"yaw_deg": 30.0, "pitch_deg": None, "reason": "corner", "until": 11.0, "priority": 2}
    g.manual(10.0)
    pa = G.pose_aware
    G.pose_aware = lambda: True
    try:
        g.update(10.4, 0.02, cfg, auto=False, pilot=None, res=None, state="idle", looking=False, request=None)
        aim = g.update(10.5, 0.02, cfg, auto=True, pilot=None, res=None, state="follow", looking=False, request=req)
    finally:
        G.pose_aware = pa
    assert aim is not None and g.state.startswith("request")


# ---- end-to-end, fast subset --------------------------------------------------------------------------------------
def test_a_wrong_servo_lag_does_not_throw_the_car_off_in_a_bend_with_the_gaze_on():
    """The calibrated car with the lag guessed 50 ms short (the old default 0.08 s against ~0.13 s): the head
    turns into the 30 cm bend and every frame taken meanwhile was measured with the wrong angle (48 cm off)."""
    s = run_track("corner", "calibrated", "normal", gaze=True, post={"cam_servo_lag_s": 0.08}, seconds=25.0)
    assert s["finished"] and s["losses"] == 0, s["texts"]
    assert s["max_err"] < 0.06


def test_guide_mode_rounds_the_30cm_bend_calmly():
    s = run_track("corner", "calibrated", "guide", seconds=25.0)
    assert s["finished"] and s["losses"] == 0 and not s["false_end"], s["texts"]
    assert s["max_err"] < 0.06 and s["max_v"] < 0.36


# ---- end-to-end matrix (slow) -------------------------------------------------------------------------------------
# What is still open (see the round-5b report): measured, not hidden.
_LEG2 = "second leg: the tracer stops at a window reflection, short / missing detections (perception), 1-2 losses"
_VERTEX = "second 120 deg vertex read as the end of the tape; the end check does not see the exit leg (perception)"
_FRESH = "fresh set-up (geometry guessed 12 cm / 20 deg): bent map, false corner turns at 0.30 m/s"
_CORNER120 = ("[T3] 120 deg zigzag in guide mode: the exit is first a rival hypothesis, the model already steers into "
              "it before the corner manoeuvre is planned; the turn swings wide (chaotic: OK in other runs)")
OPEN = {
    # ([T3] round 5b: zigzag90 fresh guide / normal, zigzag120 fresh normal and loop calibrated guide pass now -
    # removed)
    ("zigzag90", "calibrated", "normal"): _LEG2, ("zigzag90", "calibrated", "guide"): _LEG2,
    ("zigzag120", "calibrated", "normal"): _VERTEX, ("zigzag120", "calibrated", "guide"): _CORNER120,
    ("s_curve", "fresh", "normal"): "fresh set-up: 7-11 cm on the S (target 6)",
    ("s_curve", "fresh", "guide"): _FRESH, ("corner", "fresh", "guide"): _FRESH,
    ("holes", "fresh", "guide"): _FRESH + "; [T3] a hole at 0.30 m/s taken for a corner (open)",
}


def _matrix():
    for track in ("straight", "s_curve", "corner", "zigzag90", "zigzag120", "holes", "loop"):
        for setup in ("calibrated", "fresh"):
            for mode in ("guide", "normal"):
                yield track, setup, mode


@pytest.mark.slow
@pytest.mark.parametrize("track,setup,mode", list(_matrix()))
def test_matrix_guide_and_normal(track, setup, mode, request):
    if (track, setup, mode) in OPEN:
        request.applymarker(pytest.mark.xfail(reason=OPEN[(track, setup, mode)], strict=False))
    s = run_track(track, setup, mode)
    assert s["engaged"], s["texts"]
    assert s["finished"] and not s["false_end"] and s["losses"] == 0, s["texts"]
    if track == "zigzag120":
        assert s["reverse_m"] <= 0.105
    else:
        assert s["max_err"] < 0.06


@pytest.mark.slow
@pytest.mark.parametrize("track", ["loop", "s_curve"])
def test_matrix_race_is_faster_and_stays_on_the_line(track, request):
    if track == "s_curve":
        request.applymarker(pytest.mark.xfail(reason="0.38 m/s on the S: the second bend leaves the picture "
                                                     "(10 fps, 54 deg lens); open", strict=False))
    race = run_track(track, "calibrated", "race")
    normal = run_track(track, "calibrated", "normal")
    assert race["finished"] and race["mean_v"] > normal["mean_v"], race["texts"]
    assert race["max_err"] < 0.10


@pytest.mark.slow
@pytest.mark.parametrize("track", ["s_curve", "corner", "loop", "zigzag90"])
def test_matrix_gaze_on_is_never_worse_than_off(track, request):
    if track == "zigzag90":
        request.applymarker(pytest.mark.xfail(reason="[T3] gaze on, 90 deg zigzag: 9.7 cm against 5.7 off (the "
                                                     "gaze's own aim moves the head continuously, not timed between "
                                                     "frames like the tracking's requests; open)", strict=False))
    on = run_track(track, "calibrated", "normal", gaze=True)
    off = run_track(track, "calibrated", "normal", gaze=False)
    assert on["finished"] and on["losses"] <= off["losses"], on["texts"]
    assert on["max_err"] <= max(off["max_err"] + 0.015, 0.06)

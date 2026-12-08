"""[R] Rear camera guard (pi/rear/): follow THE guided person behind the car, check he keeps to the line (with a
human's tolerance), warn when he is too close / too far / lost / off the line, and raise a very loud alarm if he
falls. Standalone module: no link with the autopilot.

Unit tests of the pieces, then whole scenarios on the synthetic rear camera (rear/sim.py: glossy floor, tape,
walking person, a second person crossing, falls...).
"""
import math
import time

import numpy as np
import pytest

from rear.config import RearConfig
from rear.fall import FallDetector
from rear.geometry import RearCamera
from rear.guard import FollowerGuard, RearReport
from rear.person import AppearanceModel, FloorKalman, PersonObs, bhattacharyya, hsv_of
from rear.pipeline import RearPipeline
from rear.rear_line import RearLine
from rear.sim import RearSim
from rear.sounds import AlarmPlayer

FPS = 8.0


def truth_box(sim, cam, t):
    tr = sim.truth(t)
    uv, _ = cam.project([[tr["x"] - 0.25, 0, tr["z"]], [tr["x"] + 0.25, 1.75, tr["z"]]])
    x0, x1 = sorted([uv[0, 0], uv[1, 0]])
    y0, y1 = sorted([uv[0, 1], uv[1, 1]])
    return x0, y0, x1, y1


_RUNS = {}


def run(scenario, **over):
    """Whole scenario through the pipeline (cached): (timeline [(t, state, guide_side)], per-frame rows, sim)."""
    key = (scenario, tuple(sorted(over.items())))
    if key in _RUNS:
        return _RUNS[key]
    cfg = RearConfig(**over)
    sim = RearSim(cfg, scenario)
    rp = RearPipeline(cfg)
    rp.enrol_box(sim.render(0.0), truth_box(sim, rp.cam, 0.0))
    tl, rows = [], []
    for t, img, tr in sim.frames(FPS, 0.0, sim.sc.duration):
        a = time.perf_counter()
        r = rp.process(img, t)
        ms = 1000 * (time.perf_counter() - a)
        o = rp.last_obs
        rows.append(dict(t=t, state=r.state, side=r.guide_side, seen=o.seen, x=o.x_m, z=o.z_m, tr=tr, ms=ms, rep=r))
        if r.changed:
            tl.append((t, r.state, r.guide_side))
    _RUNS[key] = (tl, rows, sim)
    return _RUNS[key]


def states(tl):
    return [s for _, s, _ in tl]


# ---- geometry ----------------------------------------------------------------------------------------------------
def test_floor_projection_round_trip():
    cam = RearCamera(RearConfig())
    for x, z in [(0.0, 0.5), (0.3, 1.0), (-0.6, 2.0), (0.1, 3.0)]:
        uv, d = cam.project([[x, 0.0, z]])
        p = cam.floor_point(*uv[0])
        assert p is not None and abs(p[0] - x) < 1e-6 and abs(p[1] - z) < 1e-6
    assert 0.30 < cam.nearest_floor_z() < 0.37            # 12 cm high, 22 deg up, 100 deg wide
    uv, _ = cam.project([[0.0, 1.0, 1.0]])
    assert abs(cam.height_at(uv[0, 0], uv[0, 1], 1.0) - 1.0) < 1e-6


# ---- colour model ------------------------------------------------------------------------------------------------
def test_ratio_histogram_keeps_the_person_not_the_wall():
    cfg = RearConfig()
    sim = RearSim(cfg, "follow")
    cam = RearCamera(cfg)
    img = sim.render(0.0)
    m = AppearanceModel().fit(img, truth_box(sim, cam, 0.0))
    bp = m.backproject(hsv_of(img))
    assert bp[5:30, 5:60].mean() < 10                     # wall (top left corner)
    x0, y0, x1, y1 = [int(v) for v in truth_box(sim, cam, 0.0)]
    torso = bp[y0 + (y1 - y0) // 4:y0 + (y1 - y0) // 2, (x0 + x1) // 2 - 4:(x0 + x1) // 2 + 4]
    assert torso.mean() > 150


def test_bhattacharyya():
    p = np.array([0.5, 0.5, 0, 0], np.float32)
    assert bhattacharyya(p, p) < 1e-6
    assert abs(bhattacharyya(p, np.array([0, 0, 0.5, 0.5], np.float32)) - 1.0) < 1e-6


def test_kalman_is_robust_to_one_bad_foot_reading():
    kf = FloorKalman(0.0, 1.2, 0.0)
    for i in range(1, 20):
        kf.predict(i * 0.1)
        kf.update(0.0, 1.2)
    kf.predict(2.0)
    kf.update(0.0, 4.0)                                    # one foot pixel above the horizon
    assert kf.s[1] < 1.5


# ---- guard (synthetic observations) -------------------------------------------------------------------------------
def _obs(x, z, seen=True, **kw):
    return PersonObs(seen=seen, x_m=x, z_m=z, head_m=1.7, identity=0.8, **kw)


STRAIGHT = RearLine(True, (0.0, 0.0, 0.0), (0.4, 2.0), 100, "tape")


def _feed(guard, seq, dt=0.1, t0=0.0):
    t, out = t0, []
    for o in seq:
        out.append(guard.update(t, o, STRAIGHT, fallen=False))
        t += dt
    return out


def test_guard_tolerates_a_swaying_walk():
    g = FollowerGuard(RearConfig())
    reps = _feed(g, [_obs(0.12 * math.sin(i * 0.7), 1.2) for i in range(150)])
    assert {r.state for r in reps} == {"OK"}


def test_guard_short_sidestep_is_not_a_warning():
    g = FollowerGuard(RearConfig())
    seq = [_obs(0.0, 1.2)] * 10 + [_obs(0.35, 1.2)] * 10 + [_obs(0.0, 1.2)] * 20   # 1 s at 35 cm
    assert {r.state for r in _feed(g, seq)} == {"OK"}


def test_guard_off_line_guides_from_the_persons_point_of_view():
    g = FollowerGuard(RearConfig())
    reps = _feed(g, [_obs(0.0, 1.2)] * 5 + [_obs(0.5, 1.2)] * 30)
    assert reps[-1].state == "OFF_LINE" and reps[-1].action == "stop" and reps[-1].speed_cap == 0.0
    # +x = picture right = HIS left: he must step to his RIGHT
    assert reps[-1].guide_side == "right" and abs(reps[-1].guide_m - 0.5) < 1e-6
    g.reset()
    reps = _feed(g, [_obs(0.0, 1.2)] * 5 + [_obs(-0.5, 1.2)] * 30)
    assert reps[-1].guide_side == "left"


def test_guard_back_on_line_needs_a_second_inside_the_tolerance():
    g = FollowerGuard(RearConfig())
    reps = _feed(g, [_obs(0.7, 1.2)] * 10 + [_obs(0.05, 1.2)] * 5)
    assert reps[-1].state == "OFF_LINE"
    reps = _feed(g, [_obs(0.05, 1.2)] * 10, t0=1.5)
    assert reps[-1].state == "OK" and any("back_on_line" in r.events for r in reps)


def test_guard_too_close_keeps_going_with_a_loud_alarm():
    g = FollowerGuard(RearConfig())
    reps = _feed(g, [_obs(0.0, 1.0)] * 5 + [_obs(0.0, 0.5)] * 5)
    r = reps[-1]
    assert r.state == "TOO_CLOSE" and r.action == "keep_going" and r.speed_cap is None
    assert r.sound == "alarm_close" and r.sound_level == 2
    reps = _feed(g, [_obs(0.0, 0.75)] * 5, t0=1.0)        # hysteresis: still inside the clear distance
    assert reps[-1].state == "TOO_CLOSE"
    reps = _feed(g, [_obs(0.0, 0.9)] * 2, t0=1.5)
    assert reps[-1].state == "OK"


def test_guard_too_far_stops_until_he_comes_back():
    g = FollowerGuard(RearConfig())
    reps = _feed(g, [_obs(0.0, 2.3)] * 15)
    assert reps[-1].state == "TOO_FAR" and reps[-1].action == "stop"
    reps = _feed(g, [_obs(0.0, 1.8)] * 5, t0=1.5)          # between far_clear_m and far_m: still waits
    assert reps[-1].state == "TOO_FAR"
    reps = _feed(g, [_obs(0.0, 1.3)] * 2, t0=2.0)
    assert reps[-1].state == "OK"


def test_guard_lost_after_a_second_and_fall_has_priority():
    g = FollowerGuard(RearConfig())
    reps = _feed(g, [_obs(0.0, 1.2)] * 5 + [PersonObs()] * 12)
    assert reps[-1].state == "LOST" and reps[-1].action == "stop" and reps[-1].sound == "notify_lost"
    r = g.update(2.0, _obs(0.0, 0.4, base_hidden=True), STRAIGHT, fallen=True)
    assert r.state == "FALLEN" and r.sound == "alarm_fall" and r.sound_level == 3


def test_guard_listeners_get_every_report():
    g = FollowerGuard(RearConfig())
    got = []
    g.add_listener(got.append)
    _feed(g, [_obs(0.0, 1.2)] * 3)
    assert len(got) == 3 and isinstance(got[0], RearReport) and got[0].changed and not got[1].changed


# ---- fall detector (synthetic) -------------------------------------------------------------------------------------
def _heads(fd, heads, dt=0.1):
    out = None
    for i, h in enumerate(heads):
        out = fd.update(PersonObs(seen=True, head_m=h, x_m=0.0, z_m=1.3), i * dt)
    return out


def test_fall_detector_fast_drop_vs_sitting():
    cfg = RearConfig()
    assert _heads(FallDetector(cfg), [1.7] * 20 + [1.3, 0.8, 0.4] + [0.35] * 12)
    sit = list(np.linspace(1.7, 0.85, 30))                  # 3 s to sit down on a low stool: not low enough
    assert not _heads(FallDetector(cfg), [1.7] * 10 + sit + [0.85] * 20)
    crouch = list(np.linspace(1.7, 0.6, 40))                # crouching slowly to 0.6 m: low but slow
    assert not _heads(FallDetector(cfg), [1.7] * 10 + crouch + [0.6] * 20)


def test_fall_is_latched_until_he_stands_up():
    fd = FallDetector(RearConfig())
    _heads(fd, [1.7] * 20 + [1.2, 0.6, 0.3] + [0.3] * 12)
    assert fd.fallen
    t = 4.0
    for _ in range(10):
        fd.update(PersonObs(seen=True, head_m=1.7), t)
        t += 0.1
    assert fd.fallen                                        # 1 s standing is not enough
    for _ in range(12):
        fd.update(PersonObs(seen=True, head_m=1.7), t)
        t += 0.1
    assert not fd.fallen


# ---- sounds ------------------------------------------------------------------------------------------------------
class _Buzzer:
    def __init__(self):
        self.hz = []

    def buzzer(self, hz):
        self.hz.append(hz)


def test_alarm_player_plays_the_state_pattern_and_stops():
    bz = _Buzzer()
    p = AlarmPlayer(bz)
    p.set("alarm_fall")
    time.sleep(0.6)
    assert 2700 in bz.hz and 2200 in bz.hz
    p.set(None)
    time.sleep(0.4)
    n = len(bz.hz)
    assert bz.hz[-1] == 0
    time.sleep(0.2)
    assert all(h == 0 for h in bz.hz[n:])
    p.close()


# ---- whole scenarios on the synthetic rear camera --------------------------------------------------------------
def test_follow_is_quiet_and_accurate():
    tl, rows, _ = run("follow")
    assert states(tl) == ["OK"]
    seen = [r for r in rows if r["seen"]]
    assert len(seen) >= 0.97 * len(rows)
    ex = np.median([abs(r["x"] - r["tr"]["x"]) for r in seen])
    ez = np.median([abs(r["z"] - r["tr"]["z"]) for r in seen])
    assert ex < 0.06 and ez < 0.12, (ex, ez)


@pytest.mark.parametrize("scenario, side", [("drift", "right"), ("drift_right", "left")])
def test_gentle_drift_slows_down_and_hints_the_side(scenario, side):
    tl, rows, _ = run(scenario)
    assert states(tl) == ["OK", "DRIFTING", "OK"]
    assert {r["side"] for r in rows if r["state"] == "DRIFTING"} <= {side, None}
    assert all(r["rep"].speed_cap == 0.5 for r in rows if r["state"] == "DRIFTING")


@pytest.mark.parametrize("scenario, side", [("off_line", "right"), ("off_line_right", "left")])
def test_leaving_the_line_stops_the_car_and_guides_him_back(scenario, side):
    tl, rows, _ = run(scenario)
    assert "OFF_LINE" in states(tl) and states(tl)[-1] == "OK"
    assert set(states(tl)) <= {"OK", "DRIFTING", "OFF_LINE"}
    sides = [r["side"] for r in rows if r["state"] == "OFF_LINE"]
    assert set(sides) <= {side, None} and sides.count(side) > 0.6 * len(sides)   # None: back inside, confirming
    t_off = next(t for t, s, _ in tl if s == "OFF_LINE")
    assert 3.5 < t_off < 7.0


def test_too_close_loud_alarm_then_clears():
    tl, rows, _ = run("close")
    assert states(tl) == ["OK", "TOO_CLOSE", "OK"]
    assert all(r["rep"].sound == "alarm_close" for r in rows if r["state"] == "TOO_CLOSE")


def test_too_far_stops_then_resumes():
    tl, _, _ = run("far")
    assert states(tl) == ["OK", "TOO_FAR", "OK"]


@pytest.mark.parametrize("scenario", ["fall", "fall_back"])
def test_fall_raises_the_very_loud_alarm_quickly(scenario):
    tl, rows, sim = run(scenario)
    assert states(tl)[-1] == "FALLEN"
    t_fall = next(t for t, s, _ in tl if s == "FALLEN")
    t_floor = next(r["t"] for r in rows if r["tr"]["fallen"])
    assert t_fall - t_floor < 2.0, (t_fall, t_floor)
    assert rows[-1]["rep"].sound == "alarm_fall" and rows[-1]["rep"].sound_level == 3


def test_sitting_down_is_not_a_fall():
    tl, _, _ = run("sit")
    assert "FALLEN" not in states(tl)


def test_a_second_person_does_not_steal_the_identity():
    tl, rows, _ = run("distractor")
    assert states(tl) == ["OK"]
    ex = [abs(r["x"] - r["tr"]["x"]) for r in rows if r["seen"] and 3.0 <= r["t"] <= 6.0]
    assert max(ex) < 0.25


def test_walking_out_of_the_picture_is_lost_not_fallen():
    tl, _, _ = run("leave")
    assert states(tl)[-1] == "LOST" and "FALLEN" not in states(tl)


def test_curve_uses_the_tape_not_the_car_axis():
    tl, rows, _ = run("curve")
    assert states(tl) == ["OK"]
    assert sum(r["rep"].line_source == "tape" for r in rows) > 0.9 * len(rows)


def test_config_round_trip(tmp_path):
    cfg = RearConfig(far_m=2.6, tape_search_z=(0.3, 2.0))
    p = tmp_path / "rear.json"
    cfg.save(str(p))
    back = RearConfig.load(str(p))
    assert back == cfg


def test_pipeline_speed():
    _, rows, _ = run("follow")
    assert np.mean([r["ms"] for r in rows]) < 40.0          # this container; the Pi 4 is ~4x slower

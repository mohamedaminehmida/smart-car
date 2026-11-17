"""Beyond the first autopilot: holes in the tape, sharp corners, real end of line, speed plan (November 2026)."""
import math
import time

import numpy as np
import pytest

import sim_world as W
from car.config import Config
from car.controller import PathFollower, _curvature_profile
from car.core import CarCore
from car.hardware import NullHardware
from car.tracker import TrackResult

SERVO_TAPE = {"vision_mode": "tape", "steer_mode": "servo"}


def progress(path, pose):
    pts = path[0] if isinstance(path, tuple) else path
    s = W.arc_length(pts)
    return float(s[int(np.argmin(np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])))]), float(s[-1])


# ---- the default detector drives with the path follower --------------------------------------------
def test_the_tape_detector_drives_with_the_path_follower_not_the_old_pid(tmp_path):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    assert core.cfg["vision_mode"] == "tape"
    now = time.time()
    core.link_ok, core.last_client, core._link_was_ok = True, now, True
    core.mode = "auto"
    core.vision.result = TrackResult(found=True, metric=True, coef=(0.0, 0.0, 0.03), z_span=(0.2, 0.6), conf=0.9,
                                     frame_id=1, ts=now, offset_m=0.03, reason="ok")
    core._tick(now, 0.02)
    assert core.plan and "target" in core.plan            # the path follower's plan (the PID has none)


# ---- holes in the tape ---------------------------------------------------------------------------------
def test_short_holes_in_the_tape_do_not_stop_the_car(tmp_path):
    path = W.with_gaps(W.straight(3.2), [(1.0, 1.06), (1.8, 1.92)])     # 6 cm and 12 cm missing
    r = W.run(path, tmp_path, overrides=SERVO_TAPE, seconds=22.0)
    done, total = progress(path, r["pose"])
    assert r["states"][-1] == "end"
    assert done > 2.5 and total - done < 0.6                            # stopped at the REAL end, not at a hole
    assert abs(r["err"]).max() < 0.03


def test_the_detector_jumps_a_hole_and_reports_it(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    from car.perception import Perception
    img = W.render(W.with_gaps(W.straight(3.0), [(0.85, 0.97)]), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    res = Perception(cfg).process(img, 0.0, 0)
    assert res.found and len(res.gaps_m) == 1
    a, b = res.gaps_m[0]
    assert 0.08 < b - a < 0.16                                          # the 12 cm hole
    assert res.end_in_view is False                                     # the tape goes on out of the picture
    assert max(z for _, z in res.path_m) > 0.8


def test_a_hole_longer_than_the_limit_is_an_end(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("tape_gap_cm", 10)
    from car.perception import Perception
    img = W.render(W.with_gaps(W.straight(3.0), [(0.80, 0.98)]), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    res = Perception(cfg).process(img, 0.0, 0)
    assert res.found and res.gaps_m == [] and res.end_in_view is True


# ---- corners -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("legs", [((1.0, 0), (0.8, 90), (1.0, 0)), ((1.0, 0), (0.6, -60), (1.2, 10))])
def test_sharp_corners_are_followed_not_taken_for_the_end(tmp_path, legs):
    path = W.zigzag(legs)
    r = W.run(path, tmp_path, overrides=SERVO_TAPE, seconds=16.0)
    done, total = progress(path, r["pose"])
    assert r["states"][-1] == "end" and total - done < 0.6
    assert abs(r["err"]).max() < 0.09                                   # a 90 deg corner is cut a little


def test_a_tight_bend_at_speed_brakes_before_it_and_stays_on_the_line(tmp_path):
    ov = dict(SERVO_TAPE, car_speed_mps=1.2, auto_speed=60)            # 0.72 m/s on the straight
    r = W.run(W.corner(radius=0.3), tmp_path, overrides=ov, seconds=10.0)
    assert r["states"][-1] == "end"
    assert abs(r["err"]).max() < 0.06
    v = r["speed"]
    assert v.max() > 0.6 and v[60:].min() < 0.55                        # cruise on the straight, slower in the bend


# ---- speed plan (unit) ---------------------------------------------------------------------------------------
def _traced(points, fid=0, ts=0.0, end_in_view=False):
    pts = np.asarray(points, float)
    coef = tuple(np.polyfit(pts[:6, 1], pts[:6, 0], 1)) if len(pts) >= 6 else (0.0, 0.0)
    return TrackResult(found=True, metric=True, coef=coef, z_span=(float(pts[0, 1]), float(pts[:, 1].max())),
                       conf=0.95, frame_id=fid, ts=ts, reason="ok", path_m=[tuple(p) for p in pts],
                       end_in_view=end_in_view)


def _straight_then_bend(bend_at, radius=0.25, angle=90):
    pts = [(0.0, z) for z in np.arange(0.15, bend_at, 0.03)]
    for a in np.arange(0.0, math.radians(angle), 0.03 / radius):
        pts.append((radius * (1 - math.cos(a)), bend_at + radius * math.sin(a)))
    return pts


def test_the_car_slows_down_before_a_bend_it_sees_coming(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("car_speed_mps", 2.0)
    cfg.set("auto_speed", 80)                                           # cruise 1.6 m/s: needs ~1.5 m to slow down
    speeds = []
    for bend_at in (1.0, 0.7, 0.45):
        pilot = PathFollower()
        out = pilot.update(_traced(_straight_then_bend(bend_at)), cfg, 0.05, 0.02)
        speeds.append(out.speed)
    assert 80 > speeds[0] > speeds[1] > speeds[2]                       # the closer the bend, the slower
    assert speeds[2] < 0.75 * 80


def test_speed_comes_back_gently_after_a_bend(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("car_speed_mps", 2.0)
    cfg.set("auto_speed", 80)
    pilot = PathFollower()
    pilot.update(_traced(_straight_then_bend(0.4)), cfg, 0.0, 0.02)     # slow for the bend
    v0 = pilot.v_plan
    straight = [(0.0, z) for z in np.arange(0.15, 1.0, 0.03)]
    out = pilot.update(_traced(straight, fid=1, ts=0.02), cfg, 0.04, 0.02)
    assert pilot.v_plan == pytest.approx(v0 + float(cfg["auto_accel"]) * 0.02, abs=1e-6)
    assert out.speed < 80


def test_a_line_leaving_the_picture_is_never_an_end(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    pilot = PathFollower()
    short = [(0.0, 0.15), (0.03, 0.20), (0.08, 0.24), (0.14, 0.26), (0.20, 0.27)]  # turns and leaves the view
    for i in range(10):
        out = pilot.update(_traced(short, fid=i, ts=0.05 * i, end_in_view=False), cfg, 0.05 * i + 0.01, 0.05)
    assert not out.stop
    pilot = PathFollower()
    ends = [(0.0, z) for z in np.arange(0.12, 0.37, 0.03)]               # stops inside the view, 36 cm ahead
    for i in range(30):
        out = pilot.update(_traced(ends, fid=i, ts=0.05 * i, end_in_view=True), cfg, 0.05 * i + 0.01, 0.05)
        if out.stop:
            break
    assert out.stop and out.state == "end"


def test_an_external_limit_slows_the_car_at_once(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    pilot = PathFollower()
    straight = [(0.0, z) for z in np.arange(0.15, 1.0, 0.03)]
    pilot.update(_traced(straight), cfg, 0.0, 0.02)
    pilot.v_limit, pilot.limit_reason = 0.0, "obstacle 25 cm"
    out = pilot.update(_traced(straight, fid=1, ts=0.02), cfg, 0.04, 0.02)
    assert pilot.v_plan == 0.0 and out.plan["limit"] == "obstacle 25 cm"


def test_curvature_of_a_traced_circle():
    a = np.linspace(0, math.pi / 2, 40)
    r = 0.5
    pts = np.stack([r * (1 - np.cos(a)), 0.2 + r * np.sin(a)], 1)        # bends right
    _, s, k = _curvature_profile(pts)
    mid = k[(s > 0.35) & (s < 0.75)]
    assert np.median(mid) == pytest.approx(1 / r, rel=0.15)

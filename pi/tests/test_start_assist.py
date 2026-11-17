"""Start-up assist (drive.StartAssist): the static-friction kick, the shimmy, the stall re-kick, and its use in core."""
import pytest

from car.config import PARAMS
from car.core import CarCore
from car.drive import KICK_RAMP_S, StartAssist
from car.hardware import NullHardware

DT = 0.02


def cfg(**over):
    c = {p.key: p.default for p in PARAMS}
    c.update(over)
    return c


def run(sa, c, cmds, linked=True, servo=True, moving=None, enabled=True):
    """Feed a list of (left, right) commands, one per 20 ms tick; returns the outputs."""
    return [sa.apply(DT, l, r, c, linked=linked, servo=servo, enabled=enabled, moving=moving) for l, r in cmds]


def test_a_small_command_from_rest_gets_the_kick_then_glides_to_the_command():
    c = cfg()
    out = run(StartAssist(), c, [(20, 20)] * 30)
    left = [o[0] for o in out]
    hold = int(c["start_kick_ms"] / 1000 / DT)
    assert all(v == pytest.approx(c["start_kick_pct"]) for v in left[:hold])           # 45 % for 200 ms
    assert left[-1] == pytest.approx(20) and out[-1][1] == pytest.approx(20)           # then the command
    glide = left[hold - 1:hold + int(KICK_RAMP_S / DT) + 2]
    assert all(a >= b for a, b in zip(glide, glide[1:]))                                # smoothly down, no jump
    assert max(a - b for a, b in zip(glide, glide[1:])) <= (45 - 20) * DT / KICK_RAMP_S + 1e-6


def test_a_command_above_the_kick_is_never_changed():
    out = run(StartAssist(), cfg(), [(70, 70)] * 5 + [(100, 100)] * 5)
    assert [o[0] for o in out] == [70] * 5 + [100] * 5


def test_a_ramping_command_is_lifted_but_never_lowered():
    cmds = [(min(8 * (i + 1), 80),) * 2 for i in range(15)]     # like the core's acceleration ramp (nitro)
    out = run(StartAssist(), cfg(), cmds)
    for (cmd, _), (o, _) in zip(cmds, out):
        assert o >= cmd
    assert out[-1][0] == 80


def test_both_rear_motors_are_kicked_together_keeping_their_balance():
    out = run(StartAssist(), cfg(), [(18, 22)])
    left, right = out[0]
    assert right == pytest.approx(45)
    assert left / right == pytest.approx(18 / 22)


def test_no_kick_when_stopped_by_the_emergency_stop_or_a_lost_link():
    sa = StartAssist()
    assert run(sa, cfg(), [(20, 20)] * 3, enabled=False) == [(20, 20)] * 3
    assert not sa.kicking


def test_no_kick_at_zero_command_and_when_the_assist_is_off():
    assert run(StartAssist(), cfg(), [(0, 0)] * 5) == [(0, 0)] * 5
    assert run(StartAssist(), cfg(start_mode="off"), [(20, 20)] * 5) == [(20, 20)] * 5


def test_braking_during_the_kick_is_immediate():
    sa = StartAssist()
    run(sa, cfg(), [(20, 20)] * 3)
    assert sa.kicking
    assert run(sa, cfg(), [(0, 0)]) == [(0, 0)]
    assert not sa.kicking
    sa = StartAssist()
    run(sa, cfg(), [(20, 20)] * 3)
    assert run(sa, cfg(), [(8, 8)]) == [(8, 8)]          # slowing down hard: the kick lets go at once


def test_reversing_is_immediate_and_not_kicked():
    sa = StartAssist()
    run(sa, cfg(), [(20, 20)] * 30)                       # rolling forward, kick long finished
    out = run(sa, cfg(), [(-20, -20)] * 3)
    assert out == [(-20, -20)] * 3 and not sa.kicking


def test_a_short_release_is_not_a_start_from_rest():
    sa = StartAssist()
    run(sa, cfg(), [(20, 20)] * 30 + [(0, 0)] * 5)        # released for 0.1 s: the car is still rolling
    assert run(sa, cfg(), [(20, 20)])[0] == (20, 20)
    run(sa, cfg(), [(0, 0)] * 25)                         # 0.5 s: it has stopped
    assert run(sa, cfg(), [(20, 20)])[0][0] == pytest.approx(45)


def test_the_odometry_overrides_the_guess():
    sa = StartAssist()
    run(sa, cfg(), [(0, 0)] * 50)
    assert run(sa, cfg(), [(20, 20)], moving=True)[0] == (20, 20)       # still coasting / pushed: no kick
    sa = StartAssist()
    run(sa, cfg(), [(20, 20)] * 30 + [(0, 0)] * 2)
    assert run(sa, cfg(), [(20, 20)], moving=False)[0][0] == pytest.approx(45)   # stopped quickly: kick


def test_differential_mode_kicks_each_wheel_on_its_own():
    sa = StartAssist()
    out = run(sa, cfg(), [(20, 0)] * 20 + [(20, 20)], linked=False, servo=False)
    assert out[0] == (pytest.approx(45), 0)
    assert out[-1] == (pytest.approx(20), pytest.approx(45))     # left rolls already, right starts now


def test_spinning_on_the_spot_kicks_both_wheels_in_their_own_direction():
    out = run(StartAssist(), cfg(), [(30, -30)], linked=False, servo=True)
    assert out[0] == (pytest.approx(45), pytest.approx(-45))


def test_shimmy_wiggles_the_steering_only_during_the_kick():
    sa, c = StartAssist(), cfg(start_mode="shimmy")
    offsets = []
    for _ in range(25):
        sa.apply(DT, 20, 20, c, linked=True, servo=True)
        offsets.append(sa.steer_offset_deg)
    hold = int(c["start_kick_ms"] / 1000 / DT)
    assert max(offsets[:hold]) > 5 and min(offsets[:hold]) < -5        # both ways, about +/- 12 deg
    assert all(abs(o) <= c["start_shimmy_deg"] + 1e-9 for o in offsets)
    assert offsets[-1] == 0.0


def test_steer_angle_stays_within_the_steering_range():
    sa, c = StartAssist(), cfg(start_mode="shimmy")
    sa.steer_offset_deg = 12.0
    assert sa.steer_angle(90 + 30, c) == 90 + c["steer_max_deg"]
    assert sa.steer_angle(90, c) == 102


def test_shimmy_in_differential_mode_alternates_the_wheels():
    sa = StartAssist()
    out = run(sa, cfg(start_mode="shimmy"), [(20, 20)] * 10, linked=False, servo=False)
    diffs = [l - r for l, r in out]
    assert max(diffs) > 10 and min(diffs) < -10
    assert sa.steer_offset_deg == 0.0


def test_a_stuck_car_is_kicked_again_harder_then_an_alert_is_raised():
    sa, c = StartAssist(), cfg()
    levels, alerts = [], []
    for i in range(int(6.0 / DT)):
        left, _ = sa.apply(DT, 20, 20, c, moving=False)
        levels.append(left)
        if sa.alert:
            alerts.append((i, sa.pop_alert()))
    starts = [0] + [i for i in range(1, len(levels)) if levels[i] > levels[i - 1] + 1]
    assert len(starts) == 1 + c["stall_retries"]           # first kick + 3 retries
    assert [round(levels[i]) for i in starts] == [45, 53, 61, 69]      # each retry a little harder
    assert len(alerts) == 1 and "does not move" in alerts[0][1]
    assert alerts[0][0] > starts[-1]
    assert min(b - a for a, b in zip(starts, starts[1:])) * DT >= c["stall_s"]   # not kicking non-stop
    assert levels[-1] == pytest.approx(20)                 # gave up: back to the plain command


def test_no_stall_kicks_without_odometry_or_while_moving():
    for moving in (None, True):
        sa = StartAssist()
        out = run(sa, cfg(), [(20, 20)] * 200, moving=moving)
        assert sa.kicks <= 1 and sa.alert is None
        assert out[-1] == (20, 20)


def test_moving_again_forgets_the_retries():
    sa, c = StartAssist(), cfg()
    for _ in range(int(1.5 / DT)):
        sa.apply(DT, 20, 20, c, moving=False)
    assert sa.retries >= 1
    for _ in range(int(1.2 / DT)):
        sa.apply(DT, 20, 20, c, moving=True)
    assert sa.retries == 0


# ---- in the car's control loop -----------------------------------------------------------------------------
def make_core(tmp_path, **settings):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    for k, v in settings.items():
        core.cfg.set(k, v)
    core.link_ok = True
    return core


def ticks(core, target, n, steer=0.0, diff=False):
    out = []
    for _ in range(n):
        core._apply_motion(target, steer, DT, False, diff)
        out.append((core.hw.state["drive"], core.hw.state.get("steer")))
    return out


def test_core_a_20_percent_command_from_rest_gets_the_kick_then_20(tmp_path):
    core = make_core(tmp_path, steer_mode="servo")
    out = ticks(core, 20.0, 30)
    drive = [d for d, _ in out]
    assert drive[0] == (45, 45)                              # first tick: the kick, not a stalled 8-18 %
    assert all(d == (45, 45) for d in drive[:10])            # for 200 ms
    assert drive[-1] == (20, 20)                             # then exactly the command
    assert core.wheels == (20, 20)


def test_core_differential_mode_is_kicked_too(tmp_path):
    core = make_core(tmp_path, steer_mode="differential")
    drive = [d for d, _ in ticks(core, 20.0, 30)]
    moving = [d for d in drive if d != (0, 0)]     # (the first 8 % tick is below min_drive / 2: wheels off)
    assert moving[0] == (45, 45) and drive[-1] == (20, 20)


def test_core_no_kick_when_emergency_stopped_or_at_zero(tmp_path):
    core = make_core(tmp_path)
    core.estop = True
    assert [d for d, _ in ticks(core, 20.0, 5)] == [(0, 0)] * 5
    core = make_core(tmp_path)
    assert [d for d, _ in ticks(core, 0.0, 5)] == [(0, 0)] * 5    # e.g. the autopilot waiting for an obstacle


def test_core_motor_reversed_kicks_the_right_way(tmp_path):
    core = make_core(tmp_path, motor_reversed=True)
    assert ticks(core, 20.0, 1)[0][0] == (-45, -45)


def test_core_shimmy_wiggles_the_steering_servo_then_centres_it(tmp_path):
    core = make_core(tmp_path, start_mode="shimmy", steer_mode="servo")
    steer = [s for _, s in ticks(core, 20.0, 30)]
    assert max(steer[:10]) > 95 and min(steer[:10]) < 85
    assert steer[-1] == 90


def test_core_stuck_car_raises_one_alert(tmp_path):
    core = make_core(tmp_path)
    core.vodo.moving_at = lambda now: False            # the camera says: the floor does not move
    ticks(core, 20.0, int(5.0 / DT))
    stalls = [e for e in core.events if e["kind"] == "stall"]
    assert len(stalls) == 1 and stalls[0]["level"] == "warn"


def test_core_snapshot_reports_odometry_and_start_assist(tmp_path):
    core = make_core(tmp_path)
    ticks(core, 20.0, 2)
    v = core.snapshot()["vodo"]
    for key in ("speed_mps", "moving", "quality", "suggest_car_speed_mps", "samples", "kicking"):
        assert key in v
    assert v["kicking"] is True and v["speed_mps"] is None and v["samples"] == 0

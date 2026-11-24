import time
from car.core import CarCore
from car.hardware import NullHardware


def make_core(tmp_path, **cfg):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    for k, v in cfg.items():
        core.cfg.set(k, v)
    core.link_ok = True
    return core


def drive(core, steer, throttle_pct=40.0, diff=False):
    core.speed = 0.0
    core._apply_motion(throttle_pct, steer, 5.0, False, diff)     # big dt: no acceleration ramp
    return core.hw.state


def test_servo_steers_with_equal_wheel_speeds(tmp_path):
    core = make_core(tmp_path, steer_mode="servo")
    state = drive(core, 0.5)
    left, right = state["drive"]
    assert left == right > 0
    assert state["steer"] < 90          # right turn = below 90 degrees (Freenove convention)


def test_holding_x_adds_differential_steering_on_top_of_the_servo(tmp_path):
    core = make_core(tmp_path, steer_mode="servo")
    plain = dict(drive(core, 0.5, diff=False))
    held = dict(drive(core, 0.5, diff=True))
    assert held["steer"] == plain["steer"]            # the servo still turns the wheels
    assert held["drive"][0] > held["drive"][1]        # and the left wheel runs faster: tighter right turn
    assert plain["drive"][0] == plain["drive"][1]


def test_holding_x_spins_the_car_on_the_spot(tmp_path):
    core = make_core(tmp_path, steer_mode="servo")
    left, right = drive(core, 1.0, throttle_pct=0.0, diff=True)["drive"]
    assert left > 0 > right


def test_releasing_x_goes_back_to_servo_only(tmp_path):
    core = make_core(tmp_path, steer_mode="servo")
    drive(core, 0.5, diff=True)
    left, right = drive(core, 0.5, diff=False)["drive"]
    assert left == right


def test_balance_applies_in_servo_mode_too(tmp_path):
    core = make_core(tmp_path, steer_mode="servo", balance=0.1)
    left, right = drive(core, 0.0)["drive"]
    assert right > left


def test_kart_mode_switches_on_and_off(tmp_path):
    core = make_core(tmp_path)
    core.handle({"t": "kart", "on": True}, cid=None)
    core.set_kart(True)
    assert core.kart.active and core.snapshot()["kart"]["active"]
    core.set_kart(False)
    assert not core.kart.active


def test_space_the_emergency_stop_ends_kart_mode(tmp_path):
    core = make_core(tmp_path)
    core.set_kart(True)
    core.emergency_stop()
    assert core.estop and not core.kart.active and core.sound.theme == "normal"
    core.set_kart(True)                                  # refused while stopped
    assert not core.kart.active


def test_losing_the_connection_ends_kart_mode(tmp_path):
    core = make_core(tmp_path)
    core.set_kart(True)
    core._link_lost()
    assert not core.kart.active

def _line_seen(core, offset_m=0.02, length=0.4, conf=0.9, age=0.0, at=None):
    from car.tracker import TrackResult
    now = time.time() if at is None else at
    core.vision.result = TrackResult(found=True, metric=True, coef=(0.0, 0.0, offset_m), z_span=(0.2, 0.2 + length),
                                     conf=conf, frame_id=1, ts=now - age, offset_m=offset_m, reason="ok")
    return now


def test_the_autopilot_refuses_to_start_without_a_line(tmp_path):
    core = make_core(tmp_path)
    core.vision.result.frame_id = -1                       # nothing seen yet
    core._watch_line(time.time())
    core.pan_t, core.tilt_t = float(core.cfg["line_pan"]), float(core.cfg["line_tilt"])   # already at the Line view
    core.set_autopilot(True)
    assert core.mode == "manual" and core.events[-1]["kind"] == "blocked"


def test_autopilot_off_the_line_view_moves_the_head_then_gives_up_without_a_line(tmp_path):
    core = make_core(tmp_path)
    core.vision.result.frame_id = -1
    core.pan_t, core.tilt_t = float(core.cfg["line_pan"]) + 30, float(core.cfg["line_tilt"]) + 20
    core.set_autopilot(True)
    assert core.mode == "manual" and core._auto_arm is not None   # armed: the head goes to the Line view first
    assert abs(core.pan_t - float(core.cfg["line_pan"])) < 1e-6
    t0 = time.time()
    for i in range(int(5.0 / 0.02)):                         # longer than the 4 s wait, still no line
        core.last_client = t0 + i * 0.02                     # the phone stays connected
        core._tick(t0 + i * 0.02, 0.02)
    assert core.mode == "manual" and core._auto_arm is None
    assert any(e["kind"] == "blocked" for e in list(core.events)[-3:])


def test_the_autopilot_needs_a_steady_centred_line(tmp_path):
    core = make_core(tmp_path)
    now = _line_seen(core)
    core._watch_line(now)
    assert core.line_usable and not core.line_ready        # seen, but not for long enough yet
    core.set_autopilot(True)
    assert core.mode == "manual"
    _line_seen(core, at=now + 0.5)                         # a fresh frame, same steady line
    core._watch_line(now + 0.5)
    assert core.line_ready
    core.set_autopilot(True)
    assert core.mode == "auto"


def test_a_line_far_to_the_side_is_not_a_start_position(tmp_path):
    core = make_core(tmp_path)
    now = _line_seen(core, offset_m=0.30)                  # 30 cm off to one side: a blob at the edge, not the line we are on
    core._watch_line(now)
    _line_seen(core, offset_m=0.30, at=now + 1.0)
    core._watch_line(now + 1.0)
    assert core.line_usable and not core.line_ready


def test_a_short_scrap_of_line_is_not_usable(tmp_path):
    core = make_core(tmp_path)
    now = _line_seen(core, length=0.05)
    core._watch_line(now)
    assert not core.line_usable
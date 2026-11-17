import pytest

from car.drive import apply_balance, lift_stall, mix_differential


def test_straight_gives_equal_wheels():
    assert mix_differential(40, 0, 0.9, 30) == (40, 40)


def test_right_turn_makes_the_left_wheel_faster():
    left, right = mix_differential(40, 0.5, 0.9, 30)
    assert left > 40 > right


def test_left_turn_makes_the_right_wheel_faster():
    left, right = mix_differential(40, -0.5, 0.9, 30)
    assert right > 40 > left


def test_stopped_car_spins_on_the_spot():
    left, right = mix_differential(0, 1.0, 0.9, 30)
    assert left == 30 and right == -30


def test_turn_radius_is_kept_when_a_wheel_would_exceed_full_power():
    left, right = mix_differential(100, 0.8, 0.9, 30)
    assert max(abs(left), abs(right)) == pytest.approx(100)
    full_l, full_r = 100 + 0.8 * 120, 100 - 0.8 * 120
    assert left / right == pytest.approx(full_l / full_r)


def test_same_steering_follows_the_same_curve_at_any_speed():
    # With no spin floor the left/right ratio depends only on the steering value.
    a = mix_differential(30, 0.4, 0.9, 0)
    b = mix_differential(60, 0.4, 0.9, 0)
    assert a[0] / a[1] == pytest.approx(b[0] / b[1])


def test_slow_wheels_are_switched_off_or_lifted_to_the_minimum():
    assert lift_stall(5, 20) == 0
    assert lift_stall(12, 20) == 20
    assert lift_stall(-50, 20) == -50
    assert lift_stall(-12, 20) == -20


def test_balance_shifts_power_to_one_side():
    left, right = apply_balance(50, 50, 0.1)
    assert right > 50 > left
    assert max(apply_balance(100, 100, 0.2)) <= 100

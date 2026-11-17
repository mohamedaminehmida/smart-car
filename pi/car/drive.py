"""Wheel-speed mixing for steering with the two driven wheels (no steering servo)."""


def mix_differential(v, steer, ratio, floor):
    """Left/right wheel percent for forward speed v and steering -1..+1 (+ = turn right).

    The speed difference is steer * (ratio * |v| + floor): proportional to speed, so a given
    steering value follows the same curve at any speed, plus a floor so the car can turn on
    the spot when it is stopped. If a wheel would exceed 100 %, both are scaled down together
    so the turn radius is kept.
    """
    d = steer * (ratio * abs(v) + floor)
    left, right = v + d, v - d
    peak = max(abs(left), abs(right))
    if peak > 100.0:
        left, right = left * 100.0 / peak, right * 100.0 / peak
    return left, right


def apply_balance(left, right, balance):
    """Compensate unequal motors: balance > 0 gives the right wheel more power (and the left less)."""
    left, right = left * (1.0 - balance), right * (1.0 + balance)
    peak = max(abs(left), abs(right))
    if peak > 100.0:
        left, right = left * 100.0 / peak, right * 100.0 / peak
    return left, right


def lift_stall(w, min_drive):
    """Motors stall below a minimum power: switch a slow wheel off, or lift it to the minimum."""
    if abs(w) < 0.5 * min_drive:
        return 0.0
    return (1.0 if w > 0 else -1.0) * max(abs(w), min_drive)

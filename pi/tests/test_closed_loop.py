"""Toy closed-loop check: tracker + controller + wheel mixing driving a differential-drive car.

Not a substitute for tuning on the real car, but it catches wrong signs, instability
and heavy overshoot in the control chain.
"""
import math

import cv2
import numpy as np

from car.config import Config
from car.controller import SteeringController
from car.drive import lift_stall, mix_differential
from car.tracker import LineTracker

PX_PER_M = 1200.0
TRACK = 0.15  # distance between the two driven wheels, metres
CAR_SPEED_AT_100 = 0.9  # m/s


def render(offset_m, heading):
    img = np.full((480, 640, 3), (60, 64, 68), np.uint8)
    xb = 320 - PX_PER_M * offset_m
    xt = xb - 480 * math.tan(heading)
    cv2.line(img, (int(xb), 479), (int(xt), 0), (235, 235, 235), 34, cv2.LINE_AA)
    return img


def run(tmp_path, offset0, heading0=0.0, speed_pct=None, seconds=10.0, nitro=False):
    cfg = Config(str(tmp_path / "c.json"))
    if speed_pct:
        cfg.set("auto_speed", speed_pct)
    tracker, ctrl = LineTracker(), SteeringController()
    offset, heading = offset0, heading0
    dt, frame_dt, latency = 0.02, 0.05, 0.10
    t, next_frame, pending = 0.0, 0.0, []
    res, steer = None, 0.0
    trace = []
    fid = 0
    while t < seconds:
        if t >= next_frame:
            pending.append((t + latency, tracker.process(render(offset, heading), cfg, ts=t + latency, frame_id=fid)))
            fid += 1
            next_frame += frame_dt
        while pending and pending[0][0] <= t:
            res = pending.pop(0)[1]
        out = ctrl.update(res, cfg, t, dt, nitro)
        left, right = mix_differential(out.speed, out.steer, cfg["turn_ratio"], cfg["turn_floor"])
        left, right = lift_stall(left, cfg["min_drive"]), lift_stall(right, cfg["min_drive"])
        k = CAR_SPEED_AT_100 / 100.0
        v = (left + right) / 2.0 * k
        heading += (left - right) * k / TRACK * dt     # faster left wheel turns the car right
        offset += v * math.sin(heading) * dt
        trace.append(offset)
        t += dt
    return np.array(trace)


def test_converges_without_much_overshoot(tmp_path):
    trace = run(tmp_path, 0.08)
    assert abs(trace[-1]) < 0.01
    overshoot = -trace.min() if trace.min() < 0 else 0.0
    assert overshoot < 0.25 * 0.08


def test_converges_from_the_other_side(tmp_path):
    trace = run(tmp_path, -0.08)
    assert abs(trace[-1]) < 0.01
    assert trace.max() < 0.25 * 0.08


def test_stable_at_full_speed(tmp_path):
    trace = run(tmp_path, 0.06, nitro=True, seconds=8.0)
    assert np.abs(trace[-100:]).max() < 0.03


def test_recovers_from_a_crooked_start(tmp_path):
    trace = run(tmp_path, 0.0, heading0=math.radians(15))
    assert np.abs(trace[-100:]).max() < 0.01


def test_stable_at_sixty_percent(tmp_path):
    trace = run(tmp_path, 0.08, speed_pct=60, seconds=8.0)
    assert np.abs(trace[-100:]).max() < 0.01
    assert -trace.min() < 0.25 * 0.08

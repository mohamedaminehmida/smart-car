"""Auto view: where should the camera look to follow the line? ([G], round 4, November 2026)

The team chose the line view "randomly": the first real runs looked only ~20 deg down from 9 cm, half of the
picture was walls and windows, and their reflections on the glossy floor were followed as the line. This module
chooses the default line view (pan, tilt) from the calibrated geometry instead, and explains its choice in numbers.

What matters, and which way each pushes the camera:
  looking STEEPER (more down) is better for everything except seeing far:
    * no walls / windows: the top row of the picture must hit the FLOOR before the floor ends (the wall), with a
      margin - never the horizon;
    * blind zone: the floor between the car and the bottom row of the picture is not seen - smaller is better;
    * resolution: the tape is bigger in pixels, its edges sharper;
    * reflections: a glossy floor mirrors windows and lamps at grazing angles; seen from above it is just floor.
  looking FLATTER (further) is needed for speed: the car must see at least as far as it needs to react and stop,
      look = reaction time x speed + speed^2 / (2 x braking) + a margin,
    and never less than `view_look_min_cm` (enough tape in view to measure its direction and to see a bend coming).
So the best view is the STEEPEST one whose top (minus a margin of rows) still reaches the look-ahead distance -
then the hard limits are checked (servo range, floor limit, tape wide enough in pixels at the look-ahead distance).
Faster -> flatter (monotonic). In glare / clutter the look-ahead is shortened (and the pilot slows down, gaze.py).

The pan is the one that looks along the car's axis (yaw 0): bends are handled while driving by the gaze controller.

    best_view(cfg, speed_mps, conditions) -> (pan, tilt, explanation)
conditions (all optional): {"glare": 0..1, "floor_limit_m": distance where the floor ends (from [P]'s
`floor_limit_v`, see floor_limit_m()), "look_m": force the look-ahead distance}.
"""
import math

import numpy as np

from .camera_pose import camera_at, pose_to_servo, servo_to_pose

TOP_MARGIN = 0.06          # share of the picture's rows kept free above the look-ahead point
WIDTH, HEIGHT = 640, 480


def _f(cfg, key, default):
    try:
        return float(cfg[key])
    except (KeyError, TypeError, ValueError):
        return default


def stopping_distance_m(cfg, speed_mps):
    """Distance covered before the car stands still: reaction (vision latency + servo lag + control) then braking."""
    v = max(float(speed_mps), 0.0)
    react = _f(cfg, "view_react_s", 0.35) + _f(cfg, "cam_servo_lag_s", 0.08)
    return v * react + v * v / (2.0 * max(braking_mps2(cfg), 0.1))


def braking_mps2(cfg):
    """The braking the pilot really plans with: the speed mode's ([T] `drive_profile`: guide brakes gently, race
    harder) and the safety knob's, from car/safety.py; the plain Param when that is not available."""
    try:
        from .safety import safety_profile
        return float(safety_profile(cfg).decel)
    except Exception:
        return _f(cfg, "auto_decel", 0.8)


def look_distance_m(cfg, speed_mps, glare=0.0):
    """How far ahead the camera must see at this speed (m, from the point under the lens)."""
    need = 1.25 * stopping_distance_m(cfg, speed_mps) + 0.15
    look = max(_f(cfg, "view_look_min_cm", 45.0) / 100.0, need)
    return look * (1.0 - 0.3 * min(max(float(glare), 0.0), 1.0))


def view_metrics(cfg, pan, tilt, look_m=None):
    """What the camera sees at servo angles (pan, tilt): numbers for the explanation and the UI."""
    cam = camera_at(cfg, pan, tilt, WIDTH, HEIGHT)
    yaw = math.radians(cam.yaw_deg)
    ax = np.array([math.sin(yaw), math.cos(yaw)])           # the viewing direction on the floor

    def along(u, v):
        X, Z = cam.pixel_to_ground(np.array([u]), np.array([v]))
        return float(X[0] * ax[0] + Z[0] * ax[1]) if np.isfinite(Z[0]) else float("inf")

    near = along(cam.cx, HEIGHT - 1)
    far = along(cam.cx, 0.0)
    far_margin = along(cam.cx, TOP_MARGIN * HEIGHT)
    out = {"pan": round(float(pan), 1), "tilt": round(float(tilt), 1), "yaw_deg": round(cam.yaw_deg, 1),
           "pitch_deg": round(cam.pitch_deg, 1), "near_cm": round(near * 100.0, 1),
           "far_cm": None if not math.isfinite(far) else round(far * 100.0, 1),
           "far_margin_cm": None if not math.isfinite(far_margin) else round(far_margin * 100.0, 1),
           "horizon_row": round(cam.horizon_v(), 0), "sees_horizon": bool(cam.horizon_v() > 0.0),
           "lens_cm": round(cam.height_m * 100.0, 1)}
    if look_m is not None:
        # size of the tape and of one pixel at the look-ahead distance, on the car's viewing axis
        X0, Z0 = cam.lens_x_m + ax[0] * look_m, cam.lens_z_m + ax[1] * look_m
        tape = _f(cfg, "tape_width_cm", 5.0) / 100.0
        px = cam.ground_to_pixel(np.array([X0 - 0.5 * tape * ax[1], X0 + 0.5 * tape * ax[1]]),
                                 np.array([Z0 + 0.5 * tape * ax[0], Z0 - 0.5 * tape * ax[0]]))
        w = float(abs(px[1, 0] - px[0, 0]))
        out["tape_px"] = round(w, 1)
        out["mm_per_px"] = round(tape * 1000.0 / w, 2) if w > 0.1 else None
        out["look_row"] = round(float(px[:, 1].mean()), 0)
    return out


def floor_limit_m(cfg, pan, tilt, floor_limit_v):
    """[P]'s `TrackResult.floor_limit_v` (image row above which the picture is not floor) as a distance on the
    floor (m) with the head at (pan, tilt); None when unknown or above the horizon."""
    if floor_limit_v is None:
        return None
    cam = camera_at(cfg, pan, tilt, WIDTH, HEIGHT)
    X, Z = cam.pixel_to_ground(np.array([cam.cx]), np.array([float(floor_limit_v)]))
    return float(math.hypot(X[0], Z[0])) if np.isfinite(Z[0]) else None


def floor_prior_row(cfg, pan, tilt, limit_m=None, width=WIDTH, height=HEIGHT):
    """The geometric prior for [P]'s floor-limit estimate: the image row (at the middle column, full-frame pixels)
    where the floor at `limit_m` (default: Param view_far_limit_cm) is seen; rows above it are beyond that distance
    (walls, far reflections). Clamped to the picture; 0 = the whole picture is nearer than the limit."""
    cam = camera_at(cfg, pan, tilt, width, height)
    d = _f(cfg, "view_far_limit_cm", 150.0) / 100.0 if limit_m is None else float(limit_m)
    depress = math.atan2(cam.height_m, max(d, 0.01))
    v = cam.cy + cam.fy * math.tan(depress - math.radians(cam.pitch_deg)) / max(math.cos(math.radians(cam.roll_deg)), 0.5)
    return float(min(max(v, 0.0), height - 1.0))


def best_view(cfg, speed_mps=0.0, conditions=None):
    """The line view for this speed: (pan, tilt, explanation). See the module docstring for the reasoning.

    explanation: dict with the numbers (pitch, blind zone `near_cm`, far edge, look-ahead wanted and why, tape size
    in pixels and mm per pixel at the look-ahead distance, the limits that were hit) and `text`, one sentence for
    the console."""
    cond = conditions or {}
    v = max(float(speed_mps), 0.0)
    glare = float(cond.get("glare", 0.0) or 0.0)
    stop = stopping_distance_m(cfg, v)
    look = float(cond["look_m"]) if cond.get("look_m") else look_distance_m(cfg, v, glare)
    far_limit = cond.get("floor_limit_m") or _f(cfg, "view_far_limit_cm", 150.0) / 100.0
    limits = []
    if look > 0.9 * far_limit:                       # the floor ends before the look-ahead distance: look less far
        look = 0.9 * far_limit
        limits.append("floor limit")
    look_wanted = look_distance_m(cfg, v, glare)
    pan = float(cfg["cam_calib_pan"])
    lo, hi = float(cfg["cam_tilt_min"]), float(cfg["cam_tilt_max"])
    pan = min(max(pan, float(cfg["cam_pan_min"])), float(cfg["cam_pan_max"]))
    gain = float(cfg["cam_tilt_gain"]) or 1.0

    def far_of(tilt, row=TOP_MARGIN * HEIGHT):
        cam = camera_at(cfg, pan, tilt, WIDTH, HEIGHT)
        _, Z = cam.pixel_to_ground(np.array([cam.cx]), np.array([row]))
        return float(Z[0]) if np.isfinite(Z[0]) else float("inf")

    # far_of() grows as the camera looks up: bisection on the pitch for far_of = look, between "straight down"
    # and "horizontal", then back to servo degrees and the servo range.
    def tilt_for(pitch):
        return pose_to_servo(cfg, 0.0, pitch)[1]

    p_cap = min(max(_f(cfg, "view_max_pitch_deg", 80.0), 10.0), 88.0)   # steeper, the camera sees its own car / bracket
    p_lo, p_hi = 2.0, p_cap                          # pitch: flat .. steep
    for _ in range(18):                              # 78 deg / 2^18: far below a servo degree
        mid = 0.5 * (p_lo + p_hi)
        if far_of(tilt_for(mid)) >= look:
            p_lo = mid                               # still sees far enough: can look steeper
        else:
            p_hi = mid
    tilt = tilt_for(p_lo)
    step = 1.0                                       # line_tilt is saved in whole servo degrees
    tilt = round(tilt / step) * step
    while far_of(tilt) < look and lo <= tilt - math.copysign(step, gain) <= hi:
        tilt -= math.copysign(step, gain)            # rounding must not lose the look-ahead: one notch flatter
    # HARD: the very top row of the picture must still be floor (nearer than where the floor ends)
    walls = False
    while far_of(tilt, 0.0) > far_limit and lo <= tilt + math.copysign(step, gain) <= hi:
        tilt += math.copysign(step, gain)            # steeper, even if that costs look-ahead
        walls = True
    while servo_to_pose(cfg, pan, tilt).pitch_deg > p_cap + 0.5 and lo <= tilt - math.copysign(step, gain) <= hi:
        tilt -= math.copysign(step, gain)
        if "steepest view of this head" not in limits:
            limits.append("steepest view of this head")
    if walls:
        look = min(look, far_of(tilt))
        if "floor limit" not in limits:
            limits.append("floor limit")
    if tilt < lo or tilt > hi:
        tilt = min(max(tilt, lo), hi)
        limits.append("tilt servo range")
    m = view_metrics(cfg, pan, tilt, look)
    min_px = _f(cfg, "view_min_tape_px", 12.0)
    if m.get("tape_px") is not None and m["tape_px"] < min_px:
        limits.append("tape small in the picture")
    if m["sees_horizon"]:
        limits.append("horizon in the picture")
    # the fastest speed this view is good for (its far edge = the look-ahead of that speed)
    v_ok = None
    if m["far_margin_cm"] is not None:
        a, b = 0.0, 3.0
        for _ in range(16):
            c = 0.5 * (a + b)
            a, b = (c, b) if look_distance_m(cfg, c, glare) <= m["far_margin_cm"] / 100.0 + 1e-6 else (a, c)
        v_ok = a
    exp = dict(m, speed_mps=round(v, 2), stop_cm=round(stop * 100.0, 1), look_cm=round(look * 100.0, 1),
               look_wanted_cm=round(look_wanted * 100.0, 1),
               floor_limit_cm=round(far_limit * 100.0), glare=round(glare, 2), limits=limits,
               ok_up_to_mps=None if v_ok is None else round(v_ok, 2),
               calibrated=bool(_get_bool(cfg, "cam_calibrated")))
    far_txt = "the horizon" if m["far_cm"] is None else f"{m['far_cm']:.0f} cm"
    exp["text"] = (f"Auto view: tilt {tilt:.1f} (camera {m['pitch_deg']:.0f} deg down). Sees the floor from "
                   f"{m['near_cm']:.0f} cm (blind zone) to {far_txt}. At {v:.2f} m/s the car needs "
                   f"{stop * 100:.0f} cm to stop, so it must see {look * 100:.0f} cm ahead; there the tape is "
                   f"{m.get('tape_px') or 0:.0f} px wide ({m.get('mm_per_px') or 0:.1f} mm per pixel)."
                   + (f" Good up to {v_ok:.2f} m/s." if v_ok is not None else "")
                   + (f" (It would like to see {look_wanted * 100:.0f} cm: slow down or raise the camera.)"
                      if look_wanted > look + 0.02 else "")
                   + (f" Limits: {', '.join(limits)}." if limits else "")
                   + ("" if exp["calibrated"] else " Camera not calibrated: approximate."))
    return pan, tilt, exp


def _get_bool(cfg, key):
    try:
        return bool(cfg[key])
    except (KeyError, TypeError):
        return False


def cruise_speed_mps(cfg):
    """The speed the autopilot plans to cruise at: what the default view is chosen for. Through car/safety.py, so
    the safety knob, [T]'s speed mode (`drive_profile` guide / normal / race) and the user's `speed_override_mps`
    are all included."""
    try:
        from .safety import safety_profile
        return float(safety_profile(cfg).cruise_mps)
    except Exception:
        return _f(cfg, "auto_speed", 35.0) / 100.0 * _f(cfg, "car_speed_mps", 0.5)


def apply_auto_view(cfg, speed_mps=None, conditions=None):
    """Compute the Auto view for the cruise speed and save it as the line view (line_pan / line_tilt).
    Returns the explanation."""
    v = cruise_speed_mps(cfg) if speed_mps is None else speed_mps
    pan, tilt, exp = best_view(cfg, v, conditions)
    cfg.set("line_pan", pan)
    cfg.set("line_tilt", tilt)
    exp["saved"] = {"line_pan": cfg["line_pan"], "line_tilt": cfg["line_tilt"]}
    return exp


__all__ = ["best_view", "view_metrics", "look_distance_m", "stopping_distance_m", "floor_limit_m", "floor_prior_row",
           "apply_auto_view", "cruise_speed_mps", "servo_to_pose"]

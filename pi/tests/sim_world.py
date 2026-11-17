"""Closed-loop test bench: simulated floor -> real camera model -> real detector -> real pilot -> car.

The floor is a tape path in world coordinates (X right, Z forward, heading clockwise from +Z). The camera image
is rendered with the same pinhole model the detector inverts, so the whole chain (bird's-eye warp, top-hat,
curve fit, latency compensation, pure pursuit, wheel mix) is exercised exactly as on the car. What it cannot
tell: real motor dynamics, lens distortion, lighting. Real tuning is still needed.
"""
import math

import cv2
import numpy as np

from car.config import Config
from car.controller import PathFollower
from car.drive import lift_stall, mix_differential
from car.geometry import CameraModel
from car.perception import Perception

TAPE_M = 0.05
CAMERA = CameraModel(width=640, height=480, hfov_deg=66.0, height_m=0.12, pitch_deg=20.0)


def straight(length=4.0):
    z = np.arange(-0.5, length, 0.01)
    return np.stack([np.zeros_like(z), z], 1)


def s_curve(amplitude=0.20, wavelength=1.6, length=7.0):
    z = np.arange(-0.5, length, 0.01)
    return np.stack([amplitude * np.sin(2 * math.pi * z / wavelength), z], 1)


def corner(radius=0.5, angle_deg=90.0, lead=1.0, tail=1.0):
    """Straight, then an arc turning right, then straight again."""
    pts = [(0.0, z) for z in np.arange(-0.5, lead, 0.01)]
    for a in np.arange(0.0, math.radians(angle_deg), 0.01 / radius):
        pts.append((radius * (1 - math.cos(a)), lead + radius * math.sin(a)))
    x0, z0 = pts[-1]
    a_end = math.radians(angle_deg)
    for d in np.arange(0.01, tail, 0.01):
        pts.append((x0 + d * math.sin(a_end), z0 + d * math.cos(a_end)))
    return np.array(pts)


def arc_length(path):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]


def with_gaps(path, gaps):
    """Cut pieces out of the tape: gaps = [(s_start, s_end)] in metres along the path (worn or missing tape)."""
    s = arc_length(path)
    keep = np.ones(len(path), bool)
    for a, b in gaps:
        keep &= ~((s >= a) & (s <= b))
    return path, keep


def zigzag(legs=((1.0, 0.0), (0.6, 60.0), (1.2, -10.0))):
    """Straight legs joined by sharp corners (no rounding): [(length_m, heading change in deg before the leg)]."""
    pts, x, z, th = [(0.0, -0.5)], 0.0, -0.5, 0.0
    for length, turn in legs:
        th += math.radians(turn)
        n = int(length / 0.01)
        for _ in range(n):
            x += 0.01 * math.sin(th)
            z += 0.01 * math.cos(th)
            pts.append((x, z))
    return np.array(pts)


def render(path, pose, glare=False, rng=None, tape=TAPE_M, colour=(235, 235, 235)):
    """path: (N, 2) points, or (points, keep_mask) from with_gaps(): the tape is drawn only where keep is True."""
    if isinstance(path, tuple):
        pts, keep_all = path
        img = None
        for seg in np.split(np.arange(len(pts)), np.nonzero(np.diff(keep_all.astype(int)))[0] + 1):
            if keep_all[seg[0]] and len(seg) >= 2:
                img = (render(pts[seg], pose, glare, rng, tape, colour) if img is None
                       else _draw_tape(img, pts[seg], pose, tape, colour))
        return img if img is not None else render(pts[:0], pose, glare, rng, tape, colour)
    px, pz, psi = pose
    img = np.full((480, 640, 3), (60, 64, 68), np.uint8)
    if rng is not None:
        noise = rng.integers(-6, 7, (480, 640, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if glare:   # big reflections of the ceiling lights in the far field: bright, a bit dimmer than the tape, and
        #           SOFT-edged, as on a satin floor (a reflection is blurred, the tape is a crisp physical object)
        layer = img.copy()
        cv2.ellipse(layer, (520, 150), (170, 90), 0, 0, 360, (205, 205, 205), -1)
        cv2.ellipse(layer, (110, 130), (130, 60), 0, 0, 360, (200, 200, 200), -1)
        img = cv2.GaussianBlur(layer, (0, 0), 9)
    return _draw_tape(img, path, pose, tape, colour)


def _draw_tape(img, path, pose, tape=TAPE_M, colour=(235, 235, 235)):
    """Draw the tape as a real band: each 1 cm piece is a quad offset PERPENDICULAR to the path (a sideways leg
    of a corner keeps its 5 cm width), with a round joint where the path turns sharply."""
    px, pz, psi = pose
    if len(path) < 2:
        return img
    dx, dz = path[:, 0] - px, path[:, 1] - pz
    c, s = math.cos(psi), math.sin(psi)
    X, Z = dx * c - dz * s, dx * s + dz * c
    P = np.stack([X, Z], 1)
    seg = np.diff(P, axis=0)
    n = np.hypot(*seg.T)
    ok = n > 1e-6
    t = np.zeros_like(seg)
    t[ok] = seg[ok] / n[ok, None]
    nrm = np.stack([t[:, 1], -t[:, 0]], 1) * tape / 2          # right-hand normal, half a tape wide
    a, b = P[:-1], P[1:]
    quads = np.stack([a - nrm, b - nrm, b + nrm, a + nrm], 1)   # (m, 4, 2)
    keep = ok & (quads[..., 1] > 0.05).all(1) & (quads[..., 1] < 1.8).any(1)
    if not keep.any():
        return img
    q = quads[keep].reshape(-1, 2)
    uv = CAMERA.ground_to_pixel(q[:, 0], q[:, 1]).reshape(-1, 4, 2)
    uv = np.clip(uv, -5000, 5000).astype(np.int32)
    for poly in uv:
        cv2.fillConvexPoly(img, poly, colour)
    # joints of sharp turns: a small disc (octagon on the floor)
    turn = np.abs(np.arctan2(t[1:, 0] * t[:-1, 1] - t[1:, 1] * t[:-1, 0], (t[1:] * t[:-1]).sum(1)))
    ang = np.linspace(0, 2 * math.pi, 9)[:-1]
    for k in np.nonzero(turn > math.radians(5))[0] + 1:
        ring = P[k] + tape / 2 * np.stack([np.cos(ang), np.sin(ang)], 1)
        if (ring[:, 1] > 0.05).all() and P[k, 1] < 1.8:
            poly = CAMERA.ground_to_pixel(ring[:, 0], ring[:, 1])
            cv2.fillConvexPoly(img, np.clip(poly, -5000, 5000).astype(np.int32), colour)
    return img


# ---- things on the floor that are NOT our tape (to train and test the tape classifier) ----------------
def draw_other_line(img, path, pose, width=0.02, colour=(225, 205, 160)):
    """Another line on the floor: thinner, bluish-white (painted line, electrical tape...)."""
    return _draw_tape(img, path, pose, width, colour)


def draw_sole(img, centre, angle_deg, pose, rng, colour=(150, 185, 215), size=(0.10, 0.28)):
    """A shoe sole seen from the car: a beige textured oval lying on the floor (world coordinates)."""
    px, pz, psi = pose
    a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    th = math.radians(angle_deg)
    ex, ez = size[0] / 2 * np.cos(a), size[1] / 2 * np.sin(a)
    wx = centre[0] + ex * math.cos(th) + ez * math.sin(th)
    wz = centre[1] - ex * math.sin(th) + ez * math.cos(th)
    c, s = math.cos(psi), math.sin(psi)
    X, Z = (wx - px) * c - (wz - pz) * s, (wx - px) * s + (wz - pz) * c
    if (Z < 0.06).any():
        return img
    uv = np.clip(CAMERA.ground_to_pixel(X, Z), -5000, 5000).astype(np.int32)
    layer = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(layer, [uv], 255)
    tex = rng.integers(-35, 36, img.shape[:2]).astype(np.int16)
    tex = cv2.GaussianBlur(tex.astype(np.float32), (0, 0), 1.5)
    sole = np.clip(np.array(colour, np.float32)[None, None] + tex[..., None], 0, 255).astype(np.uint8)
    img[layer > 0] = sole[layer > 0]
    return img


def tape_mask(path, pose, tape=TAPE_M):
    """Where our tape is in the image (ground truth for labelling)."""
    img = np.zeros((480, 640, 3), np.uint8)
    if isinstance(path, tuple):
        pts, keep_all = path
        for seg in np.split(np.arange(len(pts)), np.nonzero(np.diff(keep_all.astype(int)))[0] + 1):
            if keep_all[seg[0]] and len(seg) >= 2:
                _draw_tape(img, pts[seg], pose, tape, (255, 255, 255))
    else:
        _draw_tape(img, path, pose, tape, (255, 255, 255))
    return img[..., 0] > 0


def cross_track(path, pose):
    """Signed distance from the car to the path (+ = car is right of the path)."""
    if isinstance(path, tuple):
        path = path[0]
    px, pz, psi = pose
    d = np.hypot(path[:, 0] - px, path[:, 1] - pz)
    i = int(np.argmin(d))
    j = min(i + 1, len(path) - 1)
    tx, tz = path[j] - path[i]
    n = math.hypot(tx, tz) or 1.0
    # left normal of the path direction is (-tz, tx) in (X, Z)
    return float(((px - path[i, 0]) * tz - (pz - path[i, 1]) * tx) / n)


def run(path, tmp_path, start=(0.0, 0.0, 0.0), seconds=8.0, nitro=False, overrides=None, glare=False,
        latency=0.12, frame_dt=0.05, compensate=True, seed=1):
    cfg = Config(str(tmp_path / "sim.json"))
    cfg.set("vision_mode", "birdseye")      # the detector under test is chosen by the test
    for k, v in (overrides or {}).items():
        cfg.set(k, v)
    perception, pilot = Perception(cfg), PathFollower()
    if not compensate:
        pilot._motion_since = lambda t0: (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    vmax, track = float(cfg["car_speed_mps"]), float(cfg["track_width_cm"]) / 100.0
    wheelbase = float(cfg["wheelbase_cm"]) / 100.0
    servo = cfg["steer_mode"] == "servo"
    px, pz, psi = start                      # camera pose; with a servo the car turns about its rear wheel
    rx, rz = px - wheelbase * math.sin(psi), pz - wheelbase * math.cos(psi)
    dt, t, next_frame = 0.02, 0.0, 0.0
    pending, res, fid = [], None, 0
    errs, states, speeds, ends = [], [], [], None
    while t < seconds:
        if t >= next_frame:
            frame = render(path, (px, pz, psi), glare, rng)
            pending.append((t + latency, perception.process(frame, t, fid)))
            fid += 1
            next_frame += frame_dt
        while pending and pending[0][0] <= t:
            res = pending.pop(0)[1]
        out = pilot.update(res, cfg, t, dt, nitro)
        if out.stop:
            states.append(out.state)
            ends = t
            break
        if servo:
            left = right = lift_stall(out.speed, float(cfg["min_drive"]))
            v = left / 100.0 * vmax
            delta = out.steer * math.radians(float(cfg["steer_max_deg"]))
            omega = v * math.tan(delta) / wheelbase
            mid = psi + omega * dt / 2
            rx += v * math.sin(mid) * dt
            rz += v * math.cos(mid) * dt
            psi += omega * dt
            px, pz = rx + wheelbase * math.sin(psi), rz + wheelbase * math.cos(psi)
        else:
            left, right = mix_differential(out.speed, out.steer, float(cfg["turn_ratio"]), float(cfg["turn_floor"]))
            left, right = lift_stall(left, float(cfg["min_drive"])), lift_stall(right, float(cfg["min_drive"]))
            v = (left + right) / 200.0 * vmax
            omega = (left - right) / 100.0 * vmax / track
            mid = psi + omega * dt / 2
            px += v * math.sin(mid) * dt
            pz += v * math.cos(mid) * dt
            psi += omega * dt
        pilot.observe(t, dt, cfg, left, right, out.steer)
        errs.append(cross_track(path, (px, pz, psi)))
        states.append(out.state)
        speeds.append(v)
        t += dt
    return dict(err=np.array(errs), states=states, speed=np.array(speeds), end_time=ends,
                pose=(px, pz, psi))


BEIGE = (170, 190, 205)          # our tape on the real track is grey-beige, not white (BGR)


def distractor_scene(i, rng):
    """A random frame for the tape classifier: our beige tape, another thinner whiter line beside it, sometimes a
    shoe sole and soft reflections; one frame in four looks away from our tape (only the other line in view).
    Returns (image, mask of our tape)."""
    x, psi = rng.uniform(-0.08, 0.08), rng.uniform(-0.25, 0.25)
    away = i % 4 == 3
    if away:
        x = 0.9
    pose = (x, rng.uniform(0, 1.0), psi)
    tape = s_curve(amplitude=0.10, wavelength=2.0)
    other_x = rng.choice([-1, 1]) * rng.uniform(0.12, 0.25) + (x if away else 0.0)
    zz = np.linspace(-0.5, 3, 300)
    other = np.stack([other_x + 0.05 * np.sin(zz), zz], 1)
    img = render(tape, pose, glare=bool(i % 3 == 0), rng=rng, colour=BEIGE)
    draw_other_line(img, other, pose, colour=(235, 228, 215))
    if i % 2 == 0:
        draw_sole(img, (pose[0] + rng.uniform(-0.2, 0.2), pose[1] + rng.uniform(0.3, 0.6)), rng.uniform(-40, 40),
                  pose, rng)
    return img, tape_mask(tape, pose)


def draw_box(img, x, z, w=0.20, d=0.15, h=0.15, colour=(70, 120, 175)):
    """A cardboard box standing on the floor in front of the camera (camera frame: x right, z ahead, metres).
    Faces are shaded a little differently, as under a ceiling light."""
    xs, zs = (x - w / 2, x + w / 2), (z, z + d)
    corners = {(i, j, k): (xs[i], h if k else 0.0, zs[j]) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    faces = [((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), 1.0),     # front
             ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), 1.15),    # top
             ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), 0.85),    # left side
             ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1), 0.85)]    # right side
    for *ids, shade in faces:
        P = np.array([corners[i] for i in ids])
        P = np.stack([P[:, 0], P[:, 1], P[:, 2]], 1)
        uv, depth = CAMERA.project(P)
        if (depth <= 0.01).any():
            continue
        col = tuple(int(min(255, c * shade)) for c in colour)
        cv2.fillConvexPoly(img, np.clip(uv, -5000, 5000).astype(np.int32), col)
    return img


def draw_floor_stain(img, x, z, w=0.20, d=0.15, colour=(70, 120, 175)):
    """A flat brown patch on the floor: same colour as a box, but no height."""
    q = np.array([(x - w / 2, z), (x + w / 2, z), (x + w / 2, z + d), (x - w / 2, z + d)])
    uv = CAMERA.ground_to_pixel(q[:, 0], q[:, 1])
    cv2.fillConvexPoly(img, np.clip(uv, -5000, 5000).astype(np.int32), colour)
    return img

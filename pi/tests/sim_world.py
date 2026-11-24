"""Closed-loop test bench: simulated floor -> real camera model -> real detector -> real pilot -> car.

The floor is a tape path in world coordinates (X right, Z forward, heading clockwise from +Z). The camera image
is rendered with the same pinhole model the detector inverts, so the whole chain (bird's-eye warp, top-hat,
curve fit, latency compensation, pure pursuit, wheel mix) is exercised exactly as on the car. What it cannot
tell: real motor dynamics, lens distortion, lighting. Real tuning is still needed.
"""
import math
from contextlib import contextmanager

import cv2
import numpy as np

from car.config import Config
from car.controller import PathFollower
from car.drive import lift_stall, mix_differential
from car.geometry import CameraModel
from car.perception import Perception

TAPE_M = 0.05
CAMERA = CameraModel(width=640, height=480, hfov_deg=66.0, height_m=0.12, pitch_deg=20.0)


@contextmanager
def using_camera(cam):
    """Render with another camera (e.g. the head panned or tilted): `with using_camera(replace(CAMERA, yaw_deg=20)):`"""
    global CAMERA
    old, CAMERA = CAMERA, cam
    try:
        yield cam
    finally:
        CAMERA = old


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
        latency=0.12, frame_dt=0.05, compensate=True, seed=1, pilot=None, hook=None, render_fn=None):
    """pilot: any object with the pilot interface (default: a new PathFollower), e.g. a car.pilots model or ModelBank.
    hook(info): called every tick after the pilot, info = dict(t, cfg, pilot, out, res, pose, frame) (frame = the
    last rendered camera image); it may change info["cfg"] (e.g. switch auto_model). render_fn(path, pose, glare,
    rng) -> image replaces render() (e.g. distractor lines, see the helpers at the end)."""
    cfg = Config(str(tmp_path / "sim.json"))
    cfg.set("vision_mode", "birdseye")      # the detector under test is chosen by the test
    for k, v in (overrides or {}).items():
        cfg.set(k, v)
    perception, pilot = Perception(cfg), (PathFollower() if pilot is None else pilot)
    draw = render if render_fn is None else render_fn
    if not compensate:
        pilot._motion_since = lambda t0: (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    vmax, track = float(cfg["car_speed_mps"]), float(cfg["track_width_cm"]) / 100.0
    wheelbase = float(cfg["wheelbase_cm"]) / 100.0
    servo = cfg["steer_mode"] == "servo"
    px, pz, psi = start                      # camera pose; with a servo the car turns about its rear wheel
    rx, rz = px - wheelbase * math.sin(psi), pz - wheelbase * math.cos(psi)
    dt, t, next_frame = 0.02, 0.0, 0.0
    pending, res, fid, frame = [], None, 0, None
    errs, states, speeds, ends = [], [], [], None
    while t < seconds:
        if t >= next_frame:
            frame = draw(path, (px, pz, psi), glare, rng)
            pending.append((t + latency, perception.process(frame, t, fid)))
            fid += 1
            next_frame += frame_dt
        while pending and pending[0][0] <= t:
            res = pending.pop(0)[1]
        out = pilot.update(res, cfg, t, dt, nitro)
        if hook is not None:
            hook(dict(t=t, cfg=cfg, pilot=pilot, out=out, res=res, pose=(px, pz, psi), frame=frame))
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


# ---- helpers for the following-model bench (tools/bench_models.py, tests/test_models.py) [C1] ------------------
def progress(path, pose):
    """(distance driven along the path to the point nearest the car, total length of the path)."""
    pts = path[0] if isinstance(path, tuple) else path
    s = arc_length(pts)
    return float(s[int(np.argmin(np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])))]), float(s[-1])


def with_distractor(offset=0.15, width=0.02, colour=(235, 228, 215), tape_colour=BEIGE):
    """render_fn: our beige tape plus another, thinner, whiter line running beside it, `offset` m to the side (a
    painted line, another team's tape)."""
    def draw(path, pose, glare, rng):
        pts = path[0] if isinstance(path, tuple) else path
        t = np.gradient(pts, axis=0)
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
        other = pts + offset * np.stack([t[:, 1], -t[:, 0]], 1)      # to the right of the tape
        img = render(path, pose, glare, rng, colour=tape_colour)
        return draw_other_line(img, other, pose, width, colour)
    return draw


def aligned_start(path):
    """Start pose on the first point of the path with z >= 0, pointing along it."""
    pts = path[0] if isinstance(path, tuple) else path
    i = int(np.argmax(pts[:, 1] >= 0.0))
    j = min(i + 3, len(pts) - 1)
    return (float(pts[i, 0]), float(pts[i, 1]), float(math.atan2(pts[j, 0] - pts[i, 0], pts[j, 1] - pts[i, 1])))

# ---- a floor with a texture fixed in the world (visual odometry tests, engineer [A]) ---------------------------
class TexturedFloor:
    """Floor whose grain stays put in the world while the car moves, so the visual odometry has something to track
    (render() above adds per-frame noise, which is the opposite: it never moves with the floor).

    The floor and the tape are painted once into a big top-view texture (px_per_m), then each frame is that texture
    seen through the current CAMERA with a homography (the floor is a plane). grain = contrast of the floor speckle
    (0 = perfectly plain), tape_grain = roughness of the tape surface."""

    def __init__(self, path=None, seed=0, grain=10.0, tape_grain=25.0, colour=BEIGE, tape=TAPE_M, px_per_m=500,
                 x_range=(-0.8, 0.8), z_range=(-0.6, 3.5), base=(60, 64, 68), speckle_px=1.2):
        rng = np.random.default_rng(seed)
        self.ppm, self.x0, self.z1 = px_per_m, x_range[0], z_range[1]
        self.base = base
        w = int((x_range[1] - x_range[0]) * px_per_m)
        h = int((z_range[1] - z_range[0]) * px_per_m)
        tex = np.empty((h, w, 3), np.float32)
        tex[:] = base
        if grain > 0:
            n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), speckle_px)
            tex += (grain / max(float(n.std()), 1e-6)) * n[..., None]
        if path is not None and len(path) >= 2:
            mask = np.zeros((h, w), np.uint8)
            pts = np.stack([(path[:, 0] - self.x0) * px_per_m, (self.z1 - path[:, 1]) * px_per_m], 1)
            cv2.polylines(mask, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, 255,
                          max(1, int(round(tape * px_per_m))))
            t = np.empty_like(tex)
            t[:] = colour
            if tape_grain > 0:
                n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), speckle_px)
                t += (tape_grain / max(float(n.std()), 1e-6)) * n[..., None]
            tex[mask > 0] = t[mask > 0]
        self.texture = np.clip(tex, 0, 255).astype(np.uint8)

    def render(self, pose):
        """Camera image for the car at pose (x, z, heading), like render()."""
        px, pz, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        X = np.array([-0.3, 0.3, 0.3, -0.3])          # four floor points in front of the camera (car frame)
        Z = np.array([1.0, 1.0, 0.3, 0.3])
        wx, wz = px + X * c + Z * s, pz - X * s + Z * c
        tex_pts = np.stack([(wx - self.x0) * self.ppm, (self.z1 - wz) * self.ppm], 1).astype(np.float32)
        img_pts = CAMERA.ground_to_pixel(X, Z).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(tex_pts, img_pts)
        img = cv2.warpPerspective(self.texture, Hm, (CAMERA.width, CAMERA.height), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=self.base)
        sky = int(max(0, min(CAMERA.height, math.ceil(CAMERA.horizon_v() + 3))))
        img[:sky] = self.base                          # above the horizon the plane mapping is meaningless
        return img


def drive_frames(floor, speed_mps, fps=20.0, n=12, start=(0.0, 0.0, 0.0), yaw_rate=0.0):
    """Frames of a car driving at a known speed (and yaw rate, rad/s) over a TexturedFloor: [(image, ts)]."""
    x, z, psi = start
    out, dt = [], 1.0 / fps
    for i in range(n):
        out.append((floor.render((x, z, psi)), i * dt))
        mid = psi + yaw_rate * dt / 2
        x += speed_mps * dt * math.sin(mid)
        z += speed_mps * dt * math.cos(mid)
        psi += yaw_rate * dt
    return out


# ==== [C2] scattered reflections + closed loop with a moving camera head (gaze) ========================

def scattered_reflections(img, rng, n=30, burnt=2, streaks=0.5):
    """What the glossy floor looks like under ceiling lights and windows: many SMALL bright blobs and short streaks
    in all directions (some crisp, some blurred), plus `burnt` big burnt-out patches (window reflections, 255).
    Drawn on the floor part of the image (below the horizon of the current CAMERA). Returns the new image."""
    h, w = img.shape[:2]
    top = int(np.clip(CAMERA.horizon_v() + 8, 0, h - 40))
    soft, crisp = np.zeros_like(img), img.copy()
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(top, h))
        level = int(rng.integers(195, 256))
        layer = soft if rng.random() < 0.5 else crisp
        if rng.random() < streaks:
            ang, length = rng.uniform(0, math.pi), rng.uniform(15, 70)
            dx, dy = int(length / 2 * math.cos(ang)), int(length / 2 * math.sin(ang))
            cv2.line(layer, (x - dx, y - dy), (x + dx, y + dy), (level,) * 3, int(rng.integers(2, 6)), cv2.LINE_AA)
        else:
            axes = (int(rng.integers(3, 16)), int(rng.integers(2, 10)))
            cv2.ellipse(layer, (x, y), axes, float(rng.uniform(0, 180)), 0, 360, (level,) * 3, -1)
    for _ in range(burnt):
        x, y = int(rng.integers(0, w)), int(rng.integers(top, max(top + 1, (top + h) // 2)))
        cv2.ellipse(soft, (x, y), (int(rng.integers(30, 70)), int(rng.integers(12, 30))), float(rng.uniform(-20, 20)),
                    0, 360, (255, 255, 255), -1)
    soft = cv2.GaussianBlur(soft, (0, 0), 2.5)
    return np.maximum(crisp, soft)


def run_with_head(path, tmp_path, start=(0.0, 0.0, 0.0), seconds=8.0, overrides=None, gaze=True, reflections=None,
                  latency=0.12, frame_dt=0.05, seed=1):
    """Closed loop like core._tick, with the camera head moved by the gaze controller (car/gaze.py).

    Each frame is rendered with the camera turned the way the (simulated, slew-limited) servos pointed it when the
    frame was taken, and perception gets `pose_at` from the servo history, as on the car. `reflections(img, rng)`
    may add reflections to each frame (e.g. scattered_reflections). Returns run()'s dict plus the head trace."""
    from dataclasses import replace

    from car.camera_pose import ServoHistory, servo_to_pose
    from car.gaze import GazeController

    cfg = Config(str(tmp_path / "sim_head.json"))
    cfg.set("vision_mode", "tape")
    cfg.set("steer_mode", "servo")
    cfg.set("cam_calib_tilt", cfg["line_tilt"])     # the sim camera (20 deg down) IS the line view
    cfg.set("cam_calib_pan", cfg["line_pan"])
    cfg.set("auto_gaze", bool(gaze))
    for k, v in (overrides or {}).items():
        cfg.set(k, v)
    perception, pilot, head = Perception(cfg), PathFollower(), GazeController()
    hist = ServoHistory()
    lag = float(cfg["cam_servo_lag_s"])

    def pose_at(ts):
        a = hist.at(ts, lag)
        return None if a is None else servo_to_pose(cfg, *a)

    perception.pose_at = pose_at
    rng = np.random.default_rng(seed)
    vmax, wheelbase = float(cfg["car_speed_mps"]), float(cfg["wheelbase_cm"]) / 100.0
    pan, tilt = float(cfg["line_pan"]), float(cfg["line_tilt"])
    pan_t, tilt_t = pan, tilt
    px, pz, psi = start
    rx, rz = px - wheelbase * math.sin(psi), pz - wheelbase * math.cos(psi)
    dt, t, next_frame = 0.02, 0.0, 0.0
    pending, res, fid = [], None, 0
    errs, states, speeds, ends, pans, tilts, gstates, clutter = [], [], [], None, [], [], [], []
    hist.record(-1.0, pan, tilt)
    while t < seconds:
        if t >= next_frame:
            pose = pose_at(t)
            with using_camera(replace(CAMERA, yaw_deg=pose.yaw_deg, pitch_deg=pose.pitch_deg)):
                frame = render(path, (px, pz, psi), False, rng)
                if reflections is not None:
                    frame = reflections(frame, rng)
            pending.append((t + latency, perception.process(frame, t, fid)))
            fid += 1
            next_frame += frame_dt
        while pending and pending[0][0] <= t:
            res = pending.pop(0)[1]
            clutter.append(res.clutter)
        pilot.v_limit, pilot.limit_reason = None, ""          # (core: _watch_obstacles; no obstacle here)
        head.limit_speed(pilot, cfg)
        out = pilot.update(res, cfg, t, dt, False)
        if out.stop:
            states.append(out.state)
            ends = t
            break
        aim = head.update(t, dt, cfg, auto=True, pilot=pilot, res=res, state=out.state, looking=False)
        if aim is not None:
            pan_t = float(np.clip(aim[0], cfg["cam_pan_min"], cfg["cam_pan_max"]))
            tilt_t = float(np.clip(aim[1], cfg["cam_tilt_min"], cfg["cam_tilt_max"]))
        step = 240.0 * dt                                      # core.CAM_SLEW_DEG_S
        pan += float(np.clip(pan_t - pan, -step, step))
        tilt += float(np.clip(tilt_t - tilt, -step, step))
        hist.record(t, pan, tilt)
        left = right = lift_stall(out.speed, float(cfg["min_drive"]))
        v = left / 100.0 * vmax
        delta = out.steer * math.radians(float(cfg["steer_max_deg"]))
        omega = v * math.tan(delta) / wheelbase
        mid = psi + omega * dt / 2
        rx += v * math.sin(mid) * dt
        rz += v * math.cos(mid) * dt
        psi += omega * dt
        px, pz = rx + wheelbase * math.sin(psi), rz + wheelbase * math.cos(psi)
        pilot.observe(t, dt, cfg, left, right, out.steer)
        errs.append(cross_track(path, (px, pz, psi)))
        states.append(out.state)
        speeds.append(v)
        pans.append(pan)
        tilts.append(tilt)
        gstates.append(head.state)
        t += dt
    return dict(err=np.array(errs), states=states, speed=np.array(speeds), end_time=ends, pose=(px, pz, psi),
                pan=np.array(pans), tilt=np.array(tilts), gaze=gstates, clutter=np.array(clutter))

# ---- [B] the camera on its pan-tilt head (pose-aware geometry, calibration) ---------------------------------------
# A "true head" is a dict of the real camera parameters (the ones the calibration must find):
#   cam_pitch_deg (pitch at cam_calib_tilt), cam_calib_tilt, cam_tilt_gain, cam_calib_pan (straight ahead),
#   cam_pan_gain, cam_hfov_deg, cam_height_cm (lens height at the reference pose), cam_lens_arm_cm, cam_pan_arm_cm.
TRUE_HEAD = dict(cam_pitch_deg=30.0, cam_calib_tilt=120.0, cam_tilt_gain=1.1, cam_calib_pan=93.0, cam_pan_gain=-0.9,
                 cam_hfov_deg=62.0, cam_height_cm=12.0, cam_lens_arm_cm=2.0, cam_pan_arm_cm=0.5)


def head_camera(head, pan, tilt, width=640, height=480):
    """Camera model of the true head with its servos at (pan, tilt) (car frame, lever arm included)."""
    from car.camera_pose import camera_for_pose, servo_to_pose
    return camera_for_pose(head, servo_to_pose(head, pan, tilt), width, height)


def render_with(cam, path=None, strips=(), rng=None, colour=BEIGE, strip_len=0.9):
    """Render the floor seen by `cam`: an optional tape path (N, 2) and tape strips lying ACROSS the floor at the
    given distances (car frame, metres)."""
    with using_camera(cam):
        img = render(path if path is not None else straight()[:0], (0.0, 0.0, 0.0), False, rng, colour=colour)
        for d in strips:
            xs = np.arange(-strip_len / 2, strip_len / 2 + 1e-9, 0.01)
            _draw_tape(img, np.stack([xs, np.full_like(xs, d)], 1), (0.0, 0.0, 0.0), TAPE_M, colour)
    return img


class HeadSim:
    """Runs a CarCore without its threads: the control loop ticks every 20 ms (simulated time) and a frame is
    rendered every `frame_dt` with the TRUE head pose the servos had `lag_s` before (the servo history core
    records), processed by core's own Perception (so calibration probes run as in the vision thread)."""

    def __init__(self, core, head, scene, frame_dt=0.1, lag_s=0.08, seed=0, t0=1000.0):
        self.core, self.head, self.scene = core, head, scene
        self.frame_dt, self.lag_s = frame_dt, lag_s
        self.rng = np.random.default_rng(seed)
        self.t, self.next_frame, self.fid = t0, t0, 0
        core.link_ok = True

    def true_camera(self, ts):
        a = self.core.servo_hist.at(ts, self.lag_s)
        pan, tilt = a if a is not None else (self.core.pan, self.core.tilt)
        return head_camera(self.head, pan, tilt)

    def step(self):
        core = self.core
        core.last_client = self.t
        core._tick(self.t, 0.02)
        if self.t >= self.next_frame:
            frame = self.scene(self.true_camera(self.t), self.rng)
            self.fid += 1
            core.vision.result = core.vision.perception.process(frame, self.t, self.fid)
            core.vision.frame = frame
            self.next_frame += self.frame_dt
        self.t += 0.02

    def run(self, seconds=None, until=None, limit=60.0):
        end = self.t + (seconds if seconds is not None else limit)
        while self.t < end:
            self.step()
            if until is not None and until():
                break
        return self


# ---- [G] smart camera (round 4): sub-pixel renders for the calibration solver, the printed board, a wall ----------
def render_precise(cam, tape_x=0.0, tape_psi_deg=0.0, tape=TAPE_M, rng=None, colour=BEIGE, z_from=None, z_to=3.0,
                   board=None, wall_m=None, noise=5):
    """The floor seen by `cam` with ONE straight tape, drawn with anti-aliased sub-pixel edges (render() rounds
    its polygons to whole pixels and makes the band ~1 px too wide: fine for driving tests, not for testing a
    calibration that reads the tape's width).

    tape_x: X of the tape's centre line at Z = 0 (m, car frame); tape_psi_deg: its heading (+ = to the right);
    z_from: where the tape starts (default: just in front of the lens); board: (x, z, psi_deg) of the printed
    chessboard's centre on the floor (see car/tapecal.py BOARD_INNER), or None; wall_m: a bright wall with a
    window standing across the floor at that distance (everything above its foot is not floor)."""
    from car.tapecal import BOARD_INNER, BOARD_SQUARE_MM
    h, w = cam.height, cam.width
    img = np.full((h, w, 3), (60, 64, 68), np.uint8)
    t = math.tan(math.radians(tape_psi_deg))
    half = 0.5 * tape / math.cos(math.radians(tape_psi_deg))
    zs = np.linspace(0.0, z_to, 400)
    front = cam.ground_depth(tape_x + t * zs, zs) > 0.03
    if z_from is not None:
        front &= zs >= z_from
    if front.sum() >= 2:
        z0, z1 = float(zs[front][0]), float(zs[front][-1])
        X = np.array([tape_x + t * z0 - half, tape_x + t * z1 - half, tape_x + t * z1 + half, tape_x + t * z0 + half])
        Z = np.array([z0, z1, z1, z0])
        # drawn 4x larger then averaged down: true sub-pixel edges (OpenCV's anti-aliased fill widens a polygon by
        # about half a pixel on each side)
        k = 4
        uv = np.clip((cam.ground_to_pixel(X, Z) + 0.5) * k - 0.5, -60000, 60000)
        big = np.zeros((h * k, w * k), np.uint8)
        cv2.fillPoly(big, [np.round(uv * 16).astype(np.int32)], 255, shift=4)
        a = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
        img = (img * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)
    if board is not None:
        nx, ny = BOARD_INNER[0] + 1, BOARD_INNER[1] + 1         # squares
        sq, ppm = BOARD_SQUARE_MM / 1000.0, 2000.0
        m = int(0.5 * sq * ppm)                                 # white margin of half a square
        tw, th = int(nx * sq * ppm) + 2 * m, int(ny * sq * ppm) + 2 * m
        tex = np.full((th, tw), 245, np.uint8)
        for i in range(nx):
            for j in range(ny):
                if (i + j) % 2 == 0:
                    tex[m + int(j * sq * ppm):m + int((j + 1) * sq * ppm), m + int(i * sq * ppm):m + int((i + 1) * sq * ppm)] = 25
        bx, bz, bpsi = board
        c, s = math.cos(math.radians(bpsi)), math.sin(math.radians(bpsi))
        # texture pixel -> board metres (centred) -> floor (X, Z) -> image
        A = np.array([[1 / ppm, 0, -tw / (2 * ppm)], [0, 1 / ppm, -th / (2 * ppm)], [0, 0, 1]])
        B = np.array([[c, s, bx], [-s, c, bz], [0, 0, 1]])
        Hm = cam.ground_homography() @ B @ A
        warped = cv2.warpPerspective(tex, Hm, (w, h), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(tex, 255), Hm, (w, h), flags=cv2.INTER_NEAREST) > 0
        img[mask] = warped[mask][:, None]
    if wall_m is not None:
        xs = np.linspace(-3.0, 3.0, 61)
        uv = cam.ground_to_pixel(xs, np.full_like(xs, wall_m))
        ok = cam.ground_depth(xs, np.full_like(xs, wall_m)) > 0.05
        if ok.sum() >= 2:
            foot = np.clip(uv[ok], -20000, 20000)
            poly = np.vstack([foot, [[foot[-1, 0], -20000], [foot[0, 0], -20000]]])
            cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (150, 150, 145))
            # a window: brighter than the tape, above the wall's foot
            top = np.array([np.interp(0.2, xs[ok], foot[:, 0]), np.interp(0.9, xs[ok], foot[:, 0])])
            v_foot = float(np.interp(0.5, xs[ok], foot[:, 1]))
            if v_foot > 8:
                cv2.rectangle(img, (int(top[0]), 0), (int(top[1]), int(0.6 * v_foot)), (250, 250, 250), -1)
    if rng is not None and noise:
        n = rng.integers(-noise, noise + 1, (h, w, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
    return img


def precise_scene(tape_x=0.012, tape_psi_deg=0.0, **kw):
    """Scene function for HeadSim: a straight tape under the car, rendered with sub-pixel edges."""
    return lambda cam, rng: render_precise(cam, tape_x, tape_psi_deg, rng=rng, **kw)


# ==== [T] smart tracking bench (round 4): head requests, reversing, torque vectoring, laps, a fast detector ========

def hairpin(radius=0.3, lead=1.0, tail=0.8):
    """Straight, a 180 degree U-turn to the right, straight back."""
    return corner(radius=radius, angle_deg=180.0, lead=lead, tail=tail)


def stadium(straight_m=1.4, radius=0.5):
    """A closed track (for lap times): two straights joined by two half circles, driven clockwise. The path starts
    in the middle of the left straight, heading +Z, and closes on itself."""
    pts = [(0.0, z) for z in np.arange(0.0, straight_m / 2, 0.01)]
    for a in np.arange(0.0, math.pi, 0.01 / radius):
        pts.append((radius * (1 - math.cos(a)), straight_m / 2 + radius * math.sin(a)))
    pts += [(2 * radius, z) for z in np.arange(straight_m / 2, -straight_m / 2, -0.01)]
    for a in np.arange(0.0, math.pi, 0.01 / radius):
        pts.append((radius * (1 + math.cos(a)), -straight_m / 2 - radius * math.sin(a)))
    pts += [(0.0, z) for z in np.arange(-straight_m / 2, 0.0, 0.01)]
    return np.array(pts)


def circuit(straight_m=1.2, radius=0.45, chicane=0.12):
    """A closed track with more to it than the stadium: the back straight has an S-bend (chicane)."""
    pts = stadium(straight_m, radius)
    back = np.isclose(pts[:, 0], 2 * radius, atol=1e-6)
    z = pts[back, 1]
    pts[back, 0] += chicane * np.sin(2 * math.pi * (z - z.min()) / max(z.max() - z.min(), 1e-6))
    return pts


def ideal_detect(path, pose, cam, cfg, ts, fid, step=0.03):
    """A perfect detector, from the geometry alone (no picture): the part of the tape inside the camera's view, as
    a TrackResult in the car frame. ~100x faster than render + the real detector: for tests of the driving logic
    (hypotheses, recovery, corners, speed modes). The real detector is still exercised by the other tests."""
    from car.tracker import TrackResult
    pts, keep_all = path if isinstance(path, tuple) else (path, np.ones(len(path), bool))
    px, pz, psi = pose
    dx, dz = pts[:, 0] - px, pts[:, 1] - pz
    c, s = math.cos(psi), math.sin(psi)
    X, Z = dx * c - dz * s, dx * s + dz * c
    uv, depth = cam.project(np.stack([X, np.zeros_like(X), Z], 1))
    far = float(cfg["view_far_cm"]) / 100.0
    with np.errstate(invalid="ignore"):
        vis = (keep_all & (depth > 0.05) & (uv[:, 0] > 6) & (uv[:, 0] < cam.width - 6) & (uv[:, 1] > 0)
               & (uv[:, 1] < cam.height - 4) & (np.hypot(X, Z) < far))
    res = TrackResult(ts=ts, frame_id=fid, reason="no line", metric=True, cam_yaw_deg=cam.yaw_deg,
                      cam_pitch_deg=cam.pitch_deg)
    if vis.sum() < 4:
        return res
    idx = np.nonzero(vis)[0]
    runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    runs = [r for r in runs if len(r) >= 6]
    if not runs:
        return res
    run_ = min(runs, key=lambda r: float(np.hypot(X[r], Z[r]).min()))
    forward = np.hypot(X[run_[0]], Z[run_[0]]) <= np.hypot(X[run_[-1]], Z[run_[-1]])
    if not forward:
        run_ = run_[::-1]                               # ordered from the car outwards
    P = np.stack([X[run_], Z[run_]], 1)
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.r_[np.arange(0.0, d[-1], step), d[-1]]
    P = np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)
    last = int(run_[-1])
    nxt = last + (1 if forward else -1)
    tape_stops = nxt < 0 or nxt >= len(pts) or not keep_all[nxt]
    if math.hypot(*(pts[0] - pts[-1])) < 0.03 and (nxt < 0 or nxt >= len(pts)):
        tape_stops = False                              # a closed track: the array ends, the tape does not
    n = min(len(P), 6)
    coef = tuple(np.polyfit(P[:n, 1], P[:n, 0], 1)) if np.ptp(P[:n, 1]) > 0.02 else (0.0, float(P[0, 0]))
    res.found, res.reason, res.conf = True, "ok", 0.9
    res.path_m = [(float(x), float(z)) for x, z in P]
    res.points_m = res.path_m
    res.coef, res.z_span = coef, (float(P[0, 1]), float(P[:, 1].max()))
    res.end_in_view = bool(tape_stops)
    res.offset_m = float(np.polyval(coef, 0.25))
    res.heading_deg = float(math.degrees(math.atan(coef[0])))
    res.visible_m = float(P[:, 1].max())
    return res


def run_tracked(path, tmp_path, start=(0.0, 0.0, 0.0), seconds=8.0, overrides=None, pilot=None, fast=False, head=True,
                glare=False, render_fn=None, latency=0.12, frame_dt=0.05, seed=1, hook=None, until=None, mutate=None,
                lap=False, true_share=None):
    """Closed loop like core._tick with everything the tracking layer drives: the head follows `head_request`
    (slew-limited servos, pose-aware perception, as on the car), the car may reverse, the rear wheels are mixed by
    drive.vector_torque and an over-vectored axle turns the car tighter (`true_share`: the real share of the excess
    wheel difference that turns the car, default = the Param the car believes, `axle_yaw_share`).

    pilot: default a car.pilots.ModelBank (Param auto_model chooses). fast=True: `ideal_detect` instead of rendering
    and the real detector. mutate(res, info) -> res: tamper with each detection before the pilot sees it (inject
    alternatives / evidence, blank the line ...). until(info) -> True stops the run. lap=True: the path is closed;
    the result has `lap_time` (first full lap). Returns run()'s dict plus pan / yaw traces, events and a per-tick
    trace (t, state, phase, v, steer, err, yaw)."""
    from car.camera_pose import ServoHistory, camera_for_pose, servo_to_pose
    from car.drive import vector_torque, vectored_yaw_gain
    from car.pilots import ModelBank
    from car.tracking import head_target

    cfg = Config(str(tmp_path / "sim_tracked.json"))
    cfg.set("vision_mode", "tape")
    cfg.set("steer_mode", "servo")
    cfg.set("cam_calib_tilt", cfg["line_tilt"])     # the sim camera (20 deg down) IS the line view
    cfg.set("cam_calib_pan", cfg["line_pan"])
    # [T3] the simulated camera IS the car's camera model: a measured geometry (the tracking turns the head only
    # with a calibrated camera)
    cfg.set("cam_calibrated", True)
    cfg.set("cam_calib_quality", 90)
    for k, v in (overrides or {}).items():
        cfg.set(k, v)
    perception = None if fast else Perception(cfg)
    pilot = ModelBank() if pilot is None else pilot
    draw = render if render_fn is None else render_fn
    hist = ServoHistory()
    lag = float(cfg["cam_servo_lag_s"])

    def pose_at(ts):
        a = hist.at(ts, lag)
        return None if a is None else servo_to_pose(cfg, *a)

    if perception is not None:
        perception.pose_at = pose_at
    rng = np.random.default_rng(seed)
    vmax, wheelbase = float(cfg["car_speed_mps"]), float(cfg["wheelbase_cm"]) / 100.0
    min_drive = float(cfg["min_drive"])
    share_cfg = {k: cfg[k] for k in ("steer_max_deg", "wheelbase_cm", "track_width_cm")}
    share_cfg["axle_yaw_share"] = float(cfg["axle_yaw_share"]) if true_share is None else float(true_share)
    line_view = (float(cfg["line_pan"]), float(cfg["line_tilt"]))
    pan, tilt = line_view
    px, pz, psi = start
    rx, rz = px - wheelbase * math.sin(psi), pz - wheelbase * math.cos(psi)
    dt, t, next_frame = 0.02, 0.0, 0.0
    pending, res, fid, frame = [], None, 0, None
    errs, states, speeds, ends, pans, yaws, events, trace = [], [], [], None, [], [], [], []
    pts_all = path[0] if isinstance(path, tuple) else path
    s_all = arc_length(pts_all)
    i_prog, travelled, lap_time, reversed_m = None, 0.0, None, 0.0
    hist.record(-1.0, pan, tilt)
    while t < seconds:
        if t >= next_frame:
            pose = pose_at(t)
            cam = camera_for_pose(cfg, pose) if head else CAMERA
            if fast:
                r = ideal_detect(path, (px, pz, psi), cam, cfg, t, fid)
            else:
                with using_camera(cam):
                    frame = draw(path, (px, pz, psi), glare, rng)
                r = perception.process(frame, t, fid)
            pending.append((t + latency, r, (px, pz, psi)))
            fid += 1
            next_frame += frame_dt
        while pending and pending[0][0] <= t:
            _, res, seen_pose = pending.pop(0)
            if mutate is not None:
                res = mutate(res, dict(t=t, cfg=cfg, pilot=pilot, pose=seen_pose, path=path))
        out = pilot.update(res, cfg, t, dt, False)
        trk = getattr(pilot, "tracking", None)
        if trk is not None:
            events.extend((round(t, 2),) + tuple(e) for e in trk.pop_events())
        info = dict(t=t, cfg=cfg, pilot=pilot, out=out, res=res, pose=(px, pz, psi), frame=frame)
        if hook is not None:
            hook(info)
        if out.stop:
            states.append(out.state)
            ends = t
            break
        # the head: the tracking layer's request, else the line view
        aim = head_target(cfg, trk.head_request, t) if (head and trk is not None) else None
        pan_t, tilt_t = aim if aim is not None else line_view
        step = 240.0 * dt                                      # core.CAM_SLEW_DEG_S
        pan += float(np.clip(pan_t - pan, -step, step))
        tilt += float(np.clip(tilt_t - tilt, -step, step))
        hist.record(t, pan, tilt)
        # the wheels (core._apply_motion, servo mode) and the car
        vp = out.speed
        if vp:
            vp = math.copysign(max(abs(vp), min_drive), vp)
        left, right = vector_torque(vp, out.steer, cfg, out.vector)
        if out.vector > 0:
            left, right = lift_stall(left, min_drive), lift_stall(right, min_drive)
        elif vp:
            left, right = (math.copysign(max(abs(w), min_drive), vp) for w in (left, right))
        v = (left + right) / 200.0 * vmax
        delta = out.steer * math.radians(float(cfg["steer_max_deg"]))
        omega = v * math.tan(delta) / wheelbase * vectored_yaw_gain(left, right, out.steer, share_cfg)
        mid = psi + omega * dt / 2
        rx += v * math.sin(mid) * dt
        rz += v * math.cos(mid) * dt
        psi += omega * dt
        px, pz = rx + wheelbase * math.sin(psi), rz + wheelbase * math.cos(psi)
        if v < 0:
            reversed_m += -v * dt
        pilot.observe(t, dt, cfg, left, right, out.steer)
        # progress along the path (a window ahead of the last position, so a closed path works)
        if i_prog is None:
            i_prog = int(np.argmin(np.hypot(pts_all[:, 0] - px, pts_all[:, 1] - pz)))
        win = (i_prog + np.arange(-10, 40)) % len(pts_all) if lap else \
            np.arange(max(i_prog - 10, 0), min(i_prog + 40, len(pts_all)))
        j = int(win[np.argmin(np.hypot(pts_all[win, 0] - px, pts_all[win, 1] - pz))])
        ds = s_all[j] - s_all[i_prog]
        if lap and abs(ds) > s_all[-1] / 2:
            ds -= math.copysign(s_all[-1], ds)
        travelled += ds
        i_prog = j
        if lap and lap_time is None and travelled >= s_all[-1]:
            lap_time = t
        err = cross_track(path, (px, pz, psi))
        errs.append(err)
        states.append(out.state)
        speeds.append(v)
        pans.append(pan)
        yaw = servo_to_pose(cfg, pan, tilt).yaw_deg
        yaws.append(yaw)
        tr = (out.plan or {}).get("track") or {}
        rec = tr.get("recovery") or {}
        trace.append({"t": round(t, 2), "state": out.state, "phase": rec.get("phase"), "v": round(v, 3),
                      "steer": round(out.steer, 2), "err": round(err, 3), "yaw": round(yaw, 1),
                      "corner": (tr.get("corner") or {}).get("phase"), "amb": (tr.get("hyp") or {}).get("ambiguity", 0.0)})
        t += dt
        if until is not None and until(info):
            break
        if lap and lap_time is not None:
            break
    return dict(err=np.array(errs), states=states, speed=np.array(speeds), end_time=ends, pose=(px, pz, psi),
                pan=np.array(pans), yaw=np.array(yaws), events=events, trace=trace, lap_time=lap_time,
                travelled=travelled, reversed_m=reversed_m, cfg=cfg, pilot=pilot)


# ==== [C] round 5: the REAL tape for calibration tests (3 cm, wrinkled, glossy floor, short, curved ...) ===========
# What the team's track looks like on the first real videos (tests/data/real/sessions): silver duct tape, 3 cm
# wide, wrinkled (the edges wander by a millimetre or two, crease lines across it are brighter / darker than the
# tape), on a glossy grey-green floor with soft window / ceiling reflections, sometimes right beside the tape.
# The geometry of one tape (its wrinkles, creases, reflections) is drawn ONCE from `seed` and stays the same in every
# frame (it is the same piece of tape); only the sensor noise changes from frame to frame.
REAL_FLOOR = (92, 104, 96)          # BGR grey-green
REAL_TAPE = (205, 212, 208)         # silver


class RealTape:
    """A piece of real tape on the floor. Car frame metres: the centre line starts at (tape_x, z_from) heading
    tape_psi_deg (+ right), runs `length` metres, bends with `curve_radius` (m, + = to the right, None = straight)
    after `straight_m`. wrinkle: edge wander scale (1 = up to about +-0.9 mm, the real tape); creases: crease lines per
    metre; width_scale: the visible width / nominal (a crumpled tape looks narrower); reflections: list of
    (offset_m, width_m, level 0..255) soft bright streaks parallel to the tape (glossy floor beside it); blobs:
    number of scattered soft reflections; light: brightness factor of the whole picture; blur_px: Gaussian blur
    (sigma, pixels: focus / motion)."""

    def __init__(self, tape=0.03, tape_x=0.0, tape_psi_deg=0.0, length=3.0, z_from=0.0, curve_radius=None,
                 straight_m=0.0, wrinkle=1.0, creases=25, width_scale=1.0, reflections=(), blobs=0, light=1.0,
                 blur_px=0.0, seed=7, noise=5):
        self.tape, self.x0, self.psi, self.length, self.z_from = tape, tape_x, tape_psi_deg, length, z_from
        self.radius, self.straight_m, self.light, self.blur_px, self.noise = curve_radius, straight_m, light, blur_px, noise
        self.reflections, rng = list(reflections), np.random.default_rng(seed)
        ds = 0.004
        s = np.arange(0.0, length + ds / 2, ds)
        k = np.where(s > straight_m, 0.0 if not curve_radius else 1.0 / curve_radius, 0.0)
        head = math.radians(tape_psi_deg) + np.concatenate([[0.0], np.cumsum(k[:-1] * ds)])
        x = tape_x + np.concatenate([[0.0], np.cumsum(np.sin(head[:-1]) * ds)])
        z = z_from + np.concatenate([[0.0], np.cumsum(np.cos(head[:-1]) * ds)])
        self.s, self.cx, self.cz, self.head = s, x, z, head

        def wander(amp):
            out = np.zeros_like(s)
            for wl in (0.03, 0.07, 0.19):
                out += amp * rng.uniform(0.3, 1.0) * np.sin(2 * math.pi * s / wl * rng.uniform(0.8, 1.25)
                                                              + rng.uniform(0, 2 * math.pi))
            return out / 2.0
        half = 0.5 * tape * width_scale
        eL, eR = wander(0.0006 * wrinkle), wander(0.0006 * wrinkle)
        nx, nz = np.cos(head), -np.sin(head)                     # unit normal to the right of the direction
        self.left = np.stack([x - nx * (half + eL), z - nz * (half + eL)], 1)
        self.right = np.stack([x + nx * (half + eR), z + nz * (half + eR)], 1)
        # crease lines: short segments across / diagonal to the tape, bright with a dark shadow beside them
        self.creases = []
        for _ in range(int(creases * length)):
            i = int(rng.integers(0, len(s)))
            a = head[i] + math.radians(rng.uniform(50, 130))     # mostly across the tape
            ln = rng.uniform(0.4, 1.0) * tape
            off = rng.uniform(-0.25, 0.25) * tape
            c = np.array([x[i] + nx[i] * off, z[i] + nz[i] * off])
            d = 0.5 * ln * np.array([math.sin(a), math.cos(a)])
            self.creases.append((c - d, c + d, float(rng.uniform(0.0015, 0.003))))
        self.blobs = [(float(rng.uniform(-0.6, 0.6)), float(rng.uniform(0.1, 1.5)), float(rng.uniform(0.02, 0.08)),
                       float(rng.uniform(0.01, 0.03)), float(rng.uniform(0, 180)), int(rng.integers(170, 250)))
                      for _ in range(blobs)]

    @staticmethod
    def _poly(cam, pts, k):
        ok = cam.ground_depth(pts[:, 0], pts[:, 1]) > 0.02
        if ok.sum() < 2:
            return None
        uv = cam.ground_to_pixel(pts[ok, 0], pts[ok, 1])
        return np.round(np.clip((uv + 0.5) * k - 0.5, -60000, 60000) * 16).astype(np.int32)

    @staticmethod
    def _mask(cam, polys, k=4, lines=()):
        h, w = cam.height, cam.width
        big = np.zeros((h * k, w * k), np.uint8)
        for p in polys:
            if p is not None and len(p) >= 3:
                cv2.fillPoly(big, [p], 255, shift=4)
        for p, thick in lines:
            if p is not None and len(p) >= 2:
                cv2.polylines(big, [p], False, 255, max(1, int(thick)), cv2.LINE_8, shift=4)
        return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0

    def render(self, cam, rng=None):
        h, w, k = cam.height, cam.width, 4
        img = np.zeros((h, w, 3), np.float32) + np.array(REAL_FLOOR, np.float32)
        # glossy floor: a soft gradient (light from a window) and soft reflections
        img *= (0.92 + 0.12 * np.linspace(0, 1, w))[None, :, None]
        n = np.stack([np.cos(self.head), -np.sin(self.head)], 1)
        for off, width, level in self.reflections:
            c = np.stack([self.cx, self.cz], 1) + n * off
            poly = np.vstack([c - n * width / 2, (c + n * width / 2)[::-1]])
            a = cv2.GaussianBlur(self._mask(cam, [self._poly(cam, poly, k)], k)[..., 0], (0, 0), 4.0)[..., None]
            img = img * (1 - a) + float(level) * a
        for bx, bz, la, lb, ang, level in self.blobs:
            t = np.linspace(0, 2 * math.pi, 24)
            c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            pts = np.stack([bx + la * np.cos(t) * c - lb * np.sin(t) * s_, bz + la * np.cos(t) * s_ + lb * np.sin(t) * c], 1)
            a = cv2.GaussianBlur(self._mask(cam, [self._poly(cam, pts, k)], k)[..., 0], (0, 0), 2.5)[..., None]
            img = img * (1 - a) + float(level) * a
        tape = self._mask(cam, [self._poly(cam, np.vstack([self.left, self.right[::-1]]), k)], k)
        shade = 1.0 + 0.05 * np.sin(np.arange(h) / 7.0)[:, None, None]
        img = img * (1 - tape) + (np.array(REAL_TAPE, np.float32) * shade) * tape
        bright, dark = [], []
        for p0, p1, thick in self.creases:
            seg = np.stack([p0, p1])
            if not np.all(cam.ground_depth(seg[:, 0], seg[:, 1]) > 0.02):
                continue
            uv = cam.ground_to_pixel(seg[:, 0], seg[:, 1])
            mid = cam.ground_to_pixel(np.array([(p0[0] + p1[0]) / 2]), np.array([(p0[1] + p1[1]) / 2 + thick]))
            px = max(1.0, abs(float(mid[0, 1] - (uv[0, 1] + uv[1, 1]) / 2)) * k)
            pp = np.round(np.clip((uv + 0.5) * k - 0.5, -60000, 60000) * 16).astype(np.int32)
            bright.append((pp, px))
            dark.append((pp + np.array([0, int(px * 16)], np.int32), px))
        if bright:
            a = self._mask(cam, [], k, bright) * tape
            img = img * (1 - a) + 252.0 * a
            a = self._mask(cam, [], k, dark) * tape
            img = img * (1 - 0.45 * a)
        img *= self.light
        if self.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_px)
        if rng is not None and self.noise:
            img += rng.normal(0, self.noise * 0.6, (h, w, 1)).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)


def real_scene(**kw):
    """Scene function for HeadSim: one RealTape (see above), the same piece of tape in every frame."""
    tape = RealTape(**kw)
    return lambda cam, rng: tape.render(cam, rng)


# The team's car in round 5: the camera (CM3, full sensor: 54 deg in 4:3) about 8 cm above the floor.
CAR5 = dict(TRUE_HEAD, cam_pitch_deg=30.0, cam_calib_tilt=75.0, cam_tilt_gain=1.0, cam_calib_pan=88.0,
            cam_pan_gain=-1.0, cam_hfov_deg=54.0, cam_height_cm=8.0, cam_roll_deg=1.5, cam_pan_arm_cm=0.5,
            cam_lens_arm_cm=2.0, cam_lens_up_cm=0.6)

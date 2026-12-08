"""A synthetic REAR camera for developing and testing pi/rear without the car: a walking person behind the car,
the tape on a glossy floor (mirror reflections), other people, falls, drifts. Exact ground truth per frame.

The person is a set of boxes (shoes, legs, torso, arms, head) with joint angles for the gait, a crouch and a fall;
each box is projected with the same pinhole model as the module (geometry.RearCamera) and filled.

    from rear.sim import RearSim, SCENARIOS
    sim = RearSim(cfg, "fall")
    for t, frame, truth in sim.frames(fps=15): ...
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import RearCamera


@dataclass
class Look:
    shirt: tuple = (40, 70, 200)          # BGR: red shirt
    trousers: tuple = (120, 70, 30)       # blue jeans
    shoes: tuple = (30, 30, 30)
    skin: tuple = (120, 150, 200)
    hair: tuple = (25, 30, 40)
    height: float = 1.72


@dataclass
class PersonState:
    x: float                              # feet centre, REAR frame
    z: float
    phase: float = 0.0                    # gait phase (rad)
    walking: bool = True
    crouch: float = 0.0                   # 0 standing .. 1 sitting on the floor
    fall: float = 0.0                     # 0 .. 1 (lying)
    fall_dir: str = "side"                # side (to the person's left) | back
    look: Look = field(default_factory=Look)


def _ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _box(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)


def person_parts(st):
    """[(corners (8, 3) in the REAR frame, BGR)] for one person."""
    L = st.look
    k = L.height / 1.72
    hip, sh = 0.88 * k, 1.42 * k
    amp = math.radians(24.0) if st.walking else 0.0
    sw = amp * math.sin(st.phase)
    parts = []

    def add(box, colour, pivot=None, angle=0.0):
        P = box.copy()
        if pivot is not None and angle:
            P = (P - pivot) @ _rot_x(angle).T + pivot
        parts.append((P, colour))
    # body frame: xb = person's right, yb up, zb forward (towards the camera)
    for side, s in ((-1, 1.0), (1, -1.0)):
        a = s * sw
        xl = side * 0.09 * k
        pv = np.array([xl, hip, 0.0])
        add(_box(xl - 0.065 * k, xl + 0.065 * k, 0.08 * k, hip, -0.065 * k, 0.065 * k), L.trousers, pv, a)
        add(_box(xl - 0.06 * k, xl + 0.06 * k, 0.0, 0.08 * k, -0.06 * k, 0.16 * k), L.shoes, pv, a)
        xa = side * 0.24 * k
        pa = np.array([xa, sh, 0.0])
        add(_box(xa - 0.045 * k, xa + 0.045 * k, sh - 0.62 * k, sh, -0.045 * k, 0.045 * k), L.shirt, pa, -a * 0.8)
        add(_box(xa - 0.04 * k, xa + 0.04 * k, sh - 0.74 * k, sh - 0.62 * k, -0.04 * k, 0.04 * k), L.skin, pa, -a * 0.8)
    add(_box(-0.19 * k, 0.19 * k, hip - 0.05 * k, 1.46 * k, -0.11 * k, 0.11 * k), L.shirt)
    add(_box(-0.05 * k, 0.05 * k, 1.46 * k, 1.52 * k, -0.05 * k, 0.05 * k), L.skin)
    add(_box(-0.095 * k, 0.095 * k, 1.52 * k, 1.68 * k, -0.1 * k, 0.1 * k), L.skin)
    add(_box(-0.1 * k, 0.1 * k, 1.66 * k, 1.72 * k, -0.11 * k, 0.09 * k), L.hair)
    cr = _ease(st.crouch)
    fa = _ease(st.fall) * math.radians(88.0)
    moved = []
    for P, col in parts:
        P = P.copy()
        if cr:
            P[:, 1] *= 1.0 - 0.5 * cr
        if fa:
            if st.fall_dir == "side":          # topples to the person's LEFT (= -xb)
                P = P @ _rot_z(fa).T
            else:                              # backwards (away from the car)
                P = P @ _rot_x(-fa).T
        moved.append((P, col))
    lift = max(0.0, -min(P[:, 1].min() for P, _ in moved))    # nothing goes through the floor
    out = []
    for P, col in moved:
        # body -> REAR frame: the person faces the camera
        Q = np.stack([-P[:, 0] + st.x, P[:, 1] + lift, -P[:, 2] + st.z], 1)
        out.append((Q, col))
    return out


def head_height(st):
    """Ground truth: height of the top of the head."""
    top = max(Q[:, 1].max() for Q, _ in person_parts(st))
    return float(top)


# ------------------------------------------------------------------ scenarios
class Scenario:
    """persons(t) -> [PersonState] (index 0 = the guided person); line_x(z) = the tape behind the car."""
    duration = 12.0
    car_speed = 0.25

    def line_x(self, z):
        return 0.0

    def persons(self, t):
        raise NotImplementedError


def _walk(t, x, z, cadence=1.8):
    return PersonState(x=x, z=z, phase=2 * math.pi * cadence * t)


class Follow(Scenario):
    """On the line, natural sway, distance 0.9-1.3 m."""
    def persons(self, t):
        return [_walk(t, 0.07 * math.sin(0.9 * t), 1.1 + 0.2 * math.sin(0.4 * t))]


class Drift(Scenario):
    """Drifts 33 cm to his LEFT (picture right) from t=3 to 5, stays until 10, comes back by 12: a gentle drift."""
    duration = 14.0
    amp = 0.33

    def persons(self, t):
        d = self.amp * (_ease((t - 3) / 2.0) - _ease((t - 10) / 2.0))
        return [_walk(t, d + 0.03 * math.sin(1.3 * t), 1.15)]


class DriftRight(Drift):
    """Same, to his RIGHT (picture left)."""
    def persons(self, t):
        st = super().persons(t)[0]
        st.x = -st.x
        return [st]


class OffLine(Drift):
    """Leaves the line: 65 cm to his LEFT (picture right), t=3..10, then comes back."""
    amp = 0.65


class OffLineRight(DriftRight):
    amp = 0.65


class Close(Scenario):
    """Comes too close (0.45 m) at t=3..6, then lets the car go."""
    duration = 10.0

    def persons(self, t):
        z = 1.1 - 0.65 * (_ease((t - 2) / 1.5) - _ease((t - 6.5) / 1.5))
        return [_walk(t, 0.02, z)]


class Far(Scenario):
    """Falls behind to 2.5 m (t=2..5), stays, catches up from t=8."""
    duration = 13.0

    def persons(self, t):
        z = 1.1 + 1.4 * (_ease((t - 2) / 3.0) - _ease((t - 8) / 3.0))
        return [_walk(t, 0.0, z)]


class Fall(Scenario):
    """Walks at 1.4 m, falls to the side at t=5 (0.7 s), lies there."""
    duration = 10.0

    def persons(self, t):
        st = _walk(t, 0.03, 1.4)
        if t >= 5.0:
            st.walking = False
            st.fall = (t - 5.0) / 0.7
        return [st]


class FallBack(Fall):
    def persons(self, t):
        st = super().persons(t)[0]
        st.fall_dir = "back"
        return [st]


class SitDown(Scenario):
    """Slowly sits down on the floor (3 s) at 1.4 m: NOT a fall."""
    duration = 11.0

    def persons(self, t):
        st = _walk(t, 0.0, 1.4)
        if t >= 4.0:
            st.walking = False
            st.crouch = (t - 4.0) / 3.0
        return [st]


class Distractor(Scenario):
    """Someone else (other clothes) crosses between the car and the person at 0.85 m, t=3..6."""
    duration = 9.0

    def persons(self, t):
        me = _walk(t, 0.0, 1.35)
        out = [me]
        if 3.0 <= t <= 6.0:
            other = _walk(t, -1.3 + 2.6 * (t - 3.0) / 3.0, 0.85, cadence=2.0)
            other.look = Look(shirt=(60, 160, 60), trousers=(60, 60, 70), height=1.65)
            out.append(other)
        return out


class Leave(Scenario):
    """Walks off to the side out of the picture (t=3..6)."""
    duration = 9.0

    def persons(self, t):
        return [_walk(t, 2.8 * _ease((t - 3) / 3.0), 1.2)]


class Curve(Scenario):
    """The car is in a bend: the tape behind it curves to the picture right; the person follows the TAPE."""
    duration = 10.0

    def line_x(self, z):
        return 0.22 * z * z

    def persons(self, t):
        z = 1.2
        return [_walk(t, self.line_x(z) + 0.04 * math.sin(t), z)]


SCENARIOS = {"follow": Follow, "drift": Drift, "drift_right": DriftRight, "off_line": OffLine,
             "off_line_right": OffLineRight, "close": Close, "far": Far, "fall": Fall,
             "fall_back": FallBack, "sit": SitDown, "distractor": Distractor, "leave": Leave, "curve": Curve}


# ------------------------------------------------------------------ renderer
class RearSim:
    def __init__(self, cfg, scenario="follow", reflections=True, seed=0, noise=4.0):
        self.cfg = cfg
        self.cam = RearCamera(cfg)
        self.sc = SCENARIOS[scenario]() if isinstance(scenario, str) else scenario
        self.reflections = reflections
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self._floor_maps()

    def _floor_maps(self):
        cam = self.cam
        w, h = cam.w, cam.h
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        q = np.stack([(u - cam.cx) / cam.f, -(v - cam.cy) / cam.f, np.ones_like(u)], -1)
        r = q @ cam.R                                     # rows of R.T applied: REAR-frame directions
        down = r[..., 1] < -1e-4
        t = np.where(down, -cam.hc / np.where(down, r[..., 1], -1), 0)
        self.fx = cam.C[0] + t * r[..., 0]
        self.fz = cam.C[2] + t * r[..., 2]
        self.floor = down & (self.fz < 12.0)
        # texture: 1 cm per pixel, 4 m wide (x -2..2), 14 m long, tiled along z
        rng = np.random.default_rng(1)
        tex = rng.normal(0, 1, (140, 40)).astype(np.float32)
        tex = cv2.resize(tex, (400, 1400), interpolation=cv2.INTER_CUBIC)
        tex = cv2.GaussianBlur(tex, (0, 0), 3) * 9 + rng.normal(0, 3, (1400, 400)).astype(np.float32)
        self.tex = np.clip(95 + tex, 0, 255).astype(np.float32)
        dist = np.sqrt(self.fx ** 2 + self.fz ** 2 + cam.hc ** 2)
        self.shade = np.clip(1.0 - 0.06 * dist, 0.55, 1.0)
        wall = np.linspace(185, 150, h)[:, None].repeat(w, 1)
        self.wall = np.stack([wall * 0.95, wall, wall * 1.05], -1).astype(np.float32)

    def truth(self, t):
        st = self.sc.persons(t)[0]
        lx = self.sc.line_x(st.z)
        return {"x": st.x, "z": st.z, "deviation": st.x - lx, "head_m": head_height(st), "fallen": st.fall >= 0.6,
                "in_view": self._in_view(st)}

    def _in_view(self, st):
        uv, d = self.cam.project([[st.x, 0.0, st.z], [st.x, 0.9, st.z]])
        return bool((d > 0.05).all() and (uv[:, 0] > -20).any() and (uv[:, 0] < self.cam.w + 20).any())

    def render(self, t):
        cam, sc = self.cam, self.sc
        travel = sc.car_speed * t
        mx = ((self.fx + 2.0) * 100.0).astype(np.float32)
        mz = (np.mod((self.fz + travel) * 100.0, 1399.0)).astype(np.float32)
        g = cv2.remap(self.tex, mx, mz, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * self.shade
        img = np.where(self.floor[..., None], np.stack([g * 0.97, g, g * 1.02], -1), self.wall)
        img = img.astype(np.float32)
        # glossy floor: a window reflection (bright band) far behind
        win = self.floor & (np.abs(self.fx - 0.7) < 0.35) & (self.fz > 2.6) & (self.fz < 4.0)
        img[win] = img[win] * 0.4 + 140
        # tape (3 cm, silver)
        zs = np.linspace(0.05, 6.0, 120)
        xs = np.array([sc.line_x(z) for z in zs])
        hw = self.cfg.tape_width_m / 2
        poly = np.concatenate([np.stack([xs - hw, np.zeros_like(zs), zs], 1), np.stack([xs + hw, np.zeros_like(zs), zs], 1)[::-1]])
        for i in range(len(zs) - 1):
            q = np.array([[xs[i] - hw, 0, zs[i]], [xs[i + 1] - hw, 0, zs[i + 1]], [xs[i + 1] + hw, 0, zs[i + 1]],
                          [xs[i] + hw, 0, zs[i]]])
            uv, d = cam.project(q)
            if (d > 0.05).all():
                cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), (200, 205, 210), lineType=cv2.LINE_AA, shift=4)
        del poly
        persons = sc.persons(t)
        if self.reflections:
            refl = np.zeros_like(img)
            mask = np.zeros(img.shape[:2], np.float32)
            for st in persons:
                for Q, col in self._sorted(person_parts(st)):
                    Qm = Q.copy()
                    Qm[:, 1] = -Qm[:, 1]
                    self._fill(refl, Qm, col)
                    self._fill(mask, Qm, 1.0)
            refl = cv2.GaussianBlur(refl, (0, 0), 2.5)
            mask = cv2.GaussianBlur(mask, (0, 0), 2.5)[..., None] * 0.22 * self.floor[..., None]
            img = img * (1 - mask) + refl * mask
        items = []
        for st in persons:
            items += person_parts(st)
        for Q, col in self._sorted(items):
            self._fill(img, Q, col)
        img = cv2.GaussianBlur(img, (3, 3), 0.7)
        if self.noise:
            img = img + self.rng.normal(0, self.noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _sorted(self, parts):
        C = self.cam.C
        return sorted(parts, key=lambda p: -float(np.linalg.norm(p[0].mean(0) - C)))

    def _fill(self, img, Q, col):
        uv, d = self.cam.project(Q)
        if (d < 0.12).any():                       # (no near-plane clipping: a box touching the lens is skipped)
            return
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(img, hull, col if isinstance(col, tuple) else (col,), lineType=cv2.LINE_AA, shift=4)
        if isinstance(col, tuple):
            dark = tuple(c * 0.75 for c in col)
            cv2.polylines(img, [hull], True, dark, 1, lineType=cv2.LINE_AA, shift=4)

    def frames(self, fps=15.0, t0=0.0, t1=None):
        t1 = self.sc.duration if t1 is None else t1
        n = int(round((t1 - t0) * fps))
        for i in range(n):
            t = t0 + i / fps
            yield t, self.render(t), self.truth(t)

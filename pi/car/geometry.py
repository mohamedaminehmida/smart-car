"""
Camera geometry: converts image pixels into real distances on the floor.

Model: pinhole camera mounted on the car at height `height_m`, tilted down by
`pitch_deg`, with horizontal field of view `hfov_deg`.

Car frame (metres), origin on the floor right below the camera (below the lens when the head looks straight
ahead at its calibration tilt):
    X = to the right, Y = up, Z = forward

The camera may sit on a pan-tilt head: `yaw_deg` (+ = looking right) and `pitch_deg` (+ = looking down) are the
head's angles (yaw about the vertical axis first, then pitch), and `lens_x_m` / `lens_z_m` (with `height_m`) are
where the lens is when the head is turned (it swings on the head's lever arm, car/camera_pose.py). All floor
coordinates stay in the CAR frame whatever the head does.

Main uses
  - pixel_to_ground(u, v)    -> (X, Z): where a floor pixel is, in metres
  - ground_to_pixel(X, Z)    -> (u, v)
  - height_at(u, v, Z)       -> Y: height of a pixel lying on a vertical surface at depth Z
  - birdseye(frame)          -> top view of the floor (metric), via a homography

The numbers are only as good as the calibration: height and above all pitch must be
measured on the real car (see calibrate_pitch()).
"""

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class CameraModel:
    width: int = 640
    height: int = 480
    hfov_deg: float = 62.0      # horizontal field of view (Pi Camera Module 3 standard ~66, USB webcams ~60)
    height_m: float = 0.12      # camera height above the floor
    pitch_deg: float = 12.0     # tilt down (positive = looking at the floor). 12 deg = good
                                # compromise: line + obstacles + arrow signs all visible
    yaw_deg: float = 0.0        # head pan (+ = looking right); the simulation also uses it for a turning car
    x_m: float = 0.0            # camera position in the world (simulation only; outputs are relative to it)
    z_m: float = 0.0
    lens_x_m: float = 0.0       # lens position in the car frame (head lever arm): it moves when the head turns,
    lens_z_m: float = 0.0       # while the car frame (and every output) stays put
    roll_deg: float = 0.0       # camera rolled about its optical axis (+ = clockwise seen from behind: its right
                                # side is lower). Small, from how the camera sits on its bracket ([G] calibration)

    # ------------------------------------------------------------------ intrinsics
    @property
    def fx(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def fy(self) -> float:
        return self.fx  # square pixels

    @property
    def cx(self) -> float:
        return self.width / 2

    @property
    def cy(self) -> float:
        return self.height / 2

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    def for_size(self, width: int, height: int) -> "CameraModel":
        """Same camera, different image resolution (field of view is kept)."""
        return replace(self, width=width, height=height)

    # ------------------------------------------------------------------ extrinsics
    def R(self) -> np.ndarray:
        """World -> camera rotation (camera axes: x right, y down, z forward)."""
        p, y = math.radians(self.pitch_deg), math.radians(self.yaw_deg)
        # yaw around the vertical axis, then pitch down
        Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
        Rp = np.array([[1, 0, 0],
                       [0, -math.cos(p), -math.sin(p)],
                       [0, -math.sin(p), math.cos(p)]])
        if self.roll_deg:
            r = math.radians(self.roll_deg)
            Rr = np.array([[math.cos(r), math.sin(r), 0], [-math.sin(r), math.cos(r), 0], [0, 0, 1]])
            return Rr @ Rp @ Ry
        return Rp @ Ry

    def C(self) -> np.ndarray:
        return np.array([self.x_m + self.lens_x_m, self.height_m, self.z_m + self.lens_z_m])

    # ------------------------------------------------------------------ projection
    def project(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixels (N,2) and camera depth (N,)."""
        P = np.atleast_2d(np.asarray(P, float))
        pc = (self.R() @ (P - self.C()).T).T
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([self.fx * pc[:, 0] / z + self.cx, self.fy * pc[:, 1] / z + self.cy], 1)
        return uv, z

    def ray(self, u, v) -> np.ndarray:
        """Viewing direction(s) in world coordinates for pixel(s) (u, v)."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        d = np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u)], -1)
        return d @ self.R()  # = (R^T d^T)^T

    def pixel_to_ground(self, u, v):
        """Floor position (X, Z) in metres of pixel(s) (u, v). NaN above the horizon."""
        d = self.ray(u, v)
        dy = d[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dy < -1e-9, -self.height_m / dy, np.nan)
        C = self.C()
        X = C[0] + t * d[..., 0] - self.x_m
        Z = C[2] + t * d[..., 2] - self.z_m
        return X, Z

    def ground_to_pixel(self, X, Z):
        P = np.stack([np.atleast_1d(X), np.zeros_like(np.atleast_1d(X)), np.atleast_1d(Z)], -1)
        uv, _ = self.project(P + np.array([self.x_m, 0, self.z_m]))
        return uv

    def height_at(self, u, v, Z):
        """Height (m) of a pixel that lies on a vertical surface at forward distance Z (car frame)."""
        d = self.ray(u, v)
        t = (Z - self.lens_z_m) / d[..., 2]
        return self.height_m + t * d[..., 1]

    def ground_homography(self) -> np.ndarray:
        """3x3 matrix: floor point (X, Z, 1) in the car frame -> image pixel (homogeneous).

        Written from the camera matrices instead of from four projected corners, so it stays exact when some
        of the floor area lies behind the camera (head panned far to one side)."""
        R = self.R()
        o = np.array([self.x_m, 0.0, self.z_m]) - self.C()
        return self.K() @ np.stack([R[:, 0], R[:, 2], R @ o], 1)

    def ground_depth(self, X, Z):
        """Distance of floor points in front of the camera along its optical axis (negative = behind it)."""
        R = self.R()
        C = self.C()
        return R[2, 0] * (np.asarray(X, float) + self.x_m - C[0]) - R[2, 1] * C[1] \
            + R[2, 2] * (np.asarray(Z, float) + self.z_m - C[2])

    def horizon_v(self) -> float:
        """Image row of the horizon at the middle column (pixels above it never touch the floor). With a rolled
        camera the horizon is slanted: see horizon_line()."""
        return self.cy - self.fy * math.tan(math.radians(self.pitch_deg)) / math.cos(math.radians(self.roll_deg))

    def horizon_line(self):
        """The horizon as an image line (a, b, c) with a u + b v + c = 0, normalised (a^2 + b^2 = 1), b > 0:
        a u + b v + c > 0 for pixels BELOW the horizon (floor side)."""
        l = np.linalg.inv(self.K()).T @ self.R() @ np.array([0.0, 1.0, 0.0])      # image of the plane at infinity's Y=0
        l = l / math.hypot(l[0], l[1])
        return tuple(float(x) for x in (-l if l[1] < 0 else l))

    # ------------------------------------------------------------------ bird's-eye view
    def birdseye_homography(self, x_range=(-0.5, 0.5), z_range=(0.15, 1.5), px_per_m=200):
        """Homography image -> top view. Top view: x to the right, far = top of the image."""
        X0, X1 = x_range
        Z0, Z1 = z_range
        W, H = int((X1 - X0) * px_per_m), int((Z1 - Z0) * px_per_m)
        # top-view pixel (col, row) -> floor (X, Z) = (X0 + col / k, Z1 - row / k)
        A = np.array([[1.0 / px_per_m, 0.0, X0], [0.0, -1.0 / px_per_m, Z1], [0.0, 0.0, 1.0]])
        Hm = np.linalg.inv(self.ground_homography() @ A)
        return Hm / Hm[2, 2], (W, H)

    def birdseye_valid(self, x_range=(-0.5, 0.5), z_range=(0.15, 1.5), px_per_m=200, margin_m=0.02):
        """Top-view cells (bool, H x W) that the camera really sees: inside the picture AND in front of the lens
        (a homography also maps points behind the camera into the picture, mirrored)."""
        Hm, (W, H) = self.birdseye_homography(x_range, z_range, px_per_m)
        inside = cv2.warpPerspective(np.full((self.height, self.width), 255, np.uint8), Hm, (W, H),
                                     flags=cv2.INTER_NEAREST) > 0
        X = x_range[0] + (np.arange(W) + 0.5) / px_per_m
        Z = z_range[1] - (np.arange(H) + 0.5) / px_per_m
        front = self.ground_depth(X[None, :], Z[:, None]) > margin_m
        return inside & front

    def birdseye(self, frame, x_range=(-0.5, 0.5), z_range=(0.15, 1.5), px_per_m=200):
        Hm, size = self.birdseye_homography(x_range, z_range, px_per_m)
        return cv2.warpPerspective(frame, Hm, size)


def calibrate_pitch(cam: CameraModel, v_pixel: float, true_distance_m: float, u_pixel: Optional[float] = None) -> float:
    """Find the camera pitch from ONE floor mark at a known distance.

    Put a piece of tape on the floor across the car, at e.g. 50 cm (measured from the point under the camera),
    read its image row v_pixel (at column u_pixel, default the centre: with the head panned the strip is slanted
    in the picture, so the column matters), and call this function. Returns the pitch in degrees (bisection)."""
    u = cam.cx if u_pixel is None else float(u_pixel)
    lo, hi = -10.0, 85.0
    for _ in range(60):
        mid = (lo + hi) / 2
        _, Z = replace(cam, pitch_deg=mid).pixel_to_ground(u, v_pixel)
        # larger pitch -> the same row sees a closer floor point
        if np.isnan(Z) or Z > true_distance_m:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def load_camera(path: Optional[str] = None, **overrides) -> CameraModel:
    """Load a CameraModel from a small JSON file (written by calibrate.py), or defaults."""
    import json
    import os
    params = {}
    if path and os.path.exists(path):
        with open(path) as f:
            params = json.load(f)
    params.update(overrides)
    return CameraModel(**params)

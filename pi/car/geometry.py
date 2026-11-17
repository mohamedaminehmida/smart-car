"""
Camera geometry: converts image pixels into real distances on the floor.

Model: pinhole camera mounted on the car at height `height_m`, tilted down by
`pitch_deg`, with horizontal field of view `hfov_deg`.

Car frame (metres), origin on the floor right below the camera:
    X = to the right, Y = up, Z = forward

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
    yaw_deg: float = 0.0        # used by the simulation for a car that is turning
    x_m: float = 0.0            # camera position in the world (simulation only)
    z_m: float = 0.0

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
        return Rp @ Ry

    def C(self) -> np.ndarray:
        return np.array([self.x_m, self.height_m, self.z_m])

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
        """Height (m) of a pixel that lies on a vertical surface at forward distance Z."""
        d = self.ray(u, v)
        t = Z / d[..., 2]
        return self.height_m + t * d[..., 1]

    def horizon_v(self) -> float:
        """Image row of the horizon (pixels above it never touch the floor)."""
        return self.cy - self.fy * math.tan(math.radians(self.pitch_deg))

    # ------------------------------------------------------------------ bird's-eye view
    def birdseye_homography(self, x_range=(-0.5, 0.5), z_range=(0.15, 1.5), px_per_m=200):
        """Homography image -> top view. Top view: x to the right, far = top of the image."""
        X0, X1 = x_range
        Z0, Z1 = z_range
        src = self.ground_to_pixel(np.array([X0, X1, X1, X0]), np.array([Z1, Z1, Z0, Z0]))
        W, H = int((X1 - X0) * px_per_m), int((Z1 - Z0) * px_per_m)
        dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        return cv2.getPerspectiveTransform(np.float32(src), dst), (W, H)

    def birdseye(self, frame, x_range=(-0.5, 0.5), z_range=(0.15, 1.5), px_per_m=200):
        Hm, size = self.birdseye_homography(x_range, z_range, px_per_m)
        return cv2.warpPerspective(frame, Hm, size)


def calibrate_pitch(cam: CameraModel, v_pixel: float, true_distance_m: float) -> float:
    """Find the camera pitch from ONE floor mark at a known distance.

    Put a piece of tape on the floor straight in front of the car, at e.g. 50 cm
    (measured from the point under the camera), read its image row v_pixel,
    and call this function. Returns the pitch in degrees (bisection)."""
    lo, hi = -10.0, 80.0
    for _ in range(60):
        mid = (lo + hi) / 2
        _, Z = replace(cam, pitch_deg=mid).pixel_to_ground(cam.cx, v_pixel)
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

"""Rear camera model: pinhole, tilted up, at a known height. Picture pixels <-> floor points (REAR frame).

Course "Representation of images and videos": image formation (pinhole projection, focal length from the field
of view) and the perspective transform of the floor plane (homography) used for the bird's-eye view.
"""
import math

import numpy as np


class RearCamera:
    def __init__(self, cfg):
        self.w, self.h = int(cfg.width), int(cfg.height)
        self.f = (self.w / 2.0) / math.tan(math.radians(cfg.hfov_deg) / 2.0)
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        self.hc = float(cfg.cam_height_m)
        self.pitch = math.radians(cfg.cam_pitch_up_deg)
        self.lat = float(cfg.cam_lateral_m)
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        # camera axes in the REAR frame (X right, Y up, Z away): optical axis tilted up by pitch
        self.R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)      # rows: cam x, cam y (up), cam z (axis)
        self.C = np.array([self.lat, self.hc, 0.0])

    @property
    def vfov_deg(self):
        return math.degrees(2 * math.atan(self.cy / self.f))

    def project(self, P):
        """Points (N, 3) as (x, y up, z) in the REAR frame -> pixels (N, 2), depth (N,)."""
        P = np.atleast_2d(np.asarray(P, float)) - self.C
        q = P @ self.R.T                    # (x right, y up, z forward) camera coordinates
        d = q[:, 2]
        dd = np.where(np.abs(d) < 1e-6, 1e-6, d)
        u = self.cx + self.f * q[:, 0] / dd
        v = self.cy - self.f * q[:, 1] / dd
        return np.stack([u, v], 1), d

    def ray(self, u, v):
        """Direction (REAR frame) of the ray through pixel (u, v)."""
        q = np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, 1.0])
        return self.R.T @ q

    def floor_point(self, u, v):
        """Floor point (x, z) seen at pixel (u, v), or None above the horizon."""
        r = self.ray(u, v)
        if r[1] >= -1e-6:
            return None
        t = -self.hc / r[1]
        p = self.C + t * r
        return float(p[0]), float(p[2])

    def height_at(self, u, v, z):
        """Height above the floor of the point seen at pixel (u, v) at distance z (on the vertical plane z)."""
        r = self.ray(u, v)
        if r[2] <= 1e-6:
            return None
        t = z / r[2]
        return float(self.hc + t * r[1])

    def nearest_floor_z(self):
        """Closest floor distance in the picture (bottom row, centre)."""
        p = self.floor_point(self.cx, self.h - 1)
        return p[1] if p else float("inf")

    def birdseye(self, x_half, z0, z1, px_per_m=100.0):
        """Homography picture -> bird's-eye image of the floor rectangle |x| <= x_half, z0..z1.
        Bird's-eye image: column = (x + x_half) * k, row = (z1 - z) * k (far at the top)."""
        import cv2
        k = px_per_m
        corners = np.array([[-x_half, 0, z0], [x_half, 0, z0], [x_half, 0, z1], [-x_half, 0, z1]], float)
        uv, _ = self.project(corners)
        dst = np.array([[0, (z1 - z0) * k], [2 * x_half * k, (z1 - z0) * k], [2 * x_half * k, 0], [0, 0]], np.float32)
        H = cv2.getPerspectiveTransform(uv.astype(np.float32), dst)
        size = (int(round(2 * x_half * k)), int(round((z1 - z0) * k)))
        return H, size

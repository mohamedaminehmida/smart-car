"""The floor around the car as an evidence map (ATLAS step 2): the car's short memory.

The camera sees a small piece of floor, and a different piece for every head pose (looking far, looking near,
looking into a bend). Each frame's tape likeness is laid on a grid of the FLOOR that stays fixed while the car moves
(an "occupancy grid" in robotics): 2 cm cells, 4 m x 4 m, following the car. Every cell keeps the log-odds that it
is tape:

    L(cell) += weight x gain x (p - 0.5)          clipped to [L_MIN, L_MAX]

  * weight: how well this pixel measures this cell. Near floor is seen with many pixels and its distance is exact;
    far floor is seen at a grazing angle, where one degree of tilt error is 10-20 cm on the floor (at 9 cm camera
    height): weight ~ (d0 / distance)^2. A frame taken while the head was moving, or blurred, counts less.
    So a cell seen near AND far ends up where the NEAR view put it, and far views only fill what was never seen
    near: that is how the low and the high head positions are combined.
  * p < 0.5 lowers the cell: floor seen as floor erases an old false alarm, and a reflection that moved on.
    Fully only where the tape would have been resolved, though: a tape crossing the view is f h w / d^2 pixels
    tall, one pixel at 60 cm for this camera; further away "no tape seen" counts 30 % and never as "seen".
  * Evidence fades with the distance driven (odometry drifts) and slowly with time.

One cv2.warpPerspective per frame does the projection: grid cell -> odometry frame -> car frame at the time of the
frame -> pixel (the camera model of the head pose the frame was taken with).
"""
import math

import cv2
import numpy as np

L_MIN, L_MAX = -3.0, 5.0


class LineMemory:
    def __init__(self, cell=0.02, n=200):
        self.cell = float(cell)
        self.n = int(n)
        self.reset()

    def reset(self):
        n = self.n
        self.L = np.zeros((n, n), np.float32)
        self.seen_t = np.full((n, n), -1e9, np.float32)      # last time a cell was observed with a useful weight
        self.seen_w = np.zeros((n, n), np.float32)           # best weight it was ever observed with (where a tape
                                                             # would have been resolved: see integrate)
        self.seen_s = np.full((n, n), -1e9, np.float32)      # odometer (m) when it was last observed
        self.pos_s0 = np.full((n, n), 1e9, np.float32)       # odometer when it was first / last seen AS TAPE
        self.pos_s1 = np.full((n, n), -1e9, np.float32)
        self.s_start = None                                  # odometer at the first frame after a reset
        self.x0 = -n * self.cell / 2.0                       # world coordinates of the grid's corner (col 0, row 0)
        self.z0 = -n * self.cell / 2.0
        self.last_s = None
        self.last_t = None
        self.frames = 0
        self._k5 = np.ones((3, 3), np.uint8)
        self._cc, self._rr = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))

    # ------------------------------------------------------------------ coordinates
    def to_cell(self, W):
        W = np.asarray(W, np.float64).reshape(-1, 2)
        return np.stack([(W[:, 0] - self.x0) / self.cell - 0.5, (W[:, 1] - self.z0) / self.cell - 0.5], 1)

    def to_world(self, C):
        C = np.asarray(C, np.float64).reshape(-1, 2)
        return np.stack([self.x0 + (C[:, 0] + 0.5) * self.cell, self.z0 + (C[:, 1] + 0.5) * self.cell], 1)

    def recenter(self, pose):
        """Keep the car in the middle half of the grid: shift by whole cells (what leaves is forgotten)."""
        n, c = self.n, self.cell
        col = (pose[0] - self.x0) / c
        row = (pose[1] - self.z0) / c
        dc = int(round(col - n / 2)) if abs(col - n / 2) > n / 5 else 0
        dr = int(round(row - n / 2)) if abs(row - n / 2) > n / 5 else 0
        if not dc and not dr:
            return False
        for A, fill in ((self.L, 0.0), (self.seen_t, -1e9), (self.seen_w, 0.0), (self.seen_s, -1e9),
                        (self.pos_s0, 1e9), (self.pos_s1, -1e9)):
            B = np.full_like(A, fill)
            src_r = slice(max(dr, 0), n + min(dr, 0))
            dst_r = slice(max(-dr, 0), n + min(-dr, 0))
            src_c = slice(max(dc, 0), n + min(dc, 0))
            dst_c = slice(max(-dc, 0), n + min(-dc, 0))
            B[dst_r, dst_c] = A[src_r, src_c]
            A[...] = B
        self.x0 += dc * c
        self.z0 += dr * c
        return True

    # ------------------------------------------------------------------ fading
    def fade(self, t, s, dist_m=2.5, time_s=20.0):
        """Evidence loses weight with the distance driven (s = odometer, m) and with time."""
        if self.last_s is not None:
            k = math.exp(-abs(s - self.last_s) / dist_m - max(t - self.last_t, 0.0) / time_s)
            if k < 0.9995:
                self.L *= k
                self.last_s, self.last_t = s, t
        else:
            self.last_s, self.last_t = s, t

    # ------------------------------------------------------------------ one frame
    def grid_to_pixel(self, cam, pose, shift=0.0):
        """3x3: grid (col, row, 1) -> pixel of `cam`, for the car at `pose` (x, z, heading; + = turned right).
        `pose` is the pilot frame (rear axle); the camera frame's origin is `shift` metres ahead of it."""
        c = self.cell
        A = np.array([[c, 0.0, self.x0 + 0.5 * c], [0.0, c, self.z0 + 0.5 * c], [0.0, 0.0, 1.0]])   # grid -> world
        px, pz, th = pose
        s, co = math.sin(th), math.cos(th)
        T = np.array([[co, -s, -(px * co - pz * s)], [s, co, -(px * s + pz * co) - shift], [0.0, 0.0, 1.0]])
        # cv2 samples pixel index i at the pixel's centre, which the camera model calls i + 0.5
        Hp = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]]) @ cam.ground_homography()
        return Hp @ T @ A, T @ A

    def integrate(self, p, cam, pose, t, quality=1.0, v_top=0.0, d0=0.45, d_max=1.6, gain_pos=3.2, gain_neg=1.8,
                  shift=0.0, s=0.0, tape_m=0.03):
        """p: tape likeness (h, w) of a frame taken by `cam` (a CameraModel for that size and head pose) with the
        car at `pose`. v_top: first image row that shows floor (rows above: wall, horizon). Returns the number of
        cells updated."""
        h, w = p.shape
        M, G = self.grid_to_pixel(cam, pose, shift)
        n = self.n
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        obs = cv2.warpPerspective(p, M, (n, n), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        row_w = np.ones((h, w), np.float32)
        v0 = int(max(0, math.ceil(v_top)))
        row_w[:min(v0, h)] = 0.0
        row_w[:, 0] = row_w[:, -1] = 0.0                       # so the border interpolates to "not seen"
        row_w[-1] = 0.0
        wgt = cv2.warpPerspective(row_w, M, (n, n), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # car-frame coordinates of the cells (linear in col, row), for the distance and the "in front of the lens" test
        X = G[0, 0] * self._cc + G[0, 1] * self._rr + G[0, 2]
        Z = G[1, 0] * self._cc + G[1, 1] * self._rr + G[1, 2]
        depth = cam.ground_depth(X, Z)
        d = np.sqrt((X - cam.lens_x_m) ** 2 + (Z - cam.lens_z_m) ** 2)
        wgt *= (depth > 0.03) & (d < d_max)
        wgt *= np.minimum(1.0, (d0 / np.maximum(d, 1e-3)) ** 2) * float(quality)
        m = wgt > 0.02
        if not m.any():
            return 0
        # "tape" counts fully; "floor" counts less, and much less far away: a pose error of one cell must not erase
        # a thin tape seen from afar, while floor seen from close still clears a reflection quickly
        # A cell is only called "floor" when no tape was seen within 1 cell (2 cm) of it in this frame: the head
        # pose is never known exactly, and a view shifted by a centimetre must not eat the edges of a thin tape.
        near_tape = cv2.dilate(obs, self._k5)
        # "no tape here" is only fully believed where a tape would have been visible: a tape crossing the view
        # sideways is f h w / d^2 pixels tall (a 3 cm tape at 60 cm: ONE pixel of this 160 x 120 picture: the
        # vision cannot see it there). Further away it still erases (slowly: far reflections must go), but it does
        # not count as "seen" for the end of the line: the far part of a bend was written as floor and the line
        # "ended" there, in the middle of the track.
        res = np.clip((float(tape_m) * cam.fx * cam.height_m / np.maximum(d * d, 1e-4) - 1.2) / 1.5, 0.0, 1.0)
        dl = np.where(obs > 0.5, (obs - 0.5) * gain_pos * wgt,
                      np.minimum(near_tape - 0.5, 0.0) * gain_neg * wgt * wgt * (0.3 + 0.7 * res))
        np.clip(self.L + dl, L_MIN, L_MAX, out=self.L)
        wgt_seen = wgt * res                           # seen well enough to say "no tape" (end of line, staleness)
        good = wgt_seen > 0.15
        self.seen_t[good] = t
        self.seen_s[good] = s
        if self.s_start is None:
            self.s_start = s
        tape = m & (obs > 0.6)
        # (seen as tape while the car has not moved yet counts as "from the start": the first view is all we have)
        np.minimum(self.pos_s0, np.where(tape, s if s - self.s_start > 0.02 else -1e6, 1e9), out=self.pos_s0)
        np.maximum(self.pos_s1, np.where(tape, s, -1e9), out=self.pos_s1)
        gone = self.L < -1.0                           # cleared cells start again from nothing
        self.pos_s0[gone] = 1e9
        self.pos_s1[gone] = -1e9
        np.maximum(self.seen_w, wgt_seen, out=self.seen_w)
        self.frames += 1
        return int(m.sum())

    # ------------------------------------------------------------------ reading
    def evidence(self, confirm_m=0.06):
        """Positive evidence 0..1 per cell. Tape stays where it is while the car drives past; the reflection of a
        lamp or a window travels WITH the car, so a floor cell shows it only for a few centimetres of driving.
        Evidence seen as tape over less than `confirm_m` of travel counts for a third only."""
        E = np.clip(self.L, 0.0, L_MAX) * (1.0 / L_MAX)
        if confirm_m > 0:
            span = self.pos_s1 - self.pos_s0
            E *= np.clip(span * (1.0 / confirm_m), 0.33, 1.0)
        return E

    @staticmethod
    def sample_linear(A, C):
        """Values of the float32 grid A at fractional cells C (N, 2) = (col, row), interpolated (bilinear), 0
        outside. For smooth grids (the ridge map): the path's points then sit between cells."""
        C = np.asarray(C, np.float32).reshape(-1, 2)
        out = cv2.remap(A, C[:, 0].reshape(1, -1), C[:, 1].reshape(1, -1), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out.reshape(-1)

    def sample(self, A, C):
        """Values of grid A at fractional cells C (N, 2) = (col, row); nearest cell, 0 outside."""
        C = np.asarray(C)
        ci = np.rint(C[:, 0]).astype(np.int32)
        ri = np.rint(C[:, 1]).astype(np.int32)
        ok = (ci >= 0) & (ci < self.n) & (ri >= 0) & (ri < self.n)
        out = np.zeros(len(C), A.dtype)
        out[ok] = A[ri[ok], ci[ok]]
        return out

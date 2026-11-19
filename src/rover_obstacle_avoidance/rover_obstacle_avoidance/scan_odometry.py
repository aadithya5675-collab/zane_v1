"""How far the rover moved, from the LiDAR (docs/CAMERA_HAZARDS.md).

The seek dead-reckons its position from the gyro heading and the commanded
speed: there are no wheel encoders. The real speed is not the commanded one
-- 0.069 m/s for 0.12 commanded on 2026-11-06 (battery, ESC deadband, floor)
-- so the position runs ~1.7x ahead of the rover, and everything placed by
it drifts: the camera's rocks and craters once they leave the frame (it sees
nothing closer than ~0.7 m), the marker's remembered spot, the length of a
sidestep leg.

Here each scan is matched to a keyframe scan, translation only, starting
from where the command puts the rover and with the heading from the gyro
(better at rotation than any scan match). A keyframe point on a surface (a
wall, a block face) counts only across that surface: point to point, with the
scan thinned, nearest neighbours on a long wall sit up to half a point spacing
along it and pull the match sideways. A point on no surface (a post, a chair
leg, a corner) counts in full. A direction nothing constrains (a corridor)
keeps the command's guess, so it is never worse than dead reckoning. Too few
points paired -> None, and the caller dead-reckons for that cycle.

Pure numpy, no ROS: unit-tested on its own, replayed on the real bags
(sim/gazebo/tools/odometry_check.py).
"""
import math

import numpy as np


class ScanOdometry:
    """Gyro-frame (x, y) of the rover from successive scans.

    ``step(points, yaw, guess)``: ``points`` the scan in the body frame (the
    rover's own outline already removed), ``yaw`` the gyro heading, ``guess``
    the dead-reckoned (x, y). Returns the matched (x, y), or None.
    """

    def __init__(self, gate=0.25, reach=0.30, min_pairs=40, key_distance=0.10,
                 key_turn=0.17, max_points=200, max_range=4.0):
        self.gate = float(gate)              # m across a surface, first pass
        self.reach = float(reach)            # m to the nearest keyframe point
        self.min_pairs = int(min_pairs)
        self.key_distance = float(key_distance)
        self.key_turn = float(key_turn)
        self.max_points = int(max_points)
        self.max_range = float(max_range)
        self.reset()

    def reset(self):
        self._key = None            # keyframe points, gyro frame
        self._normals = None        # their surfaces' unit normals; NaN: on none
        self._key_pose = None       # (x, y, yaw) it was taken at
        self.pairs = 0              # points paired in the last match

    def _thin(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = points[np.hypot(points[:, 0], points[:, 1]) < self.max_range]
        if len(points) > self.max_points:
            points = points[np.linspace(0, len(points) - 1, self.max_points).astype(int)]
        return points

    @staticmethod
    def surface_normals(points, k=5, radius=0.30):
        """Unit normal of the line through each point's ``k`` nearest
        neighbours within ``radius``; NaN where they do not lie on a line
        (a corner, a post, clutter) or are too few."""
        n = len(points)
        if n < 3:
            return np.full((n, 2), np.nan)
        k = min(k, n)
        d2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
        nb = np.argpartition(d2, k - 1, axis=1)[:, :k]            # itself included
        near = np.take_along_axis(d2, nb, axis=1) < radius * radius
        count = near.sum(1)
        group = points[nb]
        mean = (group * near[..., None]).sum(1) / np.maximum(count, 1)[:, None]
        spread = (group - mean[:, None, :]) * near[..., None]
        values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', spread, spread))
        normals = vectors[:, :, 0].copy()                          # least spread: across
        line = values[:, 0] <= 0.1 * np.maximum(values[:, 1], 1e-12)
        normals[(count < 3) | ~line] = np.nan
        return normals

    def _keyframe(self, rotated, x, y, yaw):
        if len(rotated) >= self.min_pairs:
            self._key = rotated + (x, y)
            self._normals = self.surface_normals(self._key)
            self._key_pose = (x, y, yaw)
        else:
            self.reset()

    def step(self, points, yaw, guess):
        pts = self._thin(points)
        c, s = math.cos(yaw), math.sin(yaw)
        rotated = np.column_stack((c * pts[:, 0] - s * pts[:, 1],
                                   s * pts[:, 0] + c * pts[:, 1]))
        x, y = float(guess[0]), float(guess[1])
        if self._key is None:
            self._keyframe(rotated, x, y, yaw)
            return None
        key, normals = self._key, self._normals
        key2 = (key ** 2).sum(1)
        gate = self.gate
        self.pairs = 0
        for _ in range(10):
            world = rotated + (x, y)
            # squared distances as |a|^2 + |b|^2 - 2ab: one matrix product
            d2 = (world ** 2).sum(1)[:, None] + key2[None, :] - 2.0 * world @ key.T
            idx = d2.argmin(1)
            d = key[idx] - world
            n = normals[idx]
            line = np.isfinite(n[:, 0])
            n = np.where(line[:, None], n, 0.0)
            across = np.einsum('ij,ij->i', n, d)                   # off the surface
            size = np.where(line, np.abs(across), np.hypot(d[:, 0], d[:, 1]))
            ok = (d2[np.arange(len(world)), idx] < self.reach ** 2) & (size < gate)
            if ok.sum() < self.min_pairs:
                break        # a tighter gate thinned a sparse scan: keep the last estimate
            self.pairs = int(ok.sum())
            w = np.minimum(1.0, 0.02 / np.maximum(size, 1e-9)) * ok     # Huber: strays count less
            on, off_ = w * line, w * ~line
            # surface points: n n^T and n (n.d); the rest: I and d
            a = np.einsum('i,ij,ik->jk', on, n, n) + off_.sum() * np.eye(2)
            b = (on * across) @ n + off_ @ d
            # damped: along a direction nothing constrains the shift stays ~0
            shift = np.linalg.solve(a + 1e-3 * self.pairs * np.eye(2), b)
            x, y = x + shift[0], y + shift[1]
            gate = max(0.03, gate * 0.6)
            if math.hypot(*shift) < 5e-4:
                break
        if self.pairs < self.min_pairs:
            self.reset()                                          # start afresh from here
            return None
        kx, ky, kyaw = self._key_pose
        turned = abs(math.atan2(math.sin(yaw - kyaw), math.cos(yaw - kyaw)))
        if math.hypot(x - kx, y - ky) > self.key_distance or turned > self.key_turn:
            self._keyframe(rotated, x, y, yaw)
        return x, y

"""Where on the sand a pixel is: the camera's ray cut with the ground plane.

A detected rock or crater is a box in the image; where it meets the sand is
a place on the ground, and with the camera's height and tilt known that
place is fixed by geometry (inverse perspective mapping) -- not by how big
the thing looks. Body frame as the rest of the rover: x forward, y left,
origin under the LiDAR on the ground plane. docs/CAMERA_HAZARDS.md.

Pure Python, no ROS.
"""
import math

import numpy as np


class CameraGround:
    """A pinhole camera at (x, y, height) on the body, looking along ``yaw``
    (rad, positive left) and pitched up by ``pitch_up`` (rad; negative looks
    down). ``fx``/``fy`` in pixels, (``cx``, ``cy``) the image centre.
    ``roll`` (rad): the camera twisted about its axis, positive = the image's
    right side shows the level world lower (a 2.8 deg twist on 2026-11-27)."""

    def __init__(self, fx, fy, cx, cy, height, pitch_up=0.0, x=0.0, y=0.0,
                 yaw=0.0, max_range=3.0, roll=0.0):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.height = float(height)
        self.pitch_up = float(pitch_up)
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.max_range = float(max_range)
        self.roll = float(roll)
        self.min_x = 0.45          # m, just ahead of the bucket (front 0.413)
        self.crater_min_radius = 0.25   # m: a camera crater is marked at least this big

    def ray(self, u, v):
        """Unit direction of pixel (u, v) in the body frame."""
        # camera axes: forward, left, up; image u right, v down
        du, dv = u - self.cx, v - self.cy
        if self.roll:
            cr, sr = math.cos(self.roll), math.sin(self.roll)
            du, dv = cr * du + sr * dv, -sr * du + cr * dv
        d = np.array([1.0, -du / self.fx, -dv / self.fy])
        cp, sp = math.cos(self.pitch_up), math.sin(self.pitch_up)
        d = np.array([cp * d[0] - sp * d[2], d[1], sp * d[0] + cp * d[2]])
        cy_, sy_ = math.cos(self.yaw), math.sin(self.yaw)
        d = np.array([cy_ * d[0] - sy_ * d[1], sy_ * d[0] + cy_ * d[1], d[2]])
        return d / np.linalg.norm(d)

    def ground(self, u, v):
        """(x, y) on the ground plane, or None above the horizon or too far."""
        d = self.ray(u, v)
        if d[2] >= -1e-6:
            return None
        t = self.height / -d[2]
        gx, gy = self.x + t * d[0], self.y + t * d[1]
        if math.hypot(gx - self.x, gy - self.y) > self.max_range:
            return None
        return gx, gy

    def project(self, point):
        """Pixel (u, v) of a body-frame 3D point, or None behind the camera."""
        px, py, pz = point
        dx, dy, dz = px - self.x, py - self.y, pz - self.height
        cy_, sy_ = math.cos(-self.yaw), math.sin(-self.yaw)
        dx, dy = cy_ * dx - sy_ * dy, sy_ * dx + cy_ * dy
        cp, sp = math.cos(-self.pitch_up), math.sin(-self.pitch_up)
        dx, dz = cp * dx - sp * dz, sp * dx + cp * dz
        if dx <= 1e-6:
            return None
        du, dv = -self.fx * dy / dx, -self.fy * dz / dx
        if self.roll:
            cr, sr = math.cos(self.roll), math.sin(self.roll)
            du, dv = cr * du - sr * dv, sr * du + cr * dv
        return self.cx + du, self.cy + dv

    def measure(self, box):
        """(ahead, lateral, width, height) in m for an obstacle box
        (u0, v0, u1, v1) whose bottom is where it stands on the floor:
        the foot's middle from the lens, straight ahead and to the left (+),
        its width across the foot, its height from the top edge's ray at
        the foot's distance. None if the foot is above the horizon.
        Checked on 17 x 20 cm bricks at 0.5 / 1.0 m (2026-12-08)."""
        u0, v0, u1, v1 = box
        mid = self.ground((u0 + u1) / 2.0, v1)
        left, right = self.ground(u0, v1), self.ground(u1, v1)
        if mid is None or left is None or right is None:
            return None
        dx, dy = mid[0] - self.x, mid[1] - self.y
        dist = math.hypot(dx, dy)
        top = self.ray((u0 + u1) / 2.0, v0)
        flat = math.hypot(top[0], top[1])
        height = self.height + top[2] * dist / flat if flat > 1e-6 else float('nan')
        width = math.hypot(left[0] - right[0], left[1] - right[1])
        return dx, dy, width, max(0.0, height)

    def box_points(self, box, kind, spacing=0.05):
        """Ground points for a detection box (u0, v0, u1, v1) in pixels.

        ``rock``: its foot -- the bottom edge, where it meets the sand.
        ``crater``: a ring through the near rim (bottom edge) and the far rim
        (top edge), as wide as the box at the near rim -- a hole is level
        with the sand, so both edges are on the ground plane.
        """
        u0, v0, u1, v1 = box
        foot = [self.ground(u, v1) for u in np.linspace(u0, u1, 9)]
        foot = [p for p in foot if p is not None]
        if not foot:
            return np.empty((0, 2))
        foot = np.array(foot)
        if kind != 'crater':
            foot = _resample(foot, spacing)
            if v1 >= 2 * self.cy - 2:
                # Cut by the frame's bottom: the real foot is nearer, on the
                # same rays, so nearer AND closer to the centre line (sun1,
                # 2026-12-08: a post read 0.52 m aside was hit). Copies along
                # the rays toward the camera.
                cam = np.array([self.x, self.y])
                near = np.vstack([cam + k * (foot - cam) for k in (0.8, 0.6)])
                # never on or behind the bucket (sun6: copies at x 0.34 read
                # as "0.00 m ahead" and blocked every move)
                foot = np.vstack([foot, near[near[:, 0] >= self.min_x]])
            return foot
        far = self.ground((u0 + u1) / 2, v0)
        near_mid = foot[len(foot) // 2]
        if far is None:
            return _resample(foot, spacing)
        centre = (np.array(far) + near_mid) / 2
        along = np.array(far) - near_mid
        depth = np.linalg.norm(along) / 2
        width = np.linalg.norm(foot[-1] - foot[0]) / 2
        if depth < 1e-3 or width < 1e-3:
            return foot
        # the box is only the deepest patch the depth sees (arena1: the ring
        # was smaller than the hole it drove into); arena craters are 40-50 cm
        ax = along / (2 * depth)               # unit, before the size grows
        depth, width = max(depth, self.crater_min_radius), max(width, self.crater_min_radius)
        side = np.array([-ax[1], ax[0]])
        n = max(12, int(2 * math.pi * max(depth, width) / spacing))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return (centre + np.outer(depth * np.cos(t), ax)
                + np.outer(width * np.sin(t), side))


def _resample(polyline, spacing):
    out = [polyline[0]]
    for a, b in zip(polyline, polyline[1:]):
        steps = max(1, int(np.linalg.norm(b - a) / spacing))
        for k in range(1, steps + 1):
            out.append(a + (b - a) * k / steps)
    return np.array(out)


def gaps(measures, body=0.525, margin=0.12, depth_tol=0.35):
    """Free gaps between neighbouring obstacles at about the same distance.

    ``measures``: CameraGround.measure results (ahead, side, width, height).
    Returns [(i, j, gap m, verdict)] for obstacles i (left) and j (right)
    whose distances differ by less than ``depth_tol``: 'fits' when the body
    plus a margin each side goes through (what the planner will take),
    'tight' when only the body does, 'no' otherwise. Only what the camera
    sees: a gap to the edge of the view is not judged."""
    seen = sorted(((m[1], i, m) for i, m in enumerate(measures) if m is not None),
                  reverse=True)                                  # left (+y) first
    out = []
    for (_, i, a), (_, j, b) in zip(seen, seen[1:]):
        if abs(a[0] - b[0]) > depth_tol:
            continue
        gap = (a[1] - a[2] / 2) - (b[1] + b[2] / 2)
        verdict = 'fits' if gap >= body + 2 * margin else 'tight' if gap >= body else 'no'
        out.append((i, j, gap, verdict))
    return out


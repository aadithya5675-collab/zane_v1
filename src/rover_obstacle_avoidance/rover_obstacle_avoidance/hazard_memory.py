"""Hazards the camera saw, remembered where they are (docs/CAMERA_HAZARDS.md).

The camera sees rocks and craters ahead of the rover but nothing close in
front of it (the bottom of its frame is ~0.7 m ahead) and nothing behind. A
crater seen at 2 m has left the frame long before the rover reaches it, so
what it saw is kept in the gyro frame -- the seek's own frame: gyro heading
and its position (scan-matched with seek_lidar_odometry) -- and every cycle the
hazards near the rover are handed back in the body frame, to be planned
around exactly like LiDAR returns.

A hazard is handed back only once it has been seen in ``confirm`` different
camera frames (counting the neighbouring cells, so a foot that moves a cell
between frames still counts): a rock approached from 1.5 m is seen in many
frames, a one-off false detection in one, and without this it would block
the way for ``max_age`` seconds.

Pure Python, no ROS: unit-tested on its own.
"""
import math

import numpy as np


class HazardMemory:
    """Hazard points (x, y in the gyro frame, m) on a ``cell`` grid.

    One point per cell: a hazard seen again refreshes its cell rather than
    piling up. A cell not seen again for ``max_age`` seconds is dropped --
    dead reckoning drifts, and a stale hazard in the wrong place blocks the
    way as surely as a real one. ``confirm`` frames before a cell counts.
    """

    def __init__(self, cell=0.05, max_age=90.0, max_cells=6000, confirm=1, unconfirmed_age=None):
        self.cell = float(cell)
        self.max_age = float(max_age)
        self.max_cells = int(max_cells)
        self.confirm = int(confirm)
        # a cell not yet confirmed goes after this long unseen, whatever
        # max_age (a permanent map keeps only what was seen ``confirm`` times)
        self.unconfirmed_age = float(max_age if unconfirmed_age is None else unconfirmed_age)
        # (i, j) -> [x, y, last_seen, frames it was seen in (last 3), confirmed]
        self._cells = {}
        self._frame = 0

    def __len__(self):
        return len(self._cells)

    def clear(self):
        self._cells.clear()

    def replace_behind(self, groups, pose, depth=0.6, pad=0.12):
        """Drop remembered cells just BEHIND each new detection: farther ahead
        (body frame of ``pose``) and at the same side-to-side place -- the
        same thing seen before from farther, placed farther (grid2: a low rock
        read at 1.01 m, then 0.67 m, both 0.2-0.5 m to the left; the copy kept
        hemmed the rover in). ``groups``: point arrays (body frame) per
        detection; up to ``depth`` m behind, ``pad`` m wider each side."""
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        for pts in groups:
            pts = np.asarray(pts, dtype=float).reshape(-1, 2)
            if not len(pts):
                continue
            y0, y1 = pts[:, 1].min() - pad, pts[:, 1].max() + pad
            x0 = pts[:, 0].max() + pad
            for key, v in list(self._cells.items()):
                dx, dy = v[0] - x, v[1] - y
                bx, by = c * dx + s * dy, -s * dx + c * dy
                if y0 <= by <= y1 and x0 < bx <= x0 + depth:
                    del self._cells[key]

    def add(self, points, pose, now, view=None):
        """Store ``points`` (N x 2, body frame of ``pose``) seen at ``now``.

        ``pose`` is (x, y, yaw): where the rover was, in the gyro frame,
        when the frame was taken. ``view`` (half angle rad, near m, far m,
        body frame): where the camera reliably sees the ground -- a cell
        there that this frame does not show again for 3 frames in a row is
        gone (moved, or a false detection), not kept for max_age.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if view is not None:
            self._clear_view(points, pose, view)
        if points.size == 0:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * points[:, 0] - s * points[:, 1]
        wy = y + s * points[:, 0] + c * points[:, 1]
        self._frame += 1
        touched = set()
        for px, py in zip(wx, wy):
            key = (int(math.floor(px / self.cell)), int(math.floor(py / self.cell)))
            cell = self._cells.get(key)
            if cell is None:
                cell = self._cells[key] = [0.0, 0.0, 0.0, [], self.confirm <= 1]
            cell[0], cell[1], cell[2] = float(px), float(py), float(now)
            if self._frame not in cell[3]:
                cell[3] = (cell[3] + [self._frame])[-3:]
            touched.add(key)
        for i, j in touched:
            if self._cells[(i, j)][4]:
                continue
            around = [self._cells.get((i + di, j + dj))
                      for di in (-1, 0, 1) for dj in (-1, 0, 1)]
            around = [a for a in around if a is not None]
            if len({f for a in around for f in a[3]}) >= self.confirm:
                for a in around:                  # the same object, seen again
                    a[4] = True
        if len(self._cells) > self.max_cells:
            oldest = sorted(self._cells.items(), key=lambda kv: kv[1][2])
            for key, _ in oldest[:len(self._cells) - self.max_cells]:
                del self._cells[key]

    def _clear_view(self, points, pose, view, near_enough=0.15):
        half, near, far = view
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        seen = np.column_stack((x + c * points[:, 0] - s * points[:, 1],
                                y + s * points[:, 0] + c * points[:, 1]))
        for key, v in list(self._cells.items()):
            # within near_enough of a point of this frame: seen again (detections
            # jitter by several cm from frame to frame)
            if len(seen) and np.min(np.hypot(seen[:, 0] - v[0], seen[:, 1] - v[1])) <= near_enough:
                if len(v) > 5:
                    v[5] = 0
                continue
            dx, dy = v[0] - x, v[1] - y
            bx, by = c * dx + s * dy, -s * dx + c * dy
            if not (near <= bx <= far and abs(math.atan2(by, bx)) <= half):
                continue
            if len(v) == 5:
                v.append(0)                        # misses in a row
            v[5] += 1
            if v[5] >= 3:
                del self._cells[key]

    def forget_ahead(self, pose, half_angle, reach=2.0):
        """Drop the cells within ``half_angle`` of straight ahead and
        ``reach`` m: where the camera looks again. What is beside or behind
        stays -- forgetting it all when boxed in left a low rock behind the
        rover unknown, and it reversed into it (2026-12-09)."""
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        for key, v in list(self._cells.items()):
            dx, dy = v[0] - x, v[1] - y
            bx, by = c * dx + s * dy, -s * dx + c * dy
            if bx > 0 and math.hypot(bx, by) <= reach and abs(math.atan2(by, bx)) <= half_angle:
                del self._cells[key]

    def forget_old(self, now):
        stale = [k for k, v in self._cells.items()
                 if now - v[2] > (self.max_age if v[4] else self.unconfirmed_age)]
        for key in stale:
            del self._cells[key]

    def near(self, pose, radius=2.5):
        """The remembered hazards within ``radius`` of ``pose``, body frame."""
        world = np.array([v[:2] for v in self._cells.values() if v[4]]).reshape(-1, 2)
        if not len(world):
            return np.empty((0, 2))
        x, y, yaw = pose
        dx, dy = world[:, 0] - x, world[:, 1] - y
        keep = dx * dx + dy * dy <= radius * radius
        dx, dy = dx[keep], dy[keep]
        c, s = math.cos(yaw), math.sin(yaw)
        return np.column_stack((c * dx + s * dy, -s * dx + c * dy))

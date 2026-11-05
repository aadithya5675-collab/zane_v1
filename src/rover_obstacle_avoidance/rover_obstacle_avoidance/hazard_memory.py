"""Hazards the camera saw, remembered where they are (docs/CAMERA_HAZARDS.md).

The camera sees rocks and craters ahead of the rover but nothing close in
front of it (the bottom of its frame is ~0.7 m ahead) and nothing behind. A
crater seen at 2 m has left the frame long before the rover reaches it, so
what it saw is kept in the gyro frame -- the seek's own frame: gyro heading
and the position dead-reckoned from the commands -- and every cycle the
hazards near the rover are handed back in the body frame, to be planned
around exactly like LiDAR returns.

Pure Python, no ROS: unit-tested on its own.
"""
import math

import numpy as np


class HazardMemory:
    """Hazard points (x, y in the gyro frame, m) on a ``cell`` grid.

    One point per cell: a hazard seen again refreshes its cell rather than
    piling up. A cell not seen again for ``max_age`` seconds is dropped --
    dead reckoning drifts, and a stale hazard in the wrong place blocks the
    way as surely as a real one.
    """

    def __init__(self, cell=0.05, max_age=90.0, max_cells=6000):
        self.cell = float(cell)
        self.max_age = float(max_age)
        self.max_cells = int(max_cells)
        self._cells = {}          # (i, j) -> [x, y, last_seen]

    def __len__(self):
        return len(self._cells)

    def clear(self):
        self._cells.clear()

    def add(self, points, pose, now):
        """Store ``points`` (N x 2, body frame of ``pose``) seen at ``now``.

        ``pose`` is (x, y, yaw): where the rover was, in the gyro frame,
        when the frame was taken.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if points.size == 0:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * points[:, 0] - s * points[:, 1]
        wy = y + s * points[:, 0] + c * points[:, 1]
        for px, py in zip(wx, wy):
            key = (int(math.floor(px / self.cell)), int(math.floor(py / self.cell)))
            self._cells[key] = [float(px), float(py), float(now)]
        if len(self._cells) > self.max_cells:
            oldest = sorted(self._cells.items(), key=lambda kv: kv[1][2])
            for key, _ in oldest[:len(self._cells) - self.max_cells]:
                del self._cells[key]

    def forget_old(self, now):
        stale = [k for k, v in self._cells.items() if now - v[2] > self.max_age]
        for key in stale:
            del self._cells[key]

    def near(self, pose, radius=2.5):
        """The remembered hazards within ``radius`` of ``pose``, body frame."""
        if not self._cells:
            return np.empty((0, 2))
        x, y, yaw = pose
        world = np.array([v[:2] for v in self._cells.values()])
        dx, dy = world[:, 0] - x, world[:, 1] - y
        keep = dx * dx + dy * dy <= radius * radius
        dx, dy = dx[keep], dy[keep]
        c, s = math.cos(yaw), math.sin(yaw)
        return np.column_stack((c * dx + s * dy, -s * dx + c * dy))

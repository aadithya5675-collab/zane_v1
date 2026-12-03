"""Footprint geometry for a rectangular rover with a centre-mounted LiDAR.

Pure and hardware-free, like :mod:`motor_duty`, so every claim the planner
makes about whether the rover fits somewhere can be tested on a laptop.

The rover is a rectangle, not a circle, and on this machine the difference
matters: it is 55 cm long and 50 cm wide, so the inscribed radius is 0.25 m
but the circumscribed radius is 0.372 m. Treating it as a 0.372 m disc would
refuse gaps it can drive straight through; treating it as a 0.25 m disc would
drive its corners into the door frame while turning. Every check here works on
the oriented rectangle so both mistakes are avoided.

Because the LiDAR sits at the exact centre of the body, the sensor origin is
the footprint centre and no lever-arm translation is needed -- only the yaw
offset between the laser's zero and the rover's forward axis.
"""
import math

import numpy as np


class Footprint:
    """An axis-aligned-at-zero-yaw rectangle centred on the sensor origin.

    ``length`` runs along +x (forward), ``width`` along +y (left), following
    REP-103. ``margin`` is the safety skin added on every side; it is kept
    separate from the true dimensions so logs can say how much of a refusal
    was the rover and how much was the margin.
    """

    def __init__(self, length=0.55, width=0.50, margin=0.06, front_extra=0.0,
                 rear_extra=0.0):
        """``front_extra`` is anything sticking out ahead of the body -- the
        bucket, 4.5 cm on this rover -- so the rectangle runs from
        ``-length/2`` behind the LiDAR to ``length/2 + front_extra`` ahead.
        ``rear_extra`` the same behind: the 2026-11-27 chassis has the LiDAR
        20 cm from the front and 39 cm from the back.
        """
        if length <= 0.0 or width <= 0.0:
            raise ValueError('footprint dimensions must be positive')
        if margin < 0.0 or front_extra < 0.0 or rear_extra < 0.0:
            raise ValueError('margin, front_extra and rear_extra must not be negative')
        self.length = float(length)
        self.width = float(width)
        self.margin = float(margin)
        self.front_extra = float(front_extra)
        self.rear_extra = float(rear_extra)

    @property
    def front(self):
        """Distance from the LiDAR to the front edge, bucket included."""
        return self.length / 2.0 + self.front_extra

    @property
    def rear(self):
        """Distance from the LiDAR to the rear edge."""
        return self.length / 2.0 + self.rear_extra

    def _x_extents(self, inflated):
        pad = self.margin if inflated else 0.0
        return -(self.rear + pad), self.front + pad

    @property
    def half_length(self):
        """Half the body length, excluding the safety margin."""
        return self.length / 2.0

    @property
    def half_width(self):
        """Half the body width, excluding the safety margin."""
        return self.width / 2.0

    @property
    def inscribed_radius(self):
        """Largest disc that fits inside the body -- 0.25 m on this rover."""
        return min(self.half_length, self.half_width)

    @property
    def circumscribed_radius(self):
        """Smallest disc about the LiDAR containing the body; what a
        spin-in-place sweeps. The bucket corners are the furthest out."""
        return math.hypot(max(self.front, self.rear), self.half_width)

    @property
    def rotation_radius(self):
        """Clearance needed to turn on the spot, margin included.

        A pivot about the centre sweeps the circumscribed circle, so anything
        inside this radius will be struck by a corner even though the rover
        never translates.
        """
        return self.circumscribed_radius + self.margin

    def corners(self, pose=(0.0, 0.0, 0.0), inflated=True):
        """Return the four corners in world coordinates for ``pose``.

        Used for diagnostics and tests rather than the hot path, which works
        the other way round and brings the points into the body frame.
        """
        x_min, x_max = self._x_extents(inflated)
        hw = self.half_width + (self.margin if inflated else 0.0)
        x, y, yaw = pose
        cos_t, sin_t = math.cos(yaw), math.sin(yaw)
        out = []
        for lx, ly in ((x_max, hw), (x_max, -hw), (x_min, -hw), (x_min, hw)):
            out.append((x + lx * cos_t - ly * sin_t,
                        y + lx * sin_t + ly * cos_t))
        return out

    def to_body(self, points, pose):
        """Express world ``points`` (N, 2) in the body frame of ``pose``."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        x, y, yaw = pose
        delta = points - np.array([x, y], dtype=float)
        cos_t, sin_t = math.cos(yaw), math.sin(yaw)
        local_x = delta[:, 0] * cos_t + delta[:, 1] * sin_t
        local_y = -delta[:, 0] * sin_t + delta[:, 1] * cos_t
        return local_x, local_y

    def clearances(self, points, pose=(0.0, 0.0, 0.0), inflated=False):
        """Distance from the rectangle's edge to each point; 0.0 when inside.

        This is the exact point-to-rectangle distance, so a point beside the
        rover is measured to the flank and a point off the corner is measured
        to the corner -- which is what makes gap decisions trustworthy for a
        body this far from circular.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if points.size == 0:
            return np.empty(0, dtype=float)
        x_min, x_max = self._x_extents(inflated)
        hw = self.half_width + (self.margin if inflated else 0.0)
        local_x, local_y = self.to_body(points, pose)
        over_x = np.maximum(np.maximum(local_x - x_max, x_min - local_x), 0.0)
        over_y = np.maximum(np.abs(local_y) - hw, 0.0)
        return np.hypot(over_x, over_y)

    def min_clearance(self, points, pose=(0.0, 0.0, 0.0), inflated=False):
        """Measure the smallest clearance over ``points``; ``inf`` if none."""
        dists = self.clearances(points, pose, inflated)
        return float(dists.min()) if dists.size else float('inf')

    def collides(self, points, pose=(0.0, 0.0, 0.0)):
        """Report whether any point lies inside the inflated rectangle."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if points.size == 0:
            return False
        local_x, local_y = self.to_body(points, pose)
        x_min, x_max = self._x_extents(True)
        inside = ((local_x <= x_max) & (local_x >= x_min)
                  & (np.abs(local_y) <= self.half_width + self.margin))
        return bool(inside.any())

    def contains(self, points, inflated=False):
        """Mask of points inside the body at the identity pose.

        Used to drop the rover's own structure out of a scan. A centre-mounted
        LiDAR can see mounting posts, cable looms and battery corners, and a
        return from the rover's own body would otherwise read as an obstacle
        permanently welded to the rover, leaving the planner convinced it is
        boxed in wherever it stands.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if points.size == 0:
            return np.zeros(0, dtype=bool)
        x_min, x_max = self._x_extents(inflated)
        hw = self.half_width + (self.margin if inflated else 0.0)
        return ((points[:, 0] <= x_max) & (points[:, 0] >= x_min)
                & (np.abs(points[:, 1]) <= hw))


def rollout(linear, angular, horizon, dt, start=(0.0, 0.0, 0.0)):
    """Integrate a constant-twist unicycle trajectory.

    Returns an (M, 3) array of ``(x, y, yaw)`` poses, the first being
    ``start``. A differential rover holding a fixed ``(v, w)`` traces an arc
    of radius ``v / w``, and sampling that arc is what lets the planner ask
    "does the whole body clear this doorway all the way through?" instead of
    only checking the pose it is in now.
    """
    if dt <= 0.0:
        raise ValueError('dt must be positive')
    if horizon <= 0.0:
        raise ValueError('horizon must be positive')
    steps = int(math.ceil(horizon / dt))
    poses = np.empty((steps + 1, 3), dtype=float)
    x, y, yaw = start
    poses[0] = (x, y, yaw)
    for index in range(1, steps + 1):
        if abs(angular) < 1e-9:
            x += linear * math.cos(yaw) * dt
            y += linear * math.sin(yaw) * dt
        else:
            # Exact arc integration. Euler steps drift badly at the angular
            # rates used for pivots, and a drifting prediction would clear a
            # doorway on paper that the rover then clips.
            next_yaw = yaw + angular * dt
            radius = linear / angular
            x += radius * (math.sin(next_yaw) - math.sin(yaw))
            y -= radius * (math.cos(next_yaw) - math.cos(yaw))
            yaw = next_yaw
        poses[index] = (x, y, normalise_angle(yaw))
    return poses


def normalise_angle(angle):
    """Wrap an angle into ``(-pi, pi]``."""
    wrapped = math.fmod(angle + math.pi, 2.0 * math.pi)
    if wrapped <= 0.0:
        wrapped += 2.0 * math.pi
    return wrapped - math.pi


def angular_difference(target, source):
    """Shortest signed angle from ``source`` to ``target``."""
    return normalise_angle(target - source)

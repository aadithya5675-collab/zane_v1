"""Discard the arena walls from the scan, because the rules forbid using them.

THE RULE, which is a disqualification rule and not a style note:

  "The walls shall not be used for the purposes of mapping autonomous
   navigation and collision avoidance (there are no walls on off-world
   locations)."
  "Teams shall not use the walls of the construction arena for sensing by
   the robot to achieve autonomy."
  "Failure to divulge the method of autonomy sensing shall result in
   disqualification from the competition."

The planner as written treats every LiDAR return as an obstacle. In a 9 x 5 m
arena the walls are most of every scan, and the free-space measurement that
chooses which way to drive is bounded by them. That is using the walls, and
answering a judge honestly would mean saying so.

THE FIX. Once the rover knows where it is, it knows where the walls are
without sensing them, so returns lying on the arena boundary can be
identified and thrown away before the planner ever sees them. What reaches
the planner is boulders, craters and nothing else. The judge's question then
has a clean answer: the walls are detected, labelled, and deliberately
discarded, and the rover navigates by fiducials placed in the starting zone
plus its own inertial sense of heading.

THE DANGER, and it is the real one: a boulder sitting against a wall must not
be discarded with it. The filter is therefore deliberately asymmetric -- it
is generous about what counts as wall only in the direction that keeps
obstacles, and any point further inside the arena than the tolerance is kept
whatever else is true. Losing a wall costs nothing; losing a rock costs a
collision.

Pose uncertainty is handled explicitly rather than hoped about. The tolerance
grows with how long it has been since the last marker fix, because a filter
using a pose that is 40 cm out will either keep the walls or eat the rocks.

Pure numpy, no ROS.
"""
import math

import numpy as np


class Arena:
    """The competition arena as a rectangle in the arena frame.

    ARENA FRAME -- the one convention, shared with sim/arena.py, planning.py
    and autonomy.py: origin at a corner, x along the 9 m length from 0 to 9,
    y across the 5 m width from 0 to 5, z up. See CHANGES.md.

    An earlier version centred y on zero (-2.5 to 2.5). That frame is still
    available as :meth:`centred` for code and tests written in it, but the
    two must never be mixed: a pose in one and an arena in the other is
    2.5 m wrong, and the filter would quietly discard half the field.
    """

    def __init__(self, length=9.0, width=5.0, x_origin=0.0, y_origin=0.0):
        """Describe the rectangle the rover must stay inside."""
        self.length = float(length)
        self.width = float(width)
        self.x_min = float(x_origin)
        self.x_max = float(x_origin) + self.length
        self.y_min = float(y_origin)
        self.y_max = float(y_origin) + self.width

    @classmethod
    def centred(cls, length=9.0, width=5.0):
        """The legacy frame, with y running from -width/2 to +width/2."""
        return cls(length, width, 0.0, -width / 2.0)

    def distance_to_boundary(self, x, y):
        """Signed distance to the nearest wall; positive means inside.

        Points outside the rectangle come back negative, which is how a
        return beyond the wall -- a reflection, or a pose that is simply
        wrong -- is recognised.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return np.minimum(
            np.minimum(x - self.x_min, self.x_max - x),
            np.minimum(y - self.y_min, self.y_max - y))


class WallFilter:
    """Split a scan into real obstacles and arena structure.

    Nothing here estimates the pose; it is handed one. That separation is
    deliberate, because the filter is only ever as good as the localization
    behind it and hiding that behind a convenient default would be the
    easiest way to ship a rover that quietly eats its own obstacles.
    """

    def __init__(self, arena, base_tolerance=0.15, uncertainty_gain=0.05,
                 max_tolerance=0.60, fit_walls=True, line_tolerance=0.06,
                 min_fit_points=8):
        """Configure how close to a wall a return must be to count as wall.

        ``base_tolerance`` covers scanner noise and the wall not being
        perfectly straight. ``uncertainty_gain`` adds to it per metre driven
        since the last marker fix, so a stale pose widens the band rather
        than silently mis-labelling. ``max_tolerance`` caps that growth: past
        it the pose is too poor to filter safely at all, and the filter says
        so instead of guessing.
        """
        self.arena = arena
        self.base_tolerance = float(base_tolerance)
        self.uncertainty_gain = float(uncertainty_gain)
        self.max_tolerance = float(max_tolerance)
        # Fit each wall from its own returns, and call wall only what lies on
        # that line (within line_tolerance) or beyond it. Without this,
        # everything inside the band was wall, and the band grows to 60 cm
        # on a stale pose -- so a rock 30 cm from the wall was discarded.
        # Pose error shifts and tilts a whole wall together, which a line
        # fit absorbs; a rock stands proud of the line and is kept.
        self.fit_walls = bool(fit_walls)
        self.line_tolerance = float(line_tolerance)
        self.min_fit_points = int(min_fit_points)

    def tolerance_for(self, since_fix):
        """Wall band width given how stale the pose is."""
        return min(self.max_tolerance,
                   self.base_tolerance
                   + self.uncertainty_gain * max(0.0, float(since_fix)))

    def split(self, points, pose, since_fix=0.0):
        """Separate body-frame scan points into obstacles and wall.

        ``points`` is an (N, 2) array in the ROBOT frame -- what the planner
        normally consumes -- and ``pose`` is ``(x, y, yaw)`` in the arena
        frame. Returns ``(obstacles, wall)``, both in the robot frame, so the
        result drops straight into the existing planner.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if not len(points):
            empty = np.empty((0, 2), dtype=float)
            return empty, empty

        x, y, yaw = pose
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        world_x = x + cos_y * points[:, 0] - sin_y * points[:, 1]
        world_y = y + sin_y * points[:, 0] + cos_y * points[:, 1]

        inside = self.arena.distance_to_boundary(world_x, world_y)
        tolerance = self.tolerance_for(since_fix)
        # Wall: on the boundary, or beyond it. Anything further inside than
        # the tolerance is an obstacle, whatever else is true of it.
        is_wall = inside <= tolerance
        if self.fit_walls and is_wall.any():
            is_wall = self._refine(world_x, world_y, inside, is_wall)
        return points[~is_wall], points[is_wall]

    def _refine(self, world_x, world_y, inside, in_band):
        """Narrow the band to the line each wall's returns actually trace."""
        arena = self.arena
        # Distance inward from each wall, and the coordinate along it.
        sides = ((world_y - arena.y_min, world_x),
                 (arena.y_max - world_y, world_x),
                 (world_x - arena.x_min, world_y),
                 (arena.x_max - world_x, world_y))
        nearest = np.argmin(np.column_stack([d for d, _ in sides]), axis=1)
        is_wall = in_band & (inside < 0.0)     # beyond the wall: always wall
        for side, (offset, along) in enumerate(sides):
            band = in_band & (nearest == side) & (inside >= 0.0)
            line = None
            if band.sum() >= self.min_fit_points:
                line = self._fit_line(along[band], offset[band])
            if line is None:
                # Too little of this wall in view to fit -- so there is
                # little wall to leak. Only the base band counts: the
                # widened one would eat a rock up to 60 cm from a wall the
                # sensor is not even seeing (glass, or out of view).
                is_wall |= band & (offset <= self.base_tolerance)
                continue
            a, b = line
            residual = offset - (a + b * along)
            is_wall |= band & (residual <= self.line_tolerance)
        return is_wall

    def _fit_line(self, along, offset, rounds=3):
        """Robust ``offset = a + b * along``, seeded from the median."""
        a, b = float(np.median(offset)), 0.0
        for _ in range(rounds):
            keep = np.abs(offset - (a + b * along)) <= 2.0 * self.line_tolerance
            if keep.sum() < self.min_fit_points:
                return None
            if np.ptp(along[keep]) > 0.3:
                b, a = np.polyfit(along[keep], offset[keep], 1)
            else:
                a, b = float(np.median(offset[keep])), 0.0
        return float(a), float(b)

    def obstacles(self, points, pose, since_fix=0.0):
        """Just the obstacles, for feeding the planner."""
        return self.split(points, pose, since_fix)[0]

    def confident(self, since_fix):
        """Whether the pose is fresh enough to filter walls safely.

        When this is false the rover is navigating on a pose too stale to
        say where the walls are. The honest responses are to stop, or to
        keep the walls in as obstacles and accept that the run no longer
        qualifies for autonomy points -- but not to filter anyway.
        """
        return self.tolerance_for(since_fix) < self.max_tolerance

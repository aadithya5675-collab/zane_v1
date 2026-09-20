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

    x runs the 9 m length away from the starting zone, y across the 5 m
    width. The origin sits at the middle of the starting-zone edge, matching
    the marker map in test_cases/localization.
    """

    def __init__(self, length=9.0, width=5.0, x_origin=0.0):
        """Describe the rectangle the rover must stay inside."""
        self.length = float(length)
        self.width = float(width)
        self.x_min = float(x_origin)
        self.x_max = float(x_origin) + self.length
        self.y_min = -self.width / 2.0
        self.y_max = self.width / 2.0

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
                 max_tolerance=0.60):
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
        return points[~is_wall], points[is_wall]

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

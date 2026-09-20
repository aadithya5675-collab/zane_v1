"""Find craters and boulders with one LiDAR, by tilting it down.

THE PROBLEM. The competition arena has "at least three craters of varying
depth and up to 40-50 cm width" in the obstacle zone, and driving across one
costs 30 points -- or the run, if a 55 cm rover drops a wheel into a 50 cm
hole in sand. A horizontal planar LiDAR cannot see them at all. To a scanner
that looks straight ahead, a hole in the floor is simply floor.

THE IDEA. Tilt the LiDAR nose-down by a few degrees. The scanner sweeps a
*plane*, and a plane cut by the ground plane is a straight line, so a tilted
LiDAR draws a straight line across the sand at a fixed distance ahead of the
rover. Every beam then has a range it *should* return if the ground there is
flat. Shorter than that means something is sticking up. Longer than that, or
nothing at all, means the ground has fallen away.

    beam at scan angle phi, LiDAR at height h, tilted down by theta

        expected range  r(phi) = h / (sin(theta) * cos(phi))
        ground line at  x = h * cot(theta)        (constant, for every phi)
                        y = (h / sin(theta)) * tan(phi)

That x is constant is the pleasant part and worth checking against intuition:
the beams are coplanar, so where that plane meets the ground is a line, not a
curve. The rover gets a straight profile of the sand at a chosen lookahead.

WHAT IT COSTS. A tilted scanner no longer sees the whole room horizontally.
But only the beams near the nose dive into the ground: at phi near +/-90
degrees, cos(phi) goes to zero and the expected range goes to infinity, which
is to say those beams stay nearly horizontal and keep working as ordinary
obstacle detection to the sides and behind. A modest tilt buys ground sensing
ahead and gives up surprisingly little elsewhere.

MEASURED, not guessed. study_tilt.py sweeps this in simulation, and two
things came out of it that intuition got backwards:

1. A SHALLOW TILT MISSES SHALLOW CRATERS. A crater is a dish, not a step. A
   beam descending more gently than the dish's far wall rises grazes the far
   rim and comes back at nearly the range flat ground would have given. At
   7 degrees, craters 5 and 8 cm deep were missed completely. 10 degrees
   caught everything. Roughly, detection needs tan(tilt) > depth / radius.

2. MOUNTING HIGHER MAKES DETECTION WORSE, not better. Sensitivity is
   dr/r = d/h, so raising the LiDAR shrinks the very signal being measured.
   At 0.45 m nothing was detected at any tilt with the default tolerance.
   Height buys lookahead and spends sensitivity, and the two have to be
   traded deliberately.

Two configurations work. The defaults here are the first, because it needs
no mechanical change beyond a wedge under the existing mount:

    A  h = 0.15 m, tilt 10 deg, far_tolerance 0.15  ->  0.85 m lookahead
    B  h = 0.35 m, tilt 15 deg, far_tolerance 0.08  ->  1.31 m lookahead

Both detected 5 cm craters with no false alarms over 2 cm of simulated sand
roughness. B gives half a metre more warning, which is what buys driving
speed, at the cost of a raised mount and a tolerance nearer the noise.

THE ONE THING SIMULATION CANNOT SETTLE is what tilled sand actually looks
like to this scanner. far_tolerance is the parameter that decides between
seeing every hole and chasing every hump, and it should be set from a real
capture over flat sand -- which is what capture_on_pi.py is for -- rather
than from the number above.

NOT ROS. Pure geometry and numpy so it can be tested without a rover.
"""
import math

import numpy as np


class TiltedLidar:
    """Classify a tilted scan into flat ground, boulders and craters."""

    def __init__(self, height=0.15, tilt_deg=10.0, forward_arc_deg=75.0,
                 near_tolerance=0.12, far_tolerance=0.15,
                 min_crater_range=0.25, max_ground_range=3.0):
        """Describe the mounting and how fussy the classification should be.

        ``height`` is the LiDAR's height above the sand and ``tilt_deg`` how
        far its nose is pitched down. Both have to be measured, not guessed:
        the expected-range curve is built from them, and an error in either
        biases every reading in the same direction.

        ``forward_arc_deg`` bounds the beams treated as ground-sensing. Past
        it the beams are too near horizontal for the expected range to mean
        anything, and they are handed back as ordinary obstacles instead.

        ``near_tolerance`` and ``far_tolerance`` are the fractions of the
        expected range a return may differ by and still count as flat. They
        are deliberately separate: sand humps and scanner noise make returns
        slightly short all the time, while a long return is a real hole.
        """
        if not 0.5 <= tilt_deg <= 45.0:
            raise ValueError('tilt_deg outside anything sensible (0.5..45)')
        if height <= 0.0:
            raise ValueError('height must be positive')
        self.height = float(height)
        self.tilt = math.radians(float(tilt_deg))
        self.forward_arc = math.radians(float(forward_arc_deg))
        self.near_tolerance = float(near_tolerance)
        self.far_tolerance = float(far_tolerance)
        self.min_crater_range = float(min_crater_range)
        self.max_ground_range = float(max_ground_range)

    @property
    def lookahead(self):
        """Distance ahead at which the scan plane meets flat ground."""
        return self.height / math.tan(self.tilt)

    def expected_range(self, angles):
        """Range each beam returns if the ground under it is flat.

        Beams outside the forward arc, or pointing at or above the horizon,
        come back as ``inf`` -- they never reach the ground.
        """
        angles = np.asarray(angles, dtype=float)
        cos_phi = np.cos(angles)
        with np.errstate(divide='ignore', invalid='ignore'):
            expected = self.height / (math.sin(self.tilt) * cos_phi)
        usable = (np.abs(angles) <= self.forward_arc) & (cos_phi > 1e-6)
        return np.where(usable & (expected > 0.0), expected, np.inf)

    def ground_point(self, angles):
        """Where on the sand each beam lands, in the body frame (x, y).

        x is the same for every beam, which is what makes this a line scan.
        """
        angles = np.asarray(angles, dtype=float)
        x = np.full(angles.shape, self.lookahead)
        y = (self.height / math.sin(self.tilt)) * np.tan(angles)
        return np.column_stack((x, y))

    def classify(self, ranges, angles):
        """Sort one scan into ground, boulders, craters and plain obstacles.

        Returns a dict of (N, 2) body-frame point arrays:

          ``flat``     ground that came back where it should have
          ``boulder``  returns short of the ground: something standing up
          ``crater``   returns long, or missing entirely: ground fallen away
          ``lateral``  beams outside the forward arc, treated as before

        A crater has no return to take a position from -- that is the whole
        point of it -- so its position is taken as where the ground *would*
        have been, which is exactly the patch the rover must not drive onto.
        """
        ranges = np.asarray(ranges, dtype=float)
        angles = np.asarray(angles, dtype=float)
        if ranges.shape != angles.shape:
            raise ValueError('ranges and angles must be the same length')

        expected = self.expected_range(angles)
        ground_beam = np.isfinite(expected) & (expected <= self.max_ground_range)
        valid = np.isfinite(ranges) & (ranges > 0.02)

        # Sideways and rearward beams keep their old meaning entirely.
        lateral_mask = (~ground_beam) & valid
        lateral = np.column_stack((
            ranges[lateral_mask] * np.cos(angles[lateral_mask]),
            ranges[lateral_mask] * np.sin(angles[lateral_mask])))

        short = ground_beam & valid & (
            ranges < expected * (1.0 - self.near_tolerance))
        long_return = ground_beam & valid & (
            ranges > expected * (1.0 + self.far_tolerance))
        # A beam into a deep enough hole never comes back. Absence of a
        # return where the ground should have answered is itself the reading.
        missing = ground_beam & (~valid)

        crater_mask = long_return | missing
        # Very near returns are the rover's own structure, not a boulder.
        boulder_mask = short & (ranges > self.min_crater_range)

        boulder = np.column_stack((
            ranges[boulder_mask] * np.cos(angles[boulder_mask]),
            ranges[boulder_mask] * np.sin(angles[boulder_mask])))
        crater = self.ground_point(angles[crater_mask])
        flat_mask = ground_beam & valid & (~short) & (~long_return)
        flat = self.ground_point(angles[flat_mask])

        return {'flat': flat, 'boulder': boulder, 'crater': crater,
                'lateral': lateral}

    def obstacles(self, ranges, angles):
        """Everything the planner must not drive into, as one point array.

        Craters and boulders are the same thing to a planner: ground the body
        may not occupy. Handing them over together means the existing
        footprint sweep handles holes with no changes at all, which is the
        reason for doing the classification here rather than inside it.
        """
        parts = self.classify(ranges, angles)
        stack = [parts['boulder'], parts['crater'], parts['lateral']]
        stack = [p for p in stack if len(p)]
        if not stack:
            return np.empty((0, 2), dtype=float)
        return np.vstack(stack)


class GroundMemory:
    """Remember ground the rover has already judged unsafe.

    A tilted LiDAR reads one line across the sand, so a crater seen at 1.2 m
    leaves the scan entirely once the rover is close to it -- and the moment
    it does, a planner with no memory drives happily into it. The line has to
    be carried forward as the rover moves.

    This is deliberately not a map. It is a short-lived list of bad patches in
    the body frame, pushed backwards as the rover advances and rotated as it
    turns, and forgotten after a few seconds. No SLAM, no loop closure, no
    global frame -- just enough persistence to cover the gap between seeing a
    hole and having driven past it.

    The motion comes from the commanded distance and the measured IMU
    heading, so its error is wheel slip only, over the couple of metres and
    couple of seconds a point survives.
    """

    def __init__(self, lifetime=6.0, max_range=4.0, merge_radius=0.08,
                 capacity=1200):
        """Configure how long and how far a remembered patch stays."""
        self.lifetime = float(lifetime)
        self.max_range = float(max_range)
        self.merge_radius = float(merge_radius)
        self.capacity = int(capacity)
        self._points = np.empty((0, 2), dtype=float)
        self._ages = np.empty((0,), dtype=float)

    @property
    def points(self):
        """Remembered unsafe ground, in the current body frame."""
        return self._points.copy()

    def advance(self, distance, delta_yaw, dt):
        """Move remembered points to account for the rover having moved.

        The rover going forward by ``distance`` moves every remembered point
        backwards by the same amount in the body frame, and turning left by
        ``delta_yaw`` rotates them right.
        """
        self._ages = self._ages + float(dt)
        if len(self._points):
            cos_t = math.cos(-delta_yaw)
            sin_t = math.sin(-delta_yaw)
            rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
            moved = self._points @ rotation.T
            moved[:, 0] -= float(distance)
            self._points = moved
        self._expire()

    def add(self, points):
        """Remember new unsafe ground, without piling duplicates up."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if not len(points):
            return
        for point in points:
            if len(self._points):
                near = np.hypot(self._points[:, 0] - point[0],
                                self._points[:, 1] - point[1])
                if np.min(near) < self.merge_radius:
                    # Already known. Refresh it rather than adding another.
                    self._ages[int(np.argmin(near))] = 0.0
                    continue
            self._points = np.vstack((self._points, point[None, :]))
            self._ages = np.append(self._ages, 0.0)
        self._expire()

    def _expire(self):
        """Drop points that are too old, too far, or simply too many."""
        if not len(self._points):
            return
        keep = self._ages <= self.lifetime
        keep &= np.hypot(self._points[:, 0], self._points[:, 1]) <= self.max_range
        self._points = self._points[keep]
        self._ages = self._ages[keep]
        if len(self._points) > self.capacity:
            newest = np.argsort(self._ages)[:self.capacity]
            self._points = self._points[newest]
            self._ages = self._ages[newest]

    def clear(self):
        """Forget everything, for a fresh run."""
        self._points = np.empty((0, 2), dtype=float)
        self._ages = np.empty((0,), dtype=float)

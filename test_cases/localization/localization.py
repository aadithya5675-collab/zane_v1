"""Know where the rover is, using only what the rules allow.

WHAT THE RULES ALLOW, AND WHAT THEY DO NOT:

  * GPS and compasses (including IMU-enabled GPS) are banned outright.
  * IMUs are allowed, but the team must show the magnetometer is unused.
    The MPU6050 does not contain one, which is the shortest possible answer.
  * ArUco / AprilTag fiducials are allowed, but only in the starting zone,
    plus one on the wall attached to it. Up to 5 markers, or 2 beacons and
    3 markers. Each at most 25 x 25 cm and below 60 cm height.
  * The arena walls may NOT be used for navigation or collision avoidance.

The consequence is the thing to design around: **every marker is behind the
rover once it sets off**. There is no fiducial near the excavation zone and
none near the berm. The rules even describe the intended sequence -- drive
under remote control within the starting zone to "lock in" the localization
solution, then go hands-free.

So the architecture is forced:

  1. In the starting zone, see several markers and fix an arena-frame pose.
  2. Driving out, correct whenever markers are still in view. A camera
     pointing BACKWARDS keeps them in view far longer than a forward one,
     and it is the single cheapest accuracy win available here.
  3. Deep in the arena, dead-reckon on IMU heading plus wheel odometry, and
     accept the growing error.

Heading is the part that matters. A position error of 20 cm after 9 m is
survivable; a heading error of 10 degrees is 1.6 m of cross-track by the far
wall. The gyro is good at heading and the markers pin it absolutely whenever
two or more are in view, which is why pose_from_markers solves for yaw as
well as position rather than trusting the IMU for it.

Pure numpy -- no OpenCV and no ROS, so the maths can be tested on a laptop.
Detection lives in detect_markers.py, which is the only part needing a camera.
"""
import math

import numpy as np


def normalise(angle):
    """Wrap an angle into [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


class MarkerMap:
    """Where each fiducial is in the arena frame.

    Arena frame: x along the 9 m axis away from the starting zone, y across
    the 5 m axis (left positive looking down +x), origin at the middle of the
    starting-zone edge. Any consistent choice works; this one makes "drive
    up the arena" mean "increase x".
    """

    def __init__(self, positions=None):
        """Build a map from ``{marker_id: (x, y)}``."""
        self.positions = {}
        for marker_id, xy in (positions or {}).items():
            self.add(marker_id, xy[0], xy[1])

    def add(self, marker_id, x, y):
        """Record one marker's surveyed arena position."""
        self.positions[int(marker_id)] = (float(x), float(y))
        return self

    def __contains__(self, marker_id):
        return int(marker_id) in self.positions

    def __len__(self):
        return len(self.positions)

    def get(self, marker_id):
        """Return one marker's arena position, or None if it is not ours.

        Unknown ids are not an error. A stray tag in the hall, or another
        team's marker, must be ignored rather than believed.
        """
        return self.positions.get(int(marker_id))

    def spread(self):
        """Largest distance between any two markers.

        A tight cluster of markers gives a poor yaw estimate for the same
        reason a short baseline gives poor stereo: the angles barely differ.
        Worth checking when placing them in the 10 minute setup window.
        """
        if len(self.positions) < 2:
            return 0.0
        points = np.array(list(self.positions.values()), dtype=float)
        best = 0.0
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                best = max(best, float(np.hypot(*(points[i] - points[j]))))
        return best


def position_from_markers(observations, marker_map, yaw):
    """Robot position in the arena, given a known heading.

    ``observations`` is ``{marker_id: (x, y)}`` giving where each marker sits
    in the ROBOT's frame -- what solvePnP hands back. With the heading known,
    a single marker fixes the position:

        marker_arena = robot_arena + R(yaw) . marker_robot

    Several markers are averaged, which is worth doing: the bearing to a
    marker is measured far better than the range to it, so averaging several
    trades a poorly-known radial error for a well-known tangential one.
    """
    fixes = []
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    for marker_id, (mx, my) in observations.items():
        known = marker_map.get(marker_id)
        if known is None:
            continue
        # Rotate the robot-frame observation into the arena frame.
        world_dx = cos_y * mx - sin_y * my
        world_dy = sin_y * mx + cos_y * my
        fixes.append((known[0] - world_dx, known[1] - world_dy))
    if not fixes:
        return None
    return tuple(np.mean(np.array(fixes, dtype=float), axis=0))


def pose_from_markers(observations, marker_map):
    """Full pose -- position and heading -- from two or more markers.

    This is the one that fixes heading absolutely, and heading is what
    matters: 10 degrees of yaw error is 1.6 m of cross-track by the far end
    of a 9 m arena, while 20 cm of position error is nothing.

    Solved as planar Procrustes. The robot-frame and arena-frame point sets
    are the same rigid constellation seen from two frames, so the rotation
    between them is the one that best aligns the two sets about their
    centroids, and it has a closed form -- no iteration, no initial guess,
    nothing to fail to converge.

    Returns ``(x, y, yaw)``, or None if fewer than two known markers are in
    view or they are too close together to give a usable baseline.
    """
    robot_points, arena_points = [], []
    for marker_id, (mx, my) in observations.items():
        known = marker_map.get(marker_id)
        if known is None:
            continue
        robot_points.append((mx, my))
        arena_points.append(known)
    if len(robot_points) < 2:
        return None

    robot = np.array(robot_points, dtype=float)
    arena = np.array(arena_points, dtype=float)
    robot_centre = robot.mean(axis=0)
    arena_centre = arena.mean(axis=0)
    r = robot - robot_centre
    a = arena - arena_centre

    # Degenerate constellation: every marker in nearly the same place.
    if float(np.max(np.hypot(r[:, 0], r[:, 1]))) < 0.05:
        return None

    # The planar rotation aligning r onto a, straight from the cross and dot
    # products summed over the pairs.
    cross = float(np.sum(r[:, 0] * a[:, 1] - r[:, 1] * a[:, 0]))
    dot = float(np.sum(r[:, 0] * a[:, 0] + r[:, 1] * a[:, 1]))
    if abs(cross) < 1e-12 and abs(dot) < 1e-12:
        return None
    yaw = math.atan2(cross, dot)

    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    rotated = np.column_stack((
        cos_y * robot[:, 0] - sin_y * robot[:, 1],
        sin_y * robot[:, 0] + cos_y * robot[:, 1]))
    position = (arena - rotated).mean(axis=0)
    return float(position[0]), float(position[1]), normalise(yaw)


class PoseTracker:
    """Arena pose from dead reckoning, corrected whenever markers are seen.

    Dead reckoning alone will not survive 9 m of tilled sand -- wheels slip,
    and the slip is not symmetric, so it shows up as heading error more than
    distance error. The gyro removes most of that, because heading is exactly
    what a gyro is good at. What the gyro cannot do is tell the rover it has
    been pushed sideways, and it drifts slowly regardless, so marker fixes
    are folded in whenever they are available.

    Corrections are blended rather than applied outright. A marker fix at 6 m
    range is noisy, and snapping the pose to each one makes the rover twitch;
    a gain also means one bad detection cannot throw the estimate across the
    arena.
    """

    def __init__(self, marker_map, position_gain=0.35, yaw_gain=0.25,
                 max_jump=1.5):
        """Configure the fusion.

        ``max_jump`` rejects any fix further than this from the current
        estimate, which is the guard against a misread tag id. A genuine fix
        should never disagree with dead reckoning by more than a metre or so
        over the few seconds between sightings.
        """
        self.map = marker_map
        self.position_gain = float(position_gain)
        self.yaw_gain = float(yaw_gain)
        self.max_jump = float(max_jump)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.locked = False
        self.fixes = 0
        self.rejected = 0
        #: Metres travelled since the last accepted marker fix -- the honest
        #: measure of how much the estimate should be trusted.
        self.since_fix = 0.0

    def set_pose(self, x, y, yaw):
        """Declare the pose outright, for the initial lock in the start zone."""
        self.x, self.y, self.yaw = float(x), float(y), normalise(yaw)
        self.locked = True
        self.since_fix = 0.0

    def predict(self, distance, delta_yaw):
        """Advance the estimate by measured motion.

        ``distance`` is metres travelled since the last call, from wheel
        odometry; ``delta_yaw`` is the heading change measured by the gyro.
        Integrated over the half-step heading, which matters once the rover
        is turning and driving at the same time.
        """
        half = self.yaw + 0.5 * float(delta_yaw)
        self.x += float(distance) * math.cos(half)
        self.y += float(distance) * math.sin(half)
        self.yaw = normalise(self.yaw + float(delta_yaw))
        self.since_fix += abs(float(distance))

    def update(self, observations):
        """Fold in a marker sighting. Returns True if it was accepted."""
        if not observations:
            return False

        full = pose_from_markers(observations, self.map)
        if full is not None:
            fix_x, fix_y, fix_yaw = full
        else:
            position = position_from_markers(observations, self.map, self.yaw)
            if position is None:
                return False
            fix_x, fix_y = position
            fix_yaw = None

        if self.locked and math.hypot(fix_x - self.x,
                                      fix_y - self.y) > self.max_jump:
            # Almost certainly a misread id. Dead reckoning over a few
            # seconds does not go this wrong.
            self.rejected += 1
            return False

        if not self.locked:
            # The first fix is the truth; there is nothing to blend with.
            self.x, self.y = fix_x, fix_y
            if fix_yaw is not None:
                self.yaw = fix_yaw
            self.locked = True
        else:
            self.x += self.position_gain * (fix_x - self.x)
            self.y += self.position_gain * (fix_y - self.y)
            if fix_yaw is not None:
                error = normalise(fix_yaw - self.yaw)
                self.yaw = normalise(self.yaw + self.yaw_gain * error)
        self.fixes += 1
        self.since_fix = 0.0
        return True

    @property
    def pose(self):
        """Current best estimate as ``(x, y, yaw)``."""
        return self.x, self.y, self.yaw

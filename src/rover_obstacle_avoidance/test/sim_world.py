"""A 2-D room simulator, so the planner can be driven without a rover.

The rover is on a bench surrounded by clutter and cannot be driven to prove
anything, so this stands in for it: build a room out of wall segments, cast
rays from the rover's pose to synthesise a LaserScan, feed the result through
the real planner, move the rover by the twist it asks for, and repeat. The
planner under test is the production one -- nothing is stubbed -- so a run
that ends without a collision is evidence about the real code.

What this does and does not prove is worth being honest about. It proves the
geometry, the gap reasoning and the state machine are self-consistent and do
not drive the body through a wall. It cannot prove anything about wheel slip,
ESC deadband, scan latency or the LiDAR's real noise, all of which only a
floor test settles.
"""
import math

import numpy as np

from rover_obstacle_avoidance.rover_geometry import normalise_angle


def rectangle_room(x_min, y_min, x_max, y_max):
    """Build four walls enclosing a rectangle."""
    return [(x_min, y_min, x_max, y_min), (x_max, y_min, x_max, y_max),
            (x_max, y_max, x_min, y_max), (x_min, y_max, x_min, y_min)]


def box_obstacle(cx, cy, half_x, half_y):
    """Build a solid rectangular obstacle, as four walls."""
    return rectangle_room(cx - half_x, cy - half_y, cx + half_x, cy + half_y)


def cast_scan(pose, segments, beams=720, max_range=8.0, noise=0.0, rng=None):
    """Synthesise a LiDAR scan from ``pose`` against ``segments``.

    Returns ranges in beam order starting at the rover's own heading, matching
    a scan whose ``angle_min`` is ``-pi`` in the body frame. Beams that hit
    nothing come back as ``inf``, exactly as the real sensor reports them.
    """
    x, y, yaw = pose
    angles = np.linspace(-math.pi, math.pi, beams, endpoint=False) + yaw
    dir_x = np.cos(angles)
    dir_y = np.sin(angles)
    best = np.full(beams, np.inf)

    for x1, y1, x2, y2 in segments:
        seg_x = x2 - x1
        seg_y = y2 - y1
        # Solve  origin + t*dir = p1 + u*seg  for t >= 0 and u in [0, 1].
        denominator = dir_x * seg_y - dir_y * seg_x
        parallel = np.abs(denominator) < 1e-12
        safe = np.where(parallel, 1.0, denominator)
        delta_x = x1 - x
        delta_y = y1 - y
        t = (delta_x * seg_y - delta_y * seg_x) / safe
        u = (delta_x * dir_y - delta_y * dir_x) / safe
        hit = (~parallel) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
        best = np.where(hit & (t < best), t, best)

    best = np.where(best > max_range, np.inf, best)
    if noise > 0.0:
        rng = rng or np.random.default_rng(0)
        jitter = rng.normal(0.0, noise, beams)
        best = np.where(np.isfinite(best), best + jitter, best)
    return best, -math.pi, 2.0 * math.pi / beams


def scan_to_body_points(ranges, angle_min, angle_increment, max_range=8.0):
    """Convert a simulated scan straight into body-frame points."""
    values = np.asarray(ranges, dtype=float)
    angles = angle_min + np.arange(values.size) * angle_increment
    good = np.isfinite(values) & (values > 0.05) & (values < max_range)
    values = values[good]
    angles = angles[good]
    return np.column_stack((values * np.cos(angles), values * np.sin(angles)))


def body_collides(pose, segments, front=None, rear=None, width=None):
    """Report whether the true (un-inflated) body overlaps any segment.

    The body defaults to the planner's own measured geometry (PlannerConfig),
    so the simulator and the planner cannot disagree about the rover's size:
    they did once, after the rover was re-measured, and every pass the
    planner judged safe showed up here as a collision with the old body.
    """
    from rover_obstacle_avoidance.local_planner import PlannerConfig
    cfg = PlannerConfig()
    front = cfg.length / 2.0 + cfg.front_extra if front is None else front
    rear = cfg.length / 2.0 if rear is None else rear
    width = cfg.width if width is None else width
    x, y, yaw = pose
    half_w = width / 2.0
    cos_t, sin_t = math.cos(yaw), math.sin(yaw)
    for x1, y1, x2, y2 in segments:
        # Sample the segment finely and test each sample in the body frame.
        # Simple, and at these dimensions a 1 cm step cannot miss the body.
        steps = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.01))
        ts = np.linspace(0.0, 1.0, steps)
        px = x1 + (x2 - x1) * ts - x
        py = y1 + (y2 - y1) * ts - y
        local_x = px * cos_t + py * sin_t
        local_y = -px * sin_t + py * cos_t
        if np.any((local_x <= front) & (local_x >= -rear)
                  & (np.abs(local_y) <= half_w)):
            return True
    return False


class Run:
    """The record of one simulated run, for tests to assert against."""

    def __init__(self):
        self.poses = []
        self.decisions = []
        self.collided = False
        self.collision_pose = None

    @property
    def distance_travelled(self):
        """Return the total path length, in metres."""
        total = 0.0
        for before, after in zip(self.poses, self.poses[1:]):
            total += math.hypot(after[0] - before[0], after[1] - before[1])
        return total

    @property
    def net_displacement(self):
        """Return the straight-line distance from start to finish."""
        if len(self.poses) < 2:
            return 0.0
        return math.hypot(self.poses[-1][0] - self.poses[0][0],
                          self.poses[-1][1] - self.poses[0][1])

    @property
    def states(self):
        """Collect the set of planner states visited."""
        return {d.state for d in self.decisions}

    @property
    def actions(self):
        """Collect the actions commanded, in order."""
        return [d.action for d in self.decisions]

    def summary(self):
        """One-line description, used in assertion messages."""
        return (f'{len(self.poses)} steps, travelled '
                f'{self.distance_travelled:.2f}m, net '
                f'{self.net_displacement:.2f}m, states={sorted(self.states)}, '
                f'collided={self.collided}')


def drive(planner, segments, start=(0.0, 0.0, 0.0), steps=300, dt=0.1,
          beams=720, noise=0.0, max_range=8.0, stop_on_collision=True,
          use_imu=False, yaw_bias=0.0, yaw_noise=0.0):
    """Run the planner in the room and report what happened.

    ``use_imu`` feeds the rover's true heading back to the planner, standing
    in for the gyro. It is not a perfect sensor: ``yaw_bias`` (rad/s of
    uncorrected drift) and ``yaw_noise`` (rad, per reading) exist so a test
    can ask what happens when the heading is merely good rather than exact,
    which is the only kind of heading a gyro ever supplies.
    """
    run = Run()
    pose = tuple(float(v) for v in start)
    run.poses.append(pose)
    rng = np.random.default_rng(12345)
    measured_yaw = pose[2]
    elapsed = 0.0

    for _ in range(steps):
        ranges, angle_min, increment = cast_scan(
            pose, segments, beams=beams, max_range=max_range, noise=noise,
            rng=rng)
        points = scan_to_body_points(ranges, angle_min, increment, max_range)
        if use_imu:
            measured_yaw = normalise_angle(
                pose[2] + yaw_bias * elapsed
                + (rng.normal(0.0, yaw_noise) if yaw_noise > 0.0 else 0.0))
            decision = planner.plan(points, dt=dt, yaw=measured_yaw)
        else:
            decision = planner.plan(points, dt=dt)
        elapsed += dt
        run.decisions.append(decision)

        x, y, yaw = pose
        v, w = decision.linear, decision.angular
        if abs(w) < 1e-9:
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
        else:
            next_yaw = yaw + w * dt
            radius = v / w
            x += radius * (math.sin(next_yaw) - math.sin(yaw))
            y -= radius * (math.cos(next_yaw) - math.cos(yaw))
            yaw = next_yaw
        pose = (x, y, normalise_angle(yaw))
        run.poses.append(pose)

        if body_collides(pose, segments):
            run.collided = True
            run.collision_pose = pose
            if stop_on_collision:
                break
    return run

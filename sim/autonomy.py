"""Stage-1 autonomy: get from the starting zone to the excavation zone and
back to the berm, around rocks, on sand, without ever sensing a wall.

Everything the rover is allowed to know comes through its own sensors:

  LiDAR   rocks (and anything else standing up) -- never the glass walls
  Gyro    heading, z-rate only, exactly as imu_node integrates it
  Webcam  position fixes from the two ArUco markers
  ESC     what it was told to do, and a model of what that makes the wheels do

and nothing else -- the simulator's true pose is used only to score the run.

HOW IT HANGS TOGETHER

  local planner   the PRODUCTION LocalPlanner, unmodified, with the goal
                  bearing fed in as its preferred direction (see
                  test_cases/mission). It decides every motion, including the
                  closed-loop IMU turns.
  estimator       dead reckoning with no encoders: heading from the gyro,
                  speed from the ESC model (NOT the commanded Twist -- the
                  duty map makes those differ by up to 5x), corrected whenever
                  a marker is in view.
  virtual fence   the arena boundary, placed in the body frame from the
                  estimated pose and handed to the planner as obstacle
                  points. This is how the rover keeps off walls it cannot
                  see: from knowing where it is, not from sensing them.
  route planner   a grid map of every rock the LiDAR has seen, in arena
                  coordinates, and A* over it (planning.py). The local
                  planner steers for a point a metre along the route rather
                  than straight at the goal, which is what keeps it out of
                  pockets.
  recovery        if the estimate has not moved 0.2 m in 15 s, back straight
                  out (if the LiDAR says the way behind is clear) and
                  re-plan. On sand a skid-steer body can settle into a hollow
                  where it cannot pivot; reversing out is what frees it.
  mission         LOCALIZE -> TO_EXCAVATION -> EXCAVATE -> TO_DUMP -> DUMP,
                  twice (two full cycles is the 600-point autonomy tier).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), 'src', 'rover_obstacle_avoidance')
if PKG not in sys.path:
    sys.path.insert(0, PKG)

WALL_FILTER_DIR = os.path.join(os.path.dirname(HERE), 'test_cases',
                               'wall_filter')
if WALL_FILTER_DIR not in sys.path:
    sys.path.insert(0, WALL_FILTER_DIR)

from arena import LENGTH, WIDTH, Layout  # noqa: E402
from wall_filter import Arena as WallArena, WallFilter  # noqa: E402
from drive import Esc, load_params  # noqa: E402
from planning import ObstacleMap, lookahead, plan_route  # noqa: E402
from rover_obstacle_avoidance.local_planner import (LocalPlanner,  # noqa: E402
                                                    PlannerConfig)
from rover_obstacle_avoidance.rover_geometry import normalise_angle  # noqa: E402
from rover_obstacle_avoidance.scan_geometry import prepare_scan  # noqa: E402

LOCALIZE = 'LOCALIZE'
TO_EXCAVATION = 'TO_EXCAVATION'
EXCAVATE = 'EXCAVATE'
TO_DUMP = 'TO_DUMP'
DUMP = 'DUMP'
DONE = 'DONE'
FAILED = 'FAILED'

#: Settings layered on top of rover_params.yaml for goal-seeking. The
#: weight_alignment band (0.5-0.7) is the finding of test_cases/mission;
#: speeds are capped at the ESC's calibrated top, 0.25 m/s.
STAGE1 = dict(
    forward_speed=0.25, maneuver_speed=0.20, stop_distance=0.60,
    clear_distance=1.20, settle_time=0.20, commit_time=0.9, horizon=6.0,
    weight_alignment=0.6)


def planner_config(overrides=None):
    """PlannerConfig from rover_params.yaml, as the node builds it, plus
    the stage-1 overrides."""
    params = load_params()
    defaults = vars(PlannerConfig())
    settings = {k: params[k] for k in defaults if k in params}
    settings.update(STAGE1)
    settings.update(overrides or {})
    return PlannerConfig(**settings)


class GoalPlanner(LocalPlanner):
    """The production planner, steering for a goal instead of its start line."""

    def __init__(self, config=None):
        """Start with no goal preference."""
        super().__init__(config)
        self.goal_bearing = 0.0
        # desired_bearing is a goal, not the start line: a goal behind the
        # rover is turned towards rather than adopted-away (see
        # PlannerConfig.goal_turn_when_behind).
        self.course_is_goal = True

    @property
    def desired_bearing(self):
        """Bearing to the goal, in the body frame."""
        return normalise_angle(self.goal_bearing)


class Estimator:
    """Where the rover believes it is. No encoders, so this is all it has.

    Heading is the gyro's integrated yaw plus an offset learned from marker
    fixes (the gyro only knows how far it has turned, not which way is +x).
    Speed is predicted from the ESC model, because the rover commands a
    Twist but the wheels answer to a duty cycle. Sand slip is the error this
    cannot see, and the marker fixes are what bound it.
    """

    def __init__(self, esc=None, position_gain=0.6, yaw_gain=0.3,
                 gate=1.5):
        """``gate``: a fix further than this from the estimate is doubted."""
        self.esc = esc or Esc()
        self.x = self.y = None
        self.yaw_offset = 0.0
        self.position_gain = float(position_gain)
        self.yaw_gain = float(yaw_gain)
        self.gate = float(gate)
        self.fixes = 0
        self.rejected = 0
        self._doubts = []

    @property
    def localized(self):
        """Whether any fix has been taken yet."""
        return self.x is not None

    def yaw(self, gyro_yaw):
        """Heading in the arena frame."""
        return normalise_angle(gyro_yaw + self.yaw_offset)

    def pose(self, gyro_yaw):
        """(x, y, yaw) in the arena frame."""
        return (self.x, self.y, self.yaw(gyro_yaw))

    def predict(self, linear, angular, gyro_yaw, dt):
        """Advance by one control step of the commanded Twist."""
        left, right = self.esc.update(linear, angular, dt)
        if not self.localized:
            return
        speed = 0.5 * (left + right)
        heading = self.yaw(gyro_yaw)
        self.x += speed * math.cos(heading) * dt
        self.y += speed * math.sin(heading) * dt

    def correct(self, fix, gyro_yaw):
        """Fold in a marker fix. Returns whether it was used."""
        yaw_offset = normalise_angle(fix.yaw - gyro_yaw)
        if not self.localized:
            self.x, self.y, self.yaw_offset = fix.x, fix.y, yaw_offset
            self.fixes += 1
            return True
        miss = math.hypot(fix.x - self.x, fix.y - self.y)
        if miss > self.gate:
            # One far-off fix is more likely a bad detection than the rover
            # being lost; three that agree with each other are believed.
            self._doubts.append(fix)
            self._doubts = self._doubts[-3:]
            agree = (len(self._doubts) == 3 and all(
                math.hypot(d.x - fix.x, d.y - fix.y) < 0.3 for d in self._doubts))
            if not agree:
                self.rejected += 1
                return False
        self._doubts = []
        k = self.position_gain
        self.x += k * (fix.x - self.x)
        self.y += k * (fix.y - self.y)
        self.yaw_offset = normalise_angle(
            self.yaw_offset + self.yaw_gain
            * normalise_angle(yaw_offset - self.yaw_offset))
        self.fixes += 1
        return True


def fence_points(pose, inset=0.10, reach=2.5, step=0.05):
    """The arena boundary near the rover, in its body frame.

    Built from the ESTIMATED pose and the known arena size -- no sensing of
    the wall at all -- and handed to the planner as if the LiDAR had seen
    it. ``inset`` pulls the fence inside the glass to absorb estimate error.
    """
    x, y, yaw = pose
    lo_x, hi_x, lo_y, hi_y = inset, LENGTH - inset, inset, WIDTH - inset
    pts = []
    for fx in (lo_x, hi_x):
        if abs(x - fx) < reach:
            ys = np.arange(max(lo_y, y - reach), min(hi_y, y + reach), step)
            pts.append(np.column_stack((np.full(ys.size, fx), ys)))
    for fy in (lo_y, hi_y):
        if abs(y - fy) < reach:
            xs = np.arange(max(lo_x, x - reach), min(hi_x, x + reach), step)
            pts.append(np.column_stack((xs, np.full(xs.size, fy))))
    if not pts:
        return np.empty((0, 2))
    world = np.concatenate(pts)
    dx, dy = world[:, 0] - x, world[:, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    body = np.column_stack((c * dx + s * dy, -s * dx + c * dy))
    return body[np.hypot(body[:, 0], body[:, 1]) < reach]


class Stage1:
    """The mission controller. One ``tick`` per LiDAR scan (10 Hz)."""

    def __init__(self, localizer, layout=None, config=None, cycles=2,
                 excavate_time=8.0, dump_time=6.0, fence=True,
                 look_every=0.4, yaw_offset=math.pi, use_routes=True,
                 recover=True, wall_filter=True):
        """``localizer`` turns a camera frame into a MarkerFix, or None."""
        self.layout = layout or Layout()
        self.planner = GoalPlanner(config or planner_config())
        self.localizer = localizer
        self.estimator = Estimator()
        self.cycles = int(cycles)
        self.excavate_time = float(excavate_time)
        self.dump_time = float(dump_time)
        self.fence = bool(fence)
        self.look_every = float(look_every)
        self.yaw_offset = float(yaw_offset)
        self.params = load_params()

        self.phase = LOCALIZE
        self.cycles_done = 0
        self.clock = 0.0
        self.phase_clock = 0.0
        self.history = [(0.0, LOCALIZE)]
        self.goal = None
        self.last_decision = None
        self.last_fix = None
        self.last_fix_time = -1e9
        self._since_look = 1e9
        self._spin_start = None
        self._spin_total = 0.0
        self._look_hold = 0.0
        self._last_twist = (0.0, 0.0)
        self._last_yaw = None
        self.fix_log = []
        self.use_routes = bool(use_routes)
        self.recover = bool(recover)
        self.map = ObstacleMap()
        self.route = None
        self._since_route = 1e9
        self._track = []
        self._recovering = 0.0
        self.recoveries = 0
        self.target = None
        # Arena walls are removed from every scan before anything -- map,
        # recovery or planner -- sees it: using them is a disqualification
        # rule. Same corner frame as arena.py. The fence below keeps the
        # rover off the walls from the pose alone.
        self.wall_filter = (WallFilter(WallArena(LENGTH, WIDTH))
                            if wall_filter else None)
        #: Metres driven since the last accepted marker fix; widens the
        #: wall band as the pose goes stale.
        self.since_fix_m = 0.0
        self.walls_discarded = 0

    # ------------------------------------------------------------ helpers
    def _enter(self, phase):
        self.phase = phase
        self.phase_clock = 0.0
        self.history.append((round(self.clock, 1), phase))
        self.planner.reset(keep_heading=True)
        self.route = None
        self._since_route = 1e9
        self._track = []

    def _goal_for(self, phase, pose):
        x, y, _ = pose
        if phase == TO_EXCAVATION:
            zone = self.layout.excavation
            return (zone.x_min + 0.7, float(np.clip(y, 0.8, WIDTH - 0.8)))
        if phase == TO_DUMP:
            return self.layout.berm.centre
        return None

    def _arrived(self, phase, pose):
        x, y, _ = pose
        if phase == TO_EXCAVATION:
            # Whole body over the line, not just the centre.
            return x >= self.layout.excavation.x_min + 0.35
        if phase == TO_DUMP:
            gx, gy = self.layout.berm.centre
            return math.hypot(gx - x, gy - y) < 0.30
        return False

    def _look(self, camera, gyro_yaw, turning):
        """Try for a marker fix. Skipped mid-turn: a real webcam smears."""
        if camera is None or turning:
            return None
        fix = self.localizer.locate(camera())
        if fix is None:
            return None
        used = self.estimator.correct(fix, gyro_yaw)
        self.fix_log.append((self.clock, fix, used))
        if used:
            self.last_fix = fix
            self.last_fix_time = self.clock
            self.since_fix_m = 0.0
        return fix if used else None

    # ------------------------------------------------------------ the loop
    def tick(self, scan, gyro_yaw, dt, camera=None):
        """One control cycle. ``scan`` is (ranges, angle_min, increment,
        range_min, range_max) in the laser frame; ``camera`` is a callable
        returning an RGB frame. Returns the (linear, angular) command."""
        self.clock += dt
        self.phase_clock += dt
        rate = 0.0 if self._last_yaw is None else abs(
            normalise_angle(gyro_yaw - self._last_yaw)) / dt
        self._last_yaw = gyro_yaw
        self._since_look += dt

        if self.phase == LOCALIZE:
            twist = self._localize(gyro_yaw, dt, camera)
        elif self.phase in (TO_EXCAVATION, TO_DUMP):
            if self._since_look >= self.look_every:
                self._since_look = 0.0
                self._look(camera, gyro_yaw, turning=rate > 0.3)
            twist = self._travel(scan, gyro_yaw, dt)
        elif self.phase == EXCAVATE:
            twist = (0.0, 0.0)
            if self.phase_clock >= self.excavate_time:
                self._enter(TO_DUMP)
        elif self.phase == DUMP:
            twist = (0.0, 0.0)
            if self.phase_clock >= self.dump_time:
                self.cycles_done += 1
                self._enter(DONE if self.cycles_done >= self.cycles
                            else TO_EXCAVATION)
        else:
            twist = (0.0, 0.0)

        self.estimator.predict(twist[0], twist[1], gyro_yaw, dt)
        self.since_fix_m += abs(twist[0]) * dt
        self._last_twist = twist
        return twist

    def _localize(self, gyro_yaw, dt, camera):
        """Turn on the spot in ~40 degree steps, stopping to look each time.

        The starting zone is guaranteed free of rocks, and the rover's start
        pose leaves room to spin, so this turns without consulting the
        planner. Stopping to look matters on hardware: a frame grabbed
        mid-turn is smeared.
        """
        if self._look_hold > 0.0:
            self._look_hold -= dt
            if self._look_hold <= 0.0:
                fix = self._look(camera, gyro_yaw, turning=False)
                if fix is not None and self.estimator.localized:
                    self._enter(TO_EXCAVATION)
                    return (0.0, 0.0)
                self._spin_start = gyro_yaw
            return (0.0, 0.0)
        if self._spin_start is None:
            self._look_hold = 0.3            # look first, before turning
            return (0.0, 0.0)
        turned = abs(normalise_angle(gyro_yaw - self._spin_start))
        if turned >= math.radians(40):
            self._spin_total += turned
            self._look_hold = 0.4
            if self._spin_total > 2.5 * math.pi:
                self._enter(FAILED)
            return (0.0, 0.0)
        return (0.0, float(self.params.get('pivot_speed', 0.6)))

    def _travel(self, scan, gyro_yaw, dt):
        pose = self.estimator.pose(gyro_yaw)
        if self._arrived(self.phase, pose):
            self._enter(EXCAVATE if self.phase == TO_EXCAVATION else DUMP)
            return (0.0, 0.0)
        self.goal = self._goal_for(self.phase, pose)

        ranges, angle_min, increment, range_min, range_max = scan
        cfg = self.planner.config
        points = prepare_scan(
            ranges, angle_min, increment, range_min, range_max,
            self.planner.footprint, yaw_offset=self.yaw_offset,
            max_range=cfg.max_consider_range,
            despeckle_radius=float(self.params.get('despeckle_radius', 0.12)),
            protect_within=float(self.params.get('protect_within', 1.0)))
        if self.wall_filter is not None and points.size:
            points, wall = self.wall_filter.split(points, pose,
                                                  since_fix=self.since_fix_m)
            self.walls_discarded += len(wall)
        self.map.add_scan(points, pose, t=self.clock)

        if self.recover:
            twist = self._recovery(points, pose, dt)
            if twist is not None:
                return twist

        self.target = self._steer_point(pose, dt)
        tx, ty = self.target
        self.planner.goal_bearing = normalise_angle(
            math.atan2(ty - pose[1], tx - pose[0]) - pose[2])

        if self.fence:
            fence = fence_points(pose)
            if fence.size:
                points = np.vstack((points, fence)) if points.size else fence
        decision = self.planner.plan(points, dt=dt, yaw=gyro_yaw)
        self.last_decision = decision
        return (decision.linear, decision.angular)

    def _steer_point(self, pose, dt):
        """Where the local planner should aim: along the route, or the goal."""
        gx, gy = self.goal
        if not self.use_routes or math.hypot(gx - pose[0], gy - pose[1]) < 1.0:
            return self.goal
        self._since_route += dt
        if self.route is None or self._since_route >= 1.0:
            self._since_route = 0.0
            self.route = plan_route(self.map, pose[:2], self.goal)
        point = lookahead(self.route, pose, 1.0) if self.route else None
        return point or self.goal

    def _recovery(self, points, pose, dt):
        """Back out of a spot where the rover has stopped making progress."""
        if self._recovering > 0.0:
            self._recovering -= dt
            if self._recovering <= 0.0:
                self.planner.reset(keep_heading=True)
                self._track = []
                self.route = None
            behind = (points[:, 0] < 0.0) & (points[:, 0] > -0.75) & (
                np.abs(points[:, 1]) < 0.35) if points.size else np.array([])
            if behind.any():
                self._recovering = 0.0
                return (0.0, 0.0)
            return (-0.05, 0.0)
        self._track.append((self.clock, pose[0], pose[1]))
        while self._track and self._track[0][0] < self.clock - 15.0:
            self._track.pop(0)
        if self._track and self.clock - self._track[0][0] >= 14.5:
            span = max(math.hypot(x - pose[0], y - pose[1])
                       for _, x, y in self._track)
            if span < 0.2:
                self.recoveries += 1
                self._recovering = 2.0
                return (0.0, 0.0)
        return None

    @property
    def finished(self):
        """Whether the mission has ended, well or badly."""
        return self.phase in (DONE, FAILED)

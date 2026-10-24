"""Seek a marker: search for it on the spot, then drive to it round obstacles.

Pure and hardware-free, like :mod:`local_planner`, which does all the
driving here. This module only decides *where the rover should be heading*
and hands that to the planner as its goal, so every obstacle check, turn,
reverse and stuck test is the same tested code as before.

States:

``SEARCH``   no marker known. Turn on the spot in ``search_step`` steps,
             stopping ``search_dwell`` seconds after each so the camera gets
             a sharp frame (a frame grabbed mid-turn is smeared, and a small
             marker smears out of detection first). Every step is checked
             against the LiDAR before it starts: the corners sweep a 0.37 m
             circle. After a whole turn with nothing seen it rests
             ``search_rest`` seconds, then starts again. It never drives
             forward looking for the marker -- no blind wandering.
``TRACK``    marker seen recently. The marker's bearing is fixed in the
             world using the heading (gyro when present), so when it drops
             out of view -- an obstacle in front of it, or the rover turned
             away to avoid something -- the rover keeps heading for where
             it was for up to ``memory_time`` seconds. Past that it is
             ``SEARCH`` again, starting towards the side the marker was on.
``ARRIVED``  marker within ``arrive_distance`` of the rover's centre. Holds
             still; if the marker moves away again it tracks it again.

``arrive_distance`` must be larger than where the planner stops for the
marker's own stand: with stop_distance 0.45, half-length 0.275 and margin
0.06, the planner halts for an obstacle about 0.79 m ahead of the centre.
At the 1.0 m default the rover arrives before it starts treating the stand
as something to go round.
"""
import math

from rover_obstacle_avoidance.local_planner import (Decision, LocalPlanner,
                                                    PlannerConfig)
from rover_obstacle_avoidance.rover_geometry import normalise_angle
from rover_obstacle_avoidance.scan_geometry import free_distance

SEARCH = 'SEARCH'
TRACK = 'TRACK'
ARRIVED = 'ARRIVED'


class SeekConfig:
    """Tunables for the seek behaviour; the node maps parameters onto it."""

    def __init__(self, **kwargs):
        self.marker_timeout = 0.5      # s: older than this is "not in view"
        self.memory_time = 4.0         # s: keep heading for a lost marker
        self.search_step = 0.52        # rad (30 deg) per search step
        self.search_dwell = 0.5        # s still after each step, to look
        self.search_speed = 0.5        # rad/s while stepping
        self.search_rest = 3.0         # s pause after a full fruitless turn
        self.step_timeout = 4.0        # s before a step is given up
        self.unstick_time = 3.0        # s of planner escape when boxed in
        self.arrive_distance = 1.0     # m, marker to rover centre
        self.leave_distance = 1.4      # m, marker moved away: track again
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise AttributeError(f'unknown seek setting: {key}')
            setattr(self, key, value)


class _GoalPlanner(LocalPlanner):
    """The production planner, steering for a bearing it is given."""

    def __init__(self, config=None):
        super().__init__(config)
        self.goal_bearing = 0.0
        self.course_is_goal = True

    @property
    def desired_bearing(self):
        return normalise_angle(self.goal_bearing)


class MarkerSeeker:
    """Turn sightings and scans into a :class:`Decision` each cycle."""

    def __init__(self, planner_config=None, seek_config=None):
        self.planner = _GoalPlanner(planner_config or PlannerConfig())
        self.config = seek_config or SeekConfig()
        self.state = SEARCH
        self._clock = 0.0
        self._target_heading = None    # world heading of the marker
        self._heading_source = None    # 'imu' or 'dr', which frame it is in
        self._last_seen = -math.inf
        self._last_distance = None
        self._search_side = 1.0
        self._search_turned = 0.0
        self._step_goal = None         # heading the current step ends at
        self._step_elapsed = 0.0
        self._dwell = 0.0
        self._rest = 0.0
        self._unstick = 0.0
        self._last_heading = None
        # Dead-reckoned heading from the commands actually executed, used
        # when there is no gyro. One integrator for every state, so search
        # steps and remembered bearings share a frame.
        self._dr_heading = 0.0
        self._ahead = float('inf')
        self._step_source = None
        self.status = 'starting'

    # ------------------------------------------------------------ helpers
    def _heading(self, yaw):
        """Best heading available: the gyro, else the planner's estimate."""
        if yaw is not None:
            return normalise_angle(yaw), 'imu'
        return self._dr_heading, 'dr'

    def _stop(self, state, action, reason, ahead=None):
        if ahead is None:
            ahead = self._ahead
        return Decision(0.0, 0.0, state, action, reason, front_distance=ahead)

    # ------------------------------------------------------------- update
    def update(self, points, dt, yaw=None, sighting=None, sighting_age=None,
               executed=True):
        """One cycle; see :meth:`_update`. Also dead-reckons the heading."""
        decision = self._update(points, dt, yaw, sighting, sighting_age,
                                executed)
        if executed:
            self._dr_heading = normalise_angle(
                self._dr_heading + decision.angular * dt)
        return decision

    def _update(self, points, dt, yaw=None, sighting=None, sighting_age=None,
                executed=True):
        """One cycle.

        ``sighting`` is the latest :class:`aruco_target.Sighting` (or any
        object with ``bearing`` and ``distance``), and ``sighting_age`` how
        old it is in seconds. ``yaw`` is the gyro heading or None.
        """
        cfg = self.config
        self._clock += dt
        # Lane ahead, for status lines while the planner is not driving.
        self._ahead = free_distance(points, self.planner.footprint,
                                    limit=self.planner.config.max_consider_range)
        heading, source = self._heading(yaw)
        fresh = (sighting is not None and sighting_age is not None
                 and sighting_age <= cfg.marker_timeout)
        if fresh:
            self._target_heading = normalise_angle(heading + sighting.bearing)
            self._heading_source = source
            self._last_seen = self._clock
            self._last_distance = sighting.distance
            self._search_side = 1.0 if sighting.bearing >= 0.0 else -1.0
        elif self._heading_source not in (None, source):
            # The heading source changed (gyro dropped out or came back):
            # a remembered world bearing in the other frame is meaningless.
            self._target_heading = None

        remembered = (self._target_heading is not None
                      and self._clock - self._last_seen <= cfg.memory_time)

        if self.state == ARRIVED:
            if fresh and sighting.distance > cfg.leave_distance:
                self.state = TRACK
            elif not remembered:
                self._begin_search()
            else:
                self.status = (f'arrived, marker at '
                               f'{self._last_distance:.2f}m')
                self.planner.plan(points, dt=dt, executed=False, yaw=yaw)
                return self._stop(ARRIVED, 'STOP', self.status)

        if fresh and sighting.distance <= cfg.arrive_distance:
            self.state = ARRIVED
            self.planner.reset(keep_heading=True)
            self.status = f'arrived, marker at {sighting.distance:.2f}m'
            self.planner.plan(points, dt=dt, executed=False, yaw=yaw)
            return self._stop(ARRIVED, 'STOP', self.status)

        if remembered:
            if self.state != TRACK:
                self.state = TRACK
                self.planner.reset(keep_heading=True)
            return self._track(points, dt, yaw, heading, fresh, executed)

        if self.state != SEARCH:
            self._begin_search()
        return self._search(points, dt, yaw, heading, executed, source)

    # -------------------------------------------------------------- track
    def _track(self, points, dt, yaw, heading, fresh, executed):
        bearing = normalise_angle(self._target_heading - heading)
        self.planner.goal_bearing = bearing
        decision = self.planner.plan(points, dt=dt, executed=executed,
                                     yaw=yaw)
        age = self._clock - self._last_seen
        seen = ('in view' if fresh else
                f'remembered ({age:.1f}s since seen)')
        dist = ('' if self._last_distance is None
                else f' {self._last_distance:.2f}m')
        self.status = (f'tracking marker {math.degrees(bearing):+.0f}deg'
                       f'{dist}, {seen}')
        decision.reason = f'{self.status} | {decision.reason}'
        return decision

    # ------------------------------------------------------------- search
    def _begin_search(self):
        self.state = SEARCH
        self.planner.reset(keep_heading=True)
        self._target_heading = None
        self._search_turned = 0.0
        self._step_goal = None
        self._dwell = self.config.search_dwell
        self._rest = 0.0
        self._unstick = 0.0
        self._last_heading = None

    def _search(self, points, dt, yaw, heading, executed, source=None):
        cfg = self.config
        planner = self.planner
        ahead = self._ahead

        # Account for rotation actually made (gyro, or the planner's dead
        # reckoning of the commands it was given).
        if self._step_source not in (None, source):
            # Gyro arrived or dropped out mid-step: the step's end heading
            # was set in the other frame. Start the step again.
            self._step_goal = None
            self._last_heading = None
        self._step_source = source
        if self._last_heading is not None and executed:
            self._search_turned += abs(normalise_angle(
                heading - self._last_heading))
        self._last_heading = heading

        if self._unstick > 0.0:
            # Boxed in too tightly to turn: let the planner make room, aimed
            # a quarter turn round, then try again.
            self._unstick -= dt
            planner.goal_bearing = self._search_side * math.pi / 2.0
            decision = planner.plan(points, dt=dt, executed=executed, yaw=yaw)
            self.status = 'search: no room to turn, making room'
            decision.reason = f'{self.status} | {decision.reason}'
            if self._unstick <= 0.0:
                planner.reset(keep_heading=True)
                self._step_goal = None
            return decision

        # Keep the planner's clocks and stall history honest while it is
        # not the one driving.
        planner.plan(points, dt=dt, executed=False, yaw=yaw)

        if self._rest > 0.0:
            self._rest -= dt
            self.status = (f'search: full turn, no marker; looking again in '
                           f'{max(0.0, self._rest):.1f}s')
            return self._stop(SEARCH, 'STOP', self.status, ahead)

        if self._search_turned >= 2.0 * math.pi:
            self._search_turned = 0.0
            self._rest = cfg.search_rest
            self.status = 'search: full turn, no marker'
            return self._stop(SEARCH, 'STOP', self.status, ahead)

        if self._step_goal is None:
            if self._dwell > 0.0:
                self._dwell -= dt
                self.status = (f'search: looking '
                               f'({math.degrees(self._search_turned):.0f}deg '
                               f'turned)')
                return self._stop(SEARCH, 'LOOK', self.status, ahead)
            step = self._search_side * cfg.search_step
            clear = planner._pivot_clearance(points, step)
            if clear < cfg.search_step - 1e-3:
                other = -step
                if planner._pivot_clearance(points, other) >= cfg.search_step - 1e-3:
                    self._search_side = -self._search_side
                    step = other
                else:
                    self._unstick = cfg.unstick_time
                    self.status = 'search: corners would hit both ways'
                    return self._stop(SEARCH, 'STOP', self.status, ahead)
            self._step_goal = normalise_angle(heading + step)
            self._step_elapsed = 0.0

        self._step_elapsed += dt
        remaining = normalise_angle(self._step_goal - heading)
        done = (abs(remaining) <= planner.config.turn_tolerance
                or remaining * self._search_side < 0.0
                or self._step_elapsed >= cfg.step_timeout)
        if not done:
            # Re-check the rest of the sweep: people walk about.
            if planner._pivot_clearance(points, remaining) < abs(remaining) - 1e-3:
                done = True
        if done:
            self._step_goal = None
            self._dwell = cfg.search_dwell
            self.status = 'search: step done, looking'
            return self._stop(SEARCH, 'LOOK', self.status, ahead)
        rate = max(planner.config.turn_min_speed,
                   min(cfg.search_speed, planner.config.turn_gain
                       * abs(remaining)))
        angular = math.copysign(rate, remaining)
        self.status = (f'search: turning '
                       f'{"left" if angular > 0 else "right"}, '
                       f'{math.degrees(self._search_turned):.0f}deg so far')
        return Decision(0.0, angular, SEARCH,
                        'SEARCH_LEFT' if angular > 0 else 'SEARCH_RIGHT',
                        self.status, front_distance=ahead)

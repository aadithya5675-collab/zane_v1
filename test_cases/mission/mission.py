"""Give the rover somewhere to be going.

The planner in src/ is very good at one thing and deliberately has no goal:
it drives forward, avoids what it meets, and eases back onto the line it set
out on. That is the right shape for a local planner and the wrong shape for a
competition run, where the rover has to reach the excavation zone, come back
to the construction zone, and do it again.

This is the layer above. It holds the mission -- which zone the rover is
trying to reach and what it does when it arrives -- and hands the local
planner a bearing to steer for. Nothing below changes.

THE INTEGRATION IS SMALLER THAN IT LOOKS, and that is the pleasant surprise
in it. The local planner already steers toward a preferred bearing: it is
called ``desired_bearing``, and today it returns the direction back onto the
original heading. Feed it the bearing to the goal instead and every piece of
machinery underneath -- the footprint sweep, the gap reasoning, the IMU
turns, the bounded retreat -- works unchanged, now in service of getting
somewhere. Obstacle avoidance and goal seeking stop being separate problems.

    desired_bearing = normalise(atan2(goal_y - y, goal_x - x) - yaw)

NOTE ON THE ZONE LAYOUT. The arena diagram in the rules is a vector drawing
this could not read, so the zone boundaries below are the standard Lunabotics
arrangement scaled to the stated 9 x 5 m. THEY MUST BE CHECKED against the
diagram before anyone drives: everything here is geometry over those numbers,
and they are the one thing in this file taken on trust.

Pure geometry, no ROS.
"""
import math

import numpy as np

#: Mission phases, reported verbatim in telemetry.
LOCALIZING = 'LOCALIZING'
TO_EXCAVATION = 'TO_EXCAVATION'
EXCAVATING = 'EXCAVATING'
TO_CONSTRUCTION = 'TO_CONSTRUCTION'
DUMPING = 'DUMPING'
DONE = 'DONE'


def normalise(angle):
    """Wrap an angle into [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


class Zone:
    """A named rectangle in the arena frame."""

    def __init__(self, name, x_min, x_max, y_min, y_max):
        """Define the rectangle this zone occupies."""
        self.name = name
        self.x_min, self.x_max = float(x_min), float(x_max)
        self.y_min, self.y_max = float(y_min), float(y_max)

    def contains(self, x, y):
        """Whether a point lies inside the zone."""
        return (self.x_min <= x <= self.x_max
                and self.y_min <= y <= self.y_max)

    @property
    def centre(self):
        """The middle of the zone, as a default aim point."""
        return (0.5 * (self.x_min + self.x_max),
                0.5 * (self.y_min + self.y_max))

    def __repr__(self):
        return (f'Zone({self.name}, x {self.x_min:.1f}..{self.x_max:.1f}, '
                f'y {self.y_min:.1f}..{self.y_max:.1f})')


class ArenaLayout:
    """Where the zones are. CHECK THESE AGAINST THE ARENA DIAGRAM."""

    def __init__(self, length=9.0, width=5.0):
        """Build the default layout over a length x width arena."""
        half = width / 2.0
        self.length = float(length)
        self.width = float(width)
        self.start = Zone('start', 0.0, 1.8, -half, half)
        self.construction = Zone('construction', 1.8, 3.0, -half, half)
        self.obstacle = Zone('obstacle', 3.0, 6.4, -half, half)
        self.excavation = Zone('excavation', 6.4, length, -half, half)

    def zone_at(self, x, y):
        """Which zone a point falls in, or None outside them all."""
        for zone in (self.start, self.construction, self.obstacle,
                     self.excavation):
            if zone.contains(x, y):
                return zone
        return None


class Mission:
    """Sequence the run and say which way to steer.

    Deliberately a plain state machine over measured pose. It does not
    replan, does not own a map, and cannot drive the rover into anything --
    every bearing it produces is a suggestion the local planner is free to
    refuse on the evidence of its own footprint sweep. That division keeps
    the safety argument where it already is.
    """

    def __init__(self, layout=None, arrive_radius=0.5,
                 excavate_seconds=25.0, dump_seconds=20.0, cycles=2):
        """Configure the mission.

        ``cycles`` is two because the scoring says so: one full hands-free
        cycle is 450 autonomy points and two is 600.
        """
        self.layout = layout or ArenaLayout()
        self.arrive_radius = float(arrive_radius)
        self.excavate_seconds = float(excavate_seconds)
        self.dump_seconds = float(dump_seconds)
        self.target_cycles = int(cycles)

        self.phase = LOCALIZING
        self.cycles_done = 0
        self.elapsed_in_phase = 0.0
        self.clock = 0.0
        self._goal = None
        self.history = []

    # ------------------------------------------------------------- goals
    def goal_for(self, phase, pose):
        """Where the rover is trying to get to in this phase.

        Aim at the near edge of the target zone rather than its middle: the
        run is scored per minute, and crossing a zone boundary is what counts
        in every rule that matters. Driving on to the centre is distance
        spent for nothing.
        """
        x, y, _ = pose
        if phase == TO_EXCAVATION:
            zone = self.layout.excavation
            # Hold the current lateral position rather than committing to the
            # middle, so the local planner's slalom through the obstacle
            # field is not fought by a goal pulling it back to the centreline.
            return (zone.x_min + 0.6, float(np.clip(y, zone.y_min + 0.6,
                                                    zone.y_max - 0.6)))
        if phase == TO_CONSTRUCTION:
            zone = self.layout.construction
            return (zone.x_max - 0.4, float(np.clip(y, zone.y_min + 0.6,
                                                    zone.y_max - 0.6)))
        if phase == LOCALIZING:
            zone = self.layout.start
            return (zone.x_max - 0.3, 0.0)
        return (x, y)

    @property
    def goal(self):
        """The current goal, or None when the rover is not travelling."""
        return self._goal

    def bearing_to_goal(self, pose):
        """Bearing to the goal in the ROBOT frame, for the local planner.

        This is the value that replaces the local planner's "back onto my
        original heading" preference, and it is the whole integration.
        """
        if self._goal is None:
            return 0.0
        x, y, yaw = pose
        return normalise(math.atan2(self._goal[1] - y,
                                    self._goal[0] - x) - yaw)

    def distance_to_goal(self, pose):
        """How far the rover still has to travel this phase."""
        if self._goal is None:
            return 0.0
        return math.hypot(self._goal[0] - pose[0], self._goal[1] - pose[1])

    # ------------------------------------------------------------- the loop
    def update(self, pose, dt, excavator_busy=False):
        """Advance the mission by one cycle and return the current phase.

        ``excavator_busy`` lets a real excavation or dump mechanism hold the
        phase open past its nominal time rather than the mission assuming a
        fixed duration -- the timings here are placeholders until there is a
        mechanism to ask.
        """
        self.clock += float(dt)
        self.elapsed_in_phase += float(dt)
        x, y, _ = pose
        previous = self.phase

        if self.phase == LOCALIZING:
            # Left to the operator under remote control, which the rules
            # explicitly permit inside the starting zone. The mission simply
            # waits to be told the pose is trustworthy.
            pass

        elif self.phase == TO_EXCAVATION:
            if self.layout.excavation.contains(x, y):
                self._enter(EXCAVATING)

        elif self.phase == EXCAVATING:
            if not excavator_busy and self.elapsed_in_phase >= self.excavate_seconds:
                self._enter(TO_CONSTRUCTION)

        elif self.phase == TO_CONSTRUCTION:
            if self.layout.construction.contains(x, y):
                self._enter(DUMPING)

        elif self.phase == DUMPING:
            if not excavator_busy and self.elapsed_in_phase >= self.dump_seconds:
                self.cycles_done += 1
                if self.cycles_done >= self.target_cycles:
                    self._enter(DONE)
                else:
                    self._enter(TO_EXCAVATION)

        self._goal = (self.goal_for(self.phase, pose)
                      if self.phase in (TO_EXCAVATION, TO_CONSTRUCTION,
                                        LOCALIZING) else None)
        if self.phase != previous:
            self.history.append((round(self.clock, 2), previous, self.phase))
        return self.phase

    def start_run(self, pose):
        """Leave the starting zone. Called once the pose is locked in.

        The rules require this to be announced to the judge before it
        happens, and to be the moment the team goes hands-free.
        """
        self._enter(TO_EXCAVATION)
        self._goal = self.goal_for(self.phase, pose)
        return self.phase

    def _enter(self, phase):
        """Move to a new phase and reset its timer."""
        self.phase = phase
        self.elapsed_in_phase = 0.0

    @property
    def travelling(self):
        """Whether the rover should be driving toward a goal right now."""
        return self.phase in (TO_EXCAVATION, TO_CONSTRUCTION)

    def summary(self):
        """One line for telemetry."""
        goal = ('none' if self._goal is None
                else f'({self._goal[0]:.1f}, {self._goal[1]:.1f})')
        return (f'phase={self.phase} cycle={self.cycles_done}/'
                f'{self.target_cycles} goal={goal} t={self.clock:.0f}s')

"""Reactive local planner: decide how to get past what the LiDAR can see.

No map and no SLAM. Every decision is made from the newest scan alone, which
is sound here because the LiDAR is centre-mounted and sees a full circle: the
rover can reason about what is behind it without remembering anything.

The method is candidate evaluation rather than a ladder of special cases.
Each cycle the planner proposes a set of constant-twist manoeuvres -- drive
straight, arc left or right at several curvatures, pivot on the spot either
way, reverse straight, reverse on an arc -- and sweeps the full oriented
footprint along each one against the scan points. A manoeuvre is feasible if
the body clears everything for long enough to be worth doing, and the best
feasible one wins on a score that rewards progress and clearance and punishes
thrashing. "Turn slightly left and go", "back up and swing right", "thread the
doorway" and "spin to face the only opening" all fall out of the same
machinery, so a scenario nobody thought of is still handled on its merits.

The ordering of intent matters and is deliberate: the rover drives forward
until something is close, then stops, then plans from a stationary scan. A
scan taken while turning is smeared across the turn, and the one moment the
rover most needs the truth is when something is in front of it.
"""
from collections import deque
import math

import numpy as np

from rover_obstacle_avoidance.rover_geometry import (Footprint,
                                                     normalise_angle, rollout)
from rover_obstacle_avoidance.scan_geometry import (best_gap, best_heading,
                                                    nearest_open_heading,
                                                    find_gaps, free_distance)

#: Planner states, reported verbatim in diagnostics.
CRUISE = 'CRUISE'
HALT = 'HALT'
MANEUVER = 'MANEUVER'
TURN = 'TURN'
TRAPPED = 'TRAPPED'


class Primitive:
    """A constant-twist manoeuvre the rover could commit to."""

    def __init__(self, name, linear, angular, kind):
        self.name = name
        self.linear = float(linear)
        self.angular = float(angular)
        self.kind = kind          # 'forward', 'pivot' or 'reverse'

    def __repr__(self):
        return (f'Primitive({self.name}, v={self.linear:.2f}, '
                f'w={self.angular:.2f})')


class Evaluation:
    """What sweeping the footprint along one primitive proved."""

    def __init__(self, primitive, free_distance_m, free_rotation_rad,
                 min_clearance, blocked_at, poses):
        self.primitive = primitive
        self.free_distance = free_distance_m
        self.free_rotation = free_rotation_rad
        self.min_clearance = min_clearance
        self.blocked_at = blocked_at       # index of first colliding pose
        self.poses = poses
        self.score = float('-inf')
        self.feasible = False
        self.reason = ''

    def __repr__(self):
        return (f'{self.primitive.name}: d={self.free_distance:.2f}m '
                f'rot={math.degrees(self.free_rotation):.0f}deg '
                f'clr={self.min_clearance:.2f}m '
                f'{"OK" if self.feasible else "REJECT:" + self.reason}')


class Decision:
    """The planner's output for one cycle, with its reasoning attached."""

    def __init__(self, linear, angular, state, action, reason,
                 evaluations=None, gap=None, front_distance=float('inf'),
                 turn_remaining=None):
        self.linear = float(linear)
        self.angular = float(angular)
        self.state = state
        self.action = action
        self.reason = reason
        self.evaluations = evaluations or []
        self.gap = gap
        self.front_distance = front_distance
        #: Radians still to go on an IMU-guided turn, or None when not turning.
        self.turn_remaining = turn_remaining

    @property
    def is_stop(self):
        """Report whether this decision commands no motion at all."""
        return self.linear == 0.0 and self.angular == 0.0

    def __repr__(self):
        return (f'Decision({self.state}/{self.action} '
                f'v={self.linear:.2f} w={self.angular:.2f} :: {self.reason})')


class PlannerConfig:
    """Tunables, kept in one place so the ROS node can map parameters onto it.

    Defaults are deliberately timid. This rover is 55x50 cm and heavy enough
    to hurt what it hits, and a first autonomous run should be slow enough
    that a human can walk over and pick it up.
    """

    def __init__(self, **kwargs):
        # Exact body, by operator instruction (2026-10-24): 55 x 50 cm body
        # with the LiDAR at its centre, plus the bucket sticking out 4.5 cm
        # at the front (59.5 cm overall), and NO safety margin. With margin 0
        # one scan of noise or one cycle of lag can mean contact; if it
        # starts touching things, a margin of 0.02-0.03 is the first thing
        # to give back.
        # Re-measured by the operator 2026-10-25 with a tape: 51 cm overall,
        # bucket included, 46 cm across the outside of the wheels. The LiDAR
        # is centred across the width but 30 cm from the bucket tip and 21 cm
        # from the back, so the footprint is a 42 cm body centred on it plus
        # 9 cm more ahead (front 0.30, rear 0.21, sides 0.23).
        self.length = 0.42
        self.width = 0.46
        self.front_extra = 0.09
        self.margin = 0.0

        self.forward_speed = 0.12          # m/s while cruising
        self.maneuver_speed = 0.10         # m/s while arcing past something
        # Reverse is scaled against max_reverse_linear (0.10 m/s), not
        # max_linear (0.25), so the number here is a far larger fraction of
        # the reverse band than the forward speed is of the forward one. At
        # 0.08 it asked for 80 percent of full reverse and drove the ESC 26
        # percent harder than cruising forward does -- the rover shot
        # backwards on what the planner thought was a gentle nudge. 0.04 is
        # 40 percent of the band, comfortably gentler than forward's 48.
        # 0.20 since the measured wheel model (2026-10-24): this ESC cannot
        # reverse slower than about 0.29 m/s -- 7.19 duty does nothing, 7.18
        # runs at 0.29 -- so 0.025 now maps to "stop" and reverse primitives
        # would never move. 0.20 maps to the slowest reverse there is.
        self.reverse_speed = 0.20          # m/s backing off
        self.pivot_speed = 0.6             # rad/s turning on the spot
        self.max_arc_angular = 0.9         # rad/s cap on curved driving

        # Stopping distance is really turning room, and the simulator argued
        # for more of it: raising these to 0.60/1.10 kept more arcs available
        # in simulated clutter. On the floor it was worse, and the operator
        # said so plainly -- the rover stopped further out, in ground where
        # nothing was actually in its way yet, and re-planned more often.
        # Reverted to the values the good run used. The simulated room does
        # not have that room's chairs in it, so where the two disagree the
        # floor wins.
        self.stop_distance = 0.45          # halt when the lane ahead is this short
        self.clear_distance = 0.90         # resume cruising past this much room
        self.horizon = 3.0                 # s of trajectory swept per primitive
        self.sample_dt = 0.10              # s between swept poses
        self.min_progress = 0.22           # m a forward move must buy to count
        self.min_pivot_rotation = 0.35     # rad a pivot must clear to count
        # What a forward manoeuvre must achieve to count as getting *past*
        # something, rather than merely approaching it more slowly. Having
        # stopped for an obstacle, the rover was choosing the gentlest arc
        # available -- 4 degrees per second, under 5 degrees across its whole
        # commitment -- because that arc travels furthest before being
        # blocked, and distance travelled was what the score rewarded. It
        # drove into the obstacle at a slight angle and then had to reverse
        # out. An avoidance has to actually change where the body is pointing,
        # and has to leave more than a scrape: the winners in that run cleared
        # the obstacle by 0 and 2 cm beyond the margin.
        self.min_avoid_rotation = 0.25     # rad a forward escape must turn
        self.min_escape_clearance = 0.0    # m of room it must leave, past the margin
        self.settle_time = 0.35            # s stopped before planning from a scan
        self.commit_time = 1.2             # s a chosen manoeuvre is held
        self.max_consider_range = 5.0      # m beyond which returns are ignored
        self.gap_search_range = 4.0        # m depth used when hunting openings
        self.gap_clearance = 0.0           # m of slack demanded either side of the body

        self.weight_progress = 1.0
        self.weight_clearance = 0.8
        self.weight_alignment = 1.4
        self.weight_turn = 0.25
        self.weight_reverse = 1.1
        self.weight_switch = 0.30

        # Returning to the original line of travel. Without this the rover has
        # no idea which way it set out, so every avoidance leaves it pointing
        # somewhere new and it wanders off instead of carrying on past the
        # obstacle. The heading is dead-reckoned from its own commands, which
        # drifts, but it is only ever used as a preference so drift costs
        # nothing worse than a slightly lazy line.
        self.restore_heading = True
        self.restore_gain = 0.8            # rad/s per rad of heading error
        self.max_restore_angular = 0.35    # rad/s cap on that correction
        self.heading_deadband = 0.09       # rad inside which it is left alone

        # Reversing is a means of buying room to turn, not a way of getting
        # anywhere. Left uncapped the rover simply backs up until something
        # behind it intervenes, which is both alarming to watch and useless:
        # what it needs is a short retreat that opens enough space in front to
        # swing the body round. Once this much ground has been given up
        # without any forward progress, reverse stops being offered and the
        # rover has to find a turn -- unless nothing else at all is possible,
        # in which case backing off still beats standing there.
        self.max_backoff = 0.30            # m of retreat before turns are forced

        # Coming back onto the original line of travel after an avoidance.
        # realign_threshold is how far off course it tolerates before actively
        # steering back; below it the heading is left alone.
        self.realign_threshold = 0.17      # rad, about 10 degrees
        # The course must also be worth returning to. Getting back on the
        # original line is a preference, never an obligation: a rover that has
        # just turned to face the way out of a dead end must not be dragged
        # back round to point at the closed end simply because that is the way
        # it set off. The old course has to offer at least this fraction of
        # the room the current heading does before it is taken.
        self.realign_room_ratio = 0.6
        # How long the lane must have stayed clear before steering back onto
        # course. Raising this to 1.5 s was meant to stop the rover correcting
        # while still alongside what it had gone round; on the floor it just
        # made it slow to come back on line, and the run that was praised had
        # no such delay. The room ratio above already refuses a correction
        # that aims at something, which is the check that was doing the work.
        self.realign_settle = 0.0          # s of clear lane before correcting
        # Past this much error, going back to the old course is not a
        # correction -- it is a U-turn. The rover only gets that far off
        # course by turning away from something deliberately, and hauling it
        # back round means undoing the escape it just made: in a dead end it
        # turned to face the way out, with clear floor ahead, and was swung
        # straight back to point at the closed wall. Beyond this the current
        # heading is adopted as the new course instead.
        self.realign_max_error = 1.75      # rad, about 100 degrees

        # How openings are ranked. reach -- how far the body could actually
        # travel along the opening's bearing -- dominates, because an opening
        # that leads nowhere is not an opening. forward_arc keeps the rover
        # from deciding to turn round every time a chair blocks it.
        self.gap_reach_weight = 1.0
        self.gap_width_weight = 0.4
        self.gap_heading_weight = 0.9
        self.gap_forward_arc = 1.92        # rad, about 110 degrees
        # Resolution of the sweep that picks which way to aim. Ten degrees
        # is finer than the rover can steer to anyway, and sweeping the
        # whole arc costs about a millisecond.
        self.heading_step = 0.175          # rad, about 10 degrees

        # Turning to a heading, measured by the IMU rather than commanded and
        # hoped for.
        #
        # This is the division of labour the rover was missing. The LiDAR is
        # very good at answering "what is in the way" and "which bearing is
        # open", and was also being asked to answer "have I turned far enough
        # yet" -- from a scan taken while turning, which is the one scan that
        # is smeared. So a turn ran for a fixed time at a commanded rate and
        # landed wherever the wheels happened to put it; on carpet that was
        # short, on smooth floor long, and the planner then re-planned from
        # the wrong heading and turned again. The gyro measures the turn
        # itself, so the rover now turns *to a heading* and stops there.
        #
        # All of this is skipped, with the old open-loop behaviour intact,
        # whenever no IMU reading is supplied. The rover must still work with
        # the board unplugged.
        self.use_imu_turns = True
        self.turn_tolerance = 0.05         # rad (~3 deg) counted as arrived
        # Below this, turning on the spot is not worth stopping for -- the
        # arcs will absorb it while still making ground.
        self.turn_min_angle = 0.20         # rad, about 11 degrees
        self.turn_gain = 1.6               # rad/s per rad of remaining error
        # A proportional term alone decays to nothing near the target and
        # leaves the rover creeping inside the ESC deadband, never arriving.
        # This is the floor it keeps until it is inside the tolerance. At
        # 0.22 rad/s one 10 Hz cycle of lag overshoots by 1.3 degrees, which
        # is inside turn_tolerance.
        self.turn_min_speed = 0.22         # rad/s floor while turning
        # A turn that has not finished by now is not going to: a wheel is
        # slipping, or something is against the body that the scan missed.
        self.turn_timeout = 10.0           # s before abandoning a turn
        # Slack left between where a turn stops and where the body would
        # actually touch something, so a turn taken right up to its limit is
        # not abandoned by the next cycle's re-check over scan noise.
        self.turn_clearance_margin = 0.05  # rad, about 3 degrees
        # After a failed turn, stop offering IMU turns briefly, or the planner
        # proposes the same impossible turn every cycle and the rover sits
        # there restarting it.
        self.turn_cooldown = 3.0           # s

        # Stuck detection, measured on dead-reckoned displacement rather than
        # on which manoeuvres were feasible. Every cycle can find something
        # "feasible" -- a pivot here, a nudge back there -- while the rover
        # goes nowhere at all, so the honest test is simply whether it has
        # moved. Mirrors the stuck_window/stuck_distance pair the earlier
        # stack used.
        self.stuck_window = 4.0            # s of history examined
        self.stuck_distance = 0.08         # m of travel expected within it
        # Turning counts as getting somewhere: swinging a 55 cm body round to
        # face the way out of a dead end takes about seven seconds and covers
        # no ground at all, and a detector that only watches position calls
        # that failure and stops the rover halfway through its escape. What is
        # genuinely hopeless is having turned the whole way round and still
        # found nothing -- or not being able to turn either.
        self.max_search_rotation = 7.5     # rad (~1.2 turns) of fruitless searching
        self.min_search_rotation = 0.30    # rad below which it is not even looking

        # Arcs are described by the radius of the circle the rover's centre
        # follows, because that is the quantity a human can check against a
        # room: a 0.35 m arc swings the body round a table leg, a 1.5 m arc
        # is a lane change. Deriving them from an abstract curvature factor
        # produced a "tightest" arc of 0.11 m radius -- smaller than the rover
        # -- which is a pivot wearing a disguise.
        self.arc_radii = (0.35, 0.5, 0.8, 1.5)

        # ---- October 2026 driving changes. Each has a switch so it can be
        # turned off on the floor if it does worse there than in simulation.
        # All of them are unverified on hardware.
        #
        # Settling. 'fixed' waits settle_time every halt, as before. 'scan'
        # ends the wait as soon as two consecutive scans agree on the room
        # ahead and the gyro says the body has stopped rotating, but never
        # sooner than settle_min_time and never later than settle_time. The
        # point of settling is a scan that is not smeared; once the scans
        # agree, that has been achieved and waiting longer buys nothing.
        self.settle_mode = 'scan'
        # 0.2 s measured better than 0.1 in the benchmark: at 0.1 the second
        # scan often agreed while the body was still coasting.
        self.settle_min_time = 0.20        # s
        self.settle_range_tolerance = 0.03  # m change in lane ahead between scans
        self.settle_yaw_rate = 0.05        # rad/s below which the body is still
        # Turn profile: cap the commanded rate by what can be shed before the
        # target at turn_decel, and finish early by the rotation the body
        # will still make in turn_lead_time (command latency plus ESC lag)
        # rather than discovering the overshoot a cycle later. OFF by default:
        # in tools/turn_bench.py it cut overshoot (2.2 -> 1.6 deg, and
        # 6.3 -> 3.6 deg at twice the lag), but in tools/benchmark_nav.py the
        # early finish left turns short and the rover then missed narrow
        # gaps it had been aimed at. Turn it on if floor logs show turns
        # overshooting turn_tolerance. At these gains the decel cap alone
        # never binds; turn_lead_time is the part that acts.
        #
        # ON since 2026-10-24: turn_mix 1.0 doubles the real turn rate for
        # the same command, so the rotation still in flight when the stop is
        # commanded doubles too. The lead uses the gyro's measured rate, so
        # it scales with the real speed rather than the commanded one.
        self.turn_profile = True
        self.turn_decel = 1.5              # rad/s^2
        self.turn_lead_time = 0.12         # s
        # A partial turn whose remaining sweep shrinks by scan noise is
        # finished where it can safely stop, instead of being abandoned and
        # cooled down for turn_cooldown -- which is what handed the corner
        # back to the open-loop pivots that flip direction.
        self.turn_shorten_when_blocked = True
        # Once the rover has committed to turning one way, pivots the other
        # way are refused for this long (unless nothing else is feasible),
        # so a corner is worked round in one direction instead of see-sawing.
        self.hold_turn_direction = True
        self.turn_direction_hold = 4.0     # s
        # When a committed arc runs out with the lane still longer than
        # stop_distance, re-plan immediately while moving instead of
        # stopping, settling and re-planning from rest. OFF by default: it
        # measured neutral in simulation (614 vs 615 s), so it does not earn
        # the risk of planning from a moving scan until the floor says so.
        self.replan_while_moving = False
        # Points already inside the safety margin at the start of a
        # manoeuvre (the body is 0-6 cm from something) used to make every
        # manoeuvre "collide" at its first pose, including moving away.
        # With this on they only block a manoeuvre that brings the body
        # closer to them than it already is.
        self.margin_escape = True
        # Only used when the planner is steering for a goal rather than
        # back onto its starting line (see GoalPlanner in sim/autonomy.py):
        # a goal behind the rover is turned towards, never dropped.
        self.goal_turn_when_behind = True
        # Re-check a held manoeuvre against what it can possibly deliver,
        # the way score() chose it, rather than against min_progress.
        self.scaled_hold_check = True
        # When re-planning with the lane ahead only just past stop_distance,
        # do not offer a straight run that will cross it within commit_time.
        self.reject_short_straight = True
        # Reverse only when no forward arc, pivot or measured turn is
        # possible at all. The operator saw it backing off with plenty of
        # room to turn; reversing is now strictly the last resort.
        self.reverse_only_when_boxed = True
        # Goal-seeking only (course_is_goal): when the goal is this far off
        # the nose, turn on the spot to the open bearing nearest the goal --
        # measured by the gyro -- and then drive, instead of arcing towards
        # it. Floor run 2026-10-24: gentle arcs on this skid-steer barely
        # turn, and the rover held one for 17 s while the marker stayed 53
        # degrees off; in another it sat beside a block arcing the wrong
        # way. A turn is only taken if it brings the heading at least
        # goal_turn_gain closer to the goal, so it does not hunt.
        self.goal_turns = True
        self.goal_turn_angle = 0.35        # rad, 20 degrees
        self.goal_turn_gain = 0.17         # rad, 10 degrees
        # Goal-seeking may use arcs. Off = only straight runs, gyro turns on
        # the spot and reversing. On by default: in simulated block fields
        # with a lagged plant, arcs plus the detour commitment reached the
        # marker in 15/16 fields against 13/16 without arcs. Floor run drive7
        # hunted with arcs alternating sides -- the commitment below is what
        # addresses that; switch this off if arcs still misbehave.
        self.goal_arcs = True
        # Commit to one way round. Floor run drive7: every stop re-scored the
        # openings from where the rover now stood, a few degrees of turning
        # made the other side look better, and it went left, right, left,
        # right in front of the same gap for a minute. Now, once it turns
        # away from the goal to get round something, that heading is fixed
        # in the world (gyro) and kept until the straight line to the goal
        # is open for detour_clear metres, or detour_time runs out.
        # Back off a little when an opening is in reach but the corners
        # would hit something before the body faces it, then turn the whole
        # way -- instead of turning part-way into a block and looping.
        self.back_off_to_turn = True
        # How openings are chosen when steering for a goal: the direction
        # nearest the goal with at least goal_needed_reach of room for the
        # body (scan_geometry.nearest_open_heading). The general ranking
        # (reach up to 4 m minus 0.9 per rad) let a long empty lane 55-110
        # deg off course beat a gap towards the marker: drive8 turned 55 deg
        # away from a marker 3 deg off the nose with 1.3 m open straight
        # ahead. Replayed on that scan, this picks +3 deg.
        self.goal_needed_reach = 0.9       # m a direction must offer
        self.goal_reach_limit = 1.5        # m measured at most
        # Off by default since the nearest-opening rule: in the block-field
        # simulation it made no difference (15/16 either way), and on the
        # floor (drive8) it held a badly chosen heading for 12 s.
        self.goal_detour_commit = False
        self.detour_clear = 1.0            # m of lane towards the goal
        self.detour_time = 12.0            # s
        self.detour_min_offset = 0.26      # rad (15 deg) from the goal
        # Physical stall: driving commanded for stall_window seconds while
        # the scan does not change by stall_tolerance anywhere (and the gyro
        # shows no turn) means the wheels are not moving the body -- wedged
        # on a block, or a manoeuvre this skid-steer cannot do. That
        # manoeuvre is banned for stall_ban seconds so something else is
        # tried. Floor run 2026-10-24: 29 s spent "arcing" against a block
        # without moving, because on paper the arc was making progress.
        self.stall_detect = True
        self.stall_window = 3.0            # s
        self.stall_tolerance = 0.03        # m
        self.stall_ban = 8.0               # s
        # Stuck when it has turned this much since last making ground while
        # the heading stayed within hunting_span: back-and-forth hunting.
        self.detect_hunting = True
        self.hunting_rotation = 1.5        # rad accumulated
        self.hunting_span = 0.8            # rad, about 45 degrees
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise AttributeError(f'unknown planner setting: {key}')
            setattr(self, key, value)


class LocalPlanner:
    """Stateless-per-scan reasoning with just enough memory to avoid dithering.

    The only state carried between cycles is which manoeuvre is currently
    committed and when it started. Without that the rover oscillates: two
    manoeuvres that score within noise of each other swap every scan and it
    shuffles in place instead of going anywhere.
    """

    def __init__(self, config=None):
        self.config = config or PlannerConfig()
        self.footprint = Footprint(self.config.length, self.config.width,
                                   self.config.margin,
                                   front_extra=self.config.front_extra)
        self.state = CRUISE
        self._committed = None
        self._commit_elapsed = 0.0
        self._halt_elapsed = 0.0
        self._last_angular = 0.0
        self._heading_offset = 0.0
        self._pose = [0.0, 0.0, 0.0]
        self._reversed_distance = 0.0
        self._history = deque()
        self._clock = 0.0
        self._last_progress_clock = 0.0
        self._rotation_since_progress = 0.0
        self._turn_span = [0.0, 0.0, 0.0]
        # The opening the current manoeuvre was chosen to aim at, kept so a
        # status line sampled mid-commit still says what the rover is heading
        # for instead of reporting no gap at all.
        self._last_gap = None
        #: Room available along the bearing currently being aimed at.
        self._target_reach = 0.0
        # How far the committed turn still has to go. A commitment normally
        # runs for commit_time, but a turn on the spot covers 41 degrees in
        # that window, and when only 20 are wanted the rover sails past the
        # heading it was aiming for, then turns back, then past again. Ending
        # the commitment on the rotation achieved rather than the clock stops
        # that oscillation.
        self._commit_rotation = 0.0
        self._commit_rotation_goal = float('inf')
        #: Seconds the lane ahead has been continuously clear.
        self._clear_for = 0.0
        # Measured heading, and the heading the rover set out on. Both are
        # None until an IMU reading arrives; everything that uses them falls
        # back to dead reckoning while they are.
        self._yaw = None
        self._yaw_ref = None
        self._yaw_delta = 0.0
        # Whether this cycle got a reading. The last known heading is kept
        # across a dropout -- the gyro's own yaw is continuous, so a gap in
        # the topic is not a reason to throw away the course the rover set
        # out on -- but it stops being something to steer by.
        self._yaw_fresh = False
        # The turn currently being executed against the IMU: an absolute yaw
        # to reach, what it was for, and how long it has been running.
        self._turn_goal = None
        self._turn_reason = ''
        self._turn_elapsed = 0.0
        self._turn_initial = 0.0
        self._turn_cooldown_until = float('-inf')
        # Scan-quality settling: the lane ahead on the previous cycle.
        self._last_ahead = None
        # Direction of the current turning effort (+1 left, -1 right) and
        # until when other-way pivots are refused.
        self._turn_side = 0.0
        self._turn_side_until = float('-inf')
        self._last_dt = 0.1
        #: True when desired_bearing is a goal rather than the start line.
        self.course_is_goal = False
        # Committed detour: (world heading, expiry clock), or None.
        self._detour = None
        # Recent (clock, scan signature, linear, angular, yaw) samples for
        # the physical stall test, and manoeuvres banned until a clock.
        self._motion = deque()
        self._banned = {}

    @property
    def required_gap_width(self):
        """Chord an opening must span for this body to pass through it."""
        return self.config.width + 2.0 * self.config.gap_clearance

    @property
    def heading_offset(self):
        """How far the rover has turned off its original line, in radians."""
        return self._heading_offset

    @property
    def has_imu(self):
        """Report whether a current measured heading is being supplied."""
        return self._yaw is not None and self._yaw_fresh

    @property
    def turn_remaining(self):
        """Radians still to go on the current turn, or None if not turning."""
        if self._turn_goal is None or not self.has_imu:
            return None
        return normalise_angle(self._turn_goal - self._yaw)

    @property
    def desired_bearing(self):
        """Bearing of the original line of travel, in the current body frame."""
        if not self.config.restore_heading:
            return 0.0
        return normalise_angle(-self._heading_offset)

    def reset(self, keep_heading=False):
        """Return to cruising with nothing committed.

        ``keep_heading`` preserves the dead-reckoned line of travel, for when
        the planner is re-armed mid-run rather than started afresh.
        """
        self.state = CRUISE
        self._committed = None
        self._commit_elapsed = 0.0
        self._halt_elapsed = 0.0
        self._last_angular = 0.0
        self._reversed_distance = 0.0
        self._history.clear()
        self._last_progress_clock = self._clock
        self._rotation_since_progress = 0.0
        self._turn_span = [0.0, 0.0, 0.0]
        self._turn_goal = None
        self._turn_elapsed = 0.0
        self._last_ahead = None
        self._turn_side = 0.0
        self._turn_side_until = float('-inf')
        if not keep_heading:
            self._heading_offset = 0.0
            # Take wherever the rover is pointing now as the new course,
            # rather than the direction it was pointing when the node came up.
            self._yaw_ref = self._yaw

    # ------------------------------------------------------------------
    # primitive machinery
    # ------------------------------------------------------------------
    def primitives(self):
        """Every manoeuvre the rover is willing to consider this cycle."""
        cfg = self.config
        out = [Primitive('FORWARD', cfg.forward_speed, 0.0, 'forward')]
        radii = cfg.arc_radii
        if self.course_is_goal and not cfg.goal_arcs:
            radii = ()
        for radius in radii:
            angular = min(cfg.max_arc_angular, cfg.maneuver_speed / radius)
            out.append(Primitive(f'ARC_LEFT_{radius:g}',
                                 cfg.maneuver_speed, angular, 'forward'))
            out.append(Primitive(f'ARC_RIGHT_{radius:g}',
                                 cfg.maneuver_speed, -angular, 'forward'))
        out.append(Primitive('PIVOT_LEFT', 0.0, cfg.pivot_speed, 'pivot'))
        out.append(Primitive('PIVOT_RIGHT', 0.0, -cfg.pivot_speed, 'pivot'))
        out.append(Primitive('REVERSE', -cfg.reverse_speed, 0.0, 'reverse'))
        out.append(Primitive('REVERSE_LEFT', -cfg.reverse_speed,
                             cfg.pivot_speed * 0.5, 'reverse'))
        out.append(Primitive('REVERSE_RIGHT', -cfg.reverse_speed,
                             -cfg.pivot_speed * 0.5, 'reverse'))
        return out

    def evaluate(self, primitive, points):
        """Sweep the footprint along ``primitive`` and measure what it buys.

        Returns the distance and rotation achieved before the body first
        touches anything, and the tightest clearance seen on the way. Stopping
        at the first collision is the point: a manoeuvre is only worth what
        the rover can execute of it before it has to stop again.
        """
        cfg = self.config
        poses = rollout(primitive.linear, primitive.angular, cfg.horizon,
                        cfg.sample_dt)
        free_dist = 0.0
        free_rot = 0.0
        min_clear = float('inf')
        blocked_at = None
        previous = poses[0]
        # Points already inside the margin where the rover stands. Held to a
        # different test (see PlannerConfig.margin_escape): they may stay
        # inside the margin, but must not get closer to the true body.
        intruders = None
        if cfg.margin_escape and points.shape[0]:
            inside = self.footprint.contains(points, inflated=True)
            if inside.any():
                intruders = points[inside]
                intruder_start = self.footprint.clearances(intruders)
                points = points[~inside]
        for index in range(1, poses.shape[0]):
            pose = poses[index]
            if self.footprint.collides(points, tuple(pose)):
                blocked_at = index
                break
            if intruders is not None:
                now = self.footprint.clearances(intruders, tuple(pose))
                if np.any((now <= 0.0) | (now < intruder_start - 0.005)):
                    blocked_at = index
                    break
            clearance = self.footprint.min_clearance(points, tuple(pose),
                                                     inflated=True)
            if intruders is not None:
                # Inside the margin is zero inflated clearance; reporting it
                # keeps "scrapes past" checks honest.
                clearance = 0.0
            min_clear = min(min_clear, clearance)
            free_dist += math.hypot(pose[0] - previous[0], pose[1] - previous[1])
            free_rot += abs(normalise_angle(pose[2] - previous[2]))
            previous = pose
        if blocked_at is None and min_clear == float('inf'):
            min_clear = cfg.max_consider_range
        return Evaluation(primitive, free_dist, free_rot, min_clear,
                          blocked_at, poses)

    def score(self, evaluation, target_heading, must_clear=False,
              allow_reverse=True):
        """Rate a feasible manoeuvre; sets ``feasible`` and ``reason``.

        ``must_clear`` is set when the planner has halted because the lane
        ahead is short. A forward manoeuvre then has to actually get the rover
        out -- see the check below.
        """
        cfg = self.config
        primitive = evaluation.primitive

        if primitive.kind == 'reverse' and not allow_reverse:
            evaluation.reason = ('reverse only when nothing else works'
                                 if cfg.reverse_only_when_boxed else
                                 f'already gave up '
                                 f'{self._reversed_distance:.2f}m; turn instead')
            return evaluation

        if (must_clear and primitive.kind == 'forward'
                and abs(primitive.angular) < 0.05):
            # The rover has stopped because something is inside stop_distance,
            # and carrying straight on is the one manoeuvre that cannot be the
            # answer to that -- it spends the last of the clearance and
            # arrives nose to nose with the same obstacle. It scored well only
            # because feasibility asks whether the rover can move, not whether
            # moving helps: the trajectory is swept for a fixed time, so at
            # 0.12 m/s over 3 s it reaches 0.36 m, stops short of a wall
            # 0.45 m away and is never even recorded as blocked. Turning is
            # what gets it out, so the arcs, pivots and reverses stay.
            evaluation.reason = 'straight on is not a way past it'
            return evaluation

        if primitive.kind == 'pivot':
            if evaluation.free_rotation < cfg.min_pivot_rotation:
                evaluation.reason = (
                    f'pivot blocked after '
                    f'{math.degrees(evaluation.free_rotation):.0f}deg')
                return evaluation
        else:
            # What counts as enough progress has to be measured against what
            # this manoeuvre could possibly deliver, not against a single
            # absolute. A reverse at 0.08 m/s simply cannot cover
            # ``min_progress`` within the horizon, and judging it by that
            # figure quietly rules out reversing altogether -- which strands
            # the rover at every dead end while every log still reads normal.
            potential = abs(primitive.linear) * cfg.horizon
            required = min(cfg.min_progress, potential * 0.9)
            if evaluation.free_distance < required:
                evaluation.reason = (f'only {evaluation.free_distance:.2f}m of '
                                     f'{potential:.2f}m free')
                return evaluation
            if must_clear and primitive.kind == 'forward':
                # Reverse is exempt from both of these: backing away is how
                # the rover buys the room that makes a real turn possible, and
                # it increases clearance rather than spending it.
                if evaluation.free_rotation < cfg.min_avoid_rotation:
                    evaluation.reason = (
                        f'only turns '
                        f'{math.degrees(evaluation.free_rotation):.0f}deg; '
                        f'not a way past')
                    return evaluation
                if evaluation.min_clearance < cfg.min_escape_clearance:
                    evaluation.reason = (f'scrapes past with '
                                         f'{evaluation.min_clearance:.2f}m')
                    return evaluation

        evaluation.feasible = True
        # Where the body would be pointing once the manoeuvre has run as far
        # as it can; alignment is judged there, not at the start.
        end_index = (evaluation.blocked_at - 1 if evaluation.blocked_at
                     else evaluation.poses.shape[0] - 1)
        end_yaw = evaluation.poses[max(end_index, 0)][2]
        alignment = abs(normalise_angle(target_heading - end_yaw))

        progress = evaluation.free_distance
        if primitive.kind == 'pivot':
            # A pivot buys no ground, so credit it for the rotation it can
            # complete instead, or it always loses to any forward option.
            progress = min(evaluation.free_rotation, math.pi) * 0.12

        score = (cfg.weight_progress * progress
                 + cfg.weight_clearance * min(evaluation.min_clearance, 1.5)
                 - cfg.weight_alignment * alignment
                 - cfg.weight_turn * abs(primitive.angular))
        if primitive.kind == 'reverse':
            score -= cfg.weight_reverse
        score -= cfg.weight_switch * abs(primitive.angular - self._last_angular)
        evaluation.score = score
        return evaluation

    # ------------------------------------------------------------------
    # the cycle
    # ------------------------------------------------------------------
    def plan(self, points, dt=0.1, executed=True, yaw=None):
        """Decide what to do about ``points``, an (N, 2) array in the body frame.

        Wraps the decision in the bookkeeping that has to happen exactly once
        per cycle: dead-reckoning how far the rover has turned off its
        original line, and noticing when it has spent too long unable to drive
        anywhere at all.

        ``executed`` says whether the command actually reached the wheels. It
        must be false whenever something downstream is swallowing the output
        -- shadow mode, a pause, a hand in front of the camera. The rover then
        is not moving, so believing it moved puts the planner's idea of which
        way it is pointing further from the truth every cycle: in a stationary
        shadow run the dead-reckoned heading drifted 89 degrees, and every
        decision after that was aimed relative to a direction the rover was
        not facing.

        ``yaw`` is the measured heading in radians, from the IMU, positive to
        the left. When it is supplied the rover turns to measured headings
        instead of commanding a rate and hoping; when it is not, everything
        falls back to dead reckoning and behaves as it did before. Passing it
        only sometimes is fine -- an IMU that drops out mid-run degrades, it
        does not break.
        """
        self._last_dt = dt
        self._ingest_yaw(yaw, dt, executed)
        stalled = self._check_stall(points, executed)
        decision = stalled if stalled is not None else self._decide(points, dt)
        self._record_motion(points, decision, executed)
        if executed:
            if not self._yaw_fresh:
                # Integrate the command that is about to be executed, not the
                # one just finished, so the offset matches where the rover
                # will actually be pointing when the next scan arrives. With
                # an IMU this is measured instead, in _ingest_yaw.
                self._heading_offset = normalise_angle(
                    self._heading_offset + decision.angular * dt)
            self._advance(decision, dt)
        else:
            # Time still passes -- commit windows and settling must run -- but
            # nothing moved, and a rover that is not being allowed to move is
            # not stuck.
            self._clock += dt
            self._clear_stall_history()
        return decision

    _SIGNATURE_BEARINGS = tuple(math.radians(d) for d in
                                range(-180, 180, 45))

    def _signature(self, points):
        """Room around the body in eight directions: changes if it moves."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.array([free_distance(points, self.footprint, heading=b,
                                       limit=3.0)
                         for b in self._SIGNATURE_BEARINGS])

    def _record_motion(self, points, decision, executed):
        """Keep the samples the stall test looks back over."""
        cfg = self.config
        if not cfg.stall_detect or not executed:
            self._motion.clear()
            return
        self._motion.append((self._clock, self._signature(points),
                             decision.linear, decision.angular, self._yaw))
        while self._motion and (self._clock - self._motion[0][0]
                                > cfg.stall_window):
            self._motion.popleft()

    def _check_stall(self, points, executed):
        """Return a STOP decision if the body is not moving when driven."""
        cfg = self.config
        samples = list(self._motion)
        if (not cfg.stall_detect or not executed or len(samples) < 2
                or samples[-1][0] - samples[0][0]
                < cfg.stall_window - 0.25):
            return None
        linear = [s[2] for s in samples]
        angular = [s[3] for s in samples]
        # Mostly driving one way, allowing the stops between commitments:
        # floor run drive6 hid a 37 s stall behind 1.2 s arcs separated by
        # 0.3 s settles, which a strict "every sample" test never saw.
        forward = sum(v >= 0.05 for v in linear)
        backward = sum(v <= -0.05 for v in linear)
        driving = (max(forward, backward) >= 0.6 * len(linear)
                   and min(forward, backward) == 0)
        turning = self.state == TURN and all(abs(w) > 0.05 for w in angular)
        if not (driving or turning):
            return None
        yaws = [s[4] for s in samples if s[4] is not None]
        turned = (abs(normalise_angle(yaws[-1] - yaws[0]))
                  if len(yaws) >= 2 else 0.0)
        if turning:
            if len(yaws) < 2 or turned > math.radians(3.0):
                return None
        else:
            if turned > math.radians(3.0):
                return None
            sigs = np.array([s[1] for s in samples])
            # Only judge where something is near enough to show movement:
            # in open floor every direction reads the 3 m cap whether the
            # rover moves or not.
            near = (sigs < 2.5).all(axis=0)
            if near.sum() < 2:
                return None
            spread = sigs.max(axis=0) - sigs.min(axis=0)
            if float(spread[near].max()) > cfg.stall_tolerance:
                return None
        # Driven, and nothing moved.
        if self.state == TURN:
            name = 'TURN'
            self._turn_goal = None
            self._turn_cooldown_until = self._clock + cfg.stall_ban
        elif self.state == MANEUVER and self._committed is not None:
            name = self._committed.name
        else:
            name = 'FORWARD'
        self._banned[name] = self._clock + cfg.stall_ban
        self._motion.clear()
        self._committed = None
        self.state = HALT
        self._halt_elapsed = 0.0
        self._last_ahead = None
        # Not moving is not progress, whatever dead reckoning says.
        self._history.clear()
        return Decision(0.0, 0.0, HALT, 'STOP',
                        f'{name} stalled: not moving the rover (scan '
                        f'unchanged for {cfg.stall_window:.0f}s), trying '
                        f'something else',
                        front_distance=self._signature(points)[4])

    def _is_banned(self, name):
        return self._banned.get(name, float('-inf')) > self._clock

    def _ingest_yaw(self, yaw, dt, executed):
        """Take the measured heading and derive everything that follows.

        Called before the decision, so the decision is made against where the
        rover is actually pointing right now rather than where the last
        command should have left it. That distinction is the whole point of
        fitting the IMU: the rover used to turn by commanding a rate for a
        time, and the difference between the turn it asked for and the turn it
        got was invisible to it.
        """
        if yaw is None:
            self._yaw_delta = 0.0
            self._yaw_fresh = False
            return
        self._yaw_fresh = True
        yaw = normalise_angle(yaw)
        if self._yaw_ref is None:
            # First reading defines the line of travel. The rover has no
            # compass and does not need one -- everything is relative to the
            # direction it set out in.
            self._yaw_ref = yaw
            self._yaw = yaw
            self._yaw_delta = 0.0
            self._heading_offset = 0.0
            return
        self._yaw_delta = normalise_angle(yaw - self._yaw)
        self._yaw = yaw
        self._heading_offset = normalise_angle(yaw - self._yaw_ref)
        if not executed:
            # Nothing is being driven, so nothing should be accumulated
            # against the commitment or the stuck detector.
            return
        rotation = abs(self._yaw_delta)
        if self.state == MANEUVER:
            self._commit_rotation += rotation
        self._rotation_since_progress += rotation
        self._track_turn_span(self._yaw_delta)

    def _track_turn_span(self, signed):
        """Net turn since progress, and the extremes it has reached."""
        net = self._turn_span[0] + signed
        self._turn_span = [net, min(self._turn_span[1], net),
                           max(self._turn_span[2], net)]

    def _advance(self, decision, dt):
        """Dead-reckon where the commanded twist will put the rover.

        Open loop, with no encoders to correct it, so this is only ever used
        for questions where drift does not matter: how far off the original
        line the rover is, and whether it has moved at all lately.
        """
        x, y, yaw = self._pose
        if self.has_imu:
            # With a measured heading the translation is at least integrated
            # along the direction the body is really pointing, which is the
            # larger of the two errors here. The distance is still commanded
            # rather than measured -- there are no encoders -- so this stays
            # a rough estimate, used only for "has it moved at all lately".
            yaw = self._heading_offset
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
        if decision.linear < 0.0:
            self._reversed_distance += abs(decision.linear) * dt
        elif decision.linear > 0.0:
            # Any ground made forwards means the retreat served its purpose.
            self._reversed_distance = 0.0
        # With an IMU these two are accumulated from the measured turn in
        # _ingest_yaw instead, so that a commitment ends on the rotation the
        # rover actually made and the stuck detector counts real turning.
        if not self._yaw_fresh:
            if self.state == MANEUVER:
                self._commit_rotation += abs(decision.angular) * dt
            self._rotation_since_progress += abs(decision.angular) * dt
            self._track_turn_span(decision.angular * dt)
        if (self.config.scaled_hold_check and decision.linear < 0.0
                and self._reversed_distance > self.config.max_backoff):
            # Reversing past max_backoff happens only when nothing else is
            # possible, and it is not getting anywhere: it must not read as
            # progress, or a boxed-in rover creeping backwards is never
            # reported stuck. This pose exists only to answer "has it
            # moved", so the creep is simply not added to it.
            x, y = self._pose[0], self._pose[1]
        self._pose = [x, y, normalise_angle(yaw)]
        self._clock += dt
        self._history.append((self._clock, x, y))
        while (self._history and self._clock - self._history[0][0]
               > self.config.stuck_window):
            self._history.popleft()
        if self._recent_displacement() >= self.config.stuck_distance:
            self._last_progress_clock = self._clock
            self._rotation_since_progress = 0.0
            self._turn_span = [0.0, 0.0, 0.0]

    def _begin_commit(self, primitive, target_heading):
        """Note how far this commitment is meant to turn before it expires.

        Only turns on the spot are limited this way. A driving manoeuvre is
        going somewhere as well as turning, so cutting it short at the heading
        would leave the rover stopped mid-arc beside the obstacle it was
        rounding.
        """
        self._commit_rotation = 0.0
        if primitive.kind == 'pivot' and abs(primitive.angular) > 1e-9:
            # A little past the target, so the last degree does not need
            # another whole cycle to arrive.
            self._commit_rotation_goal = abs(
                normalise_angle(target_heading)) + self.config.heading_deadband
        else:
            self._commit_rotation_goal = float('inf')

    # ------------------------------------------------------------------
    # turning to a measured heading
    # ------------------------------------------------------------------
    def _turns_available(self):
        """Report whether an IMU turn may be started this cycle."""
        return (self.config.use_imu_turns and self.has_imu
                and self._clock >= self._turn_cooldown_until)

    def _pivot_clearance(self, points, bearing, step=0.05):
        """Return how far the body can turn on the spot towards ``bearing``.

        Turning in place sweeps the corners through a circle of radius 0.372 m
        while the body is only 0.25 m half-width, so a rover that fits where
        it stands does not necessarily fit turned forty degrees. Every
        intermediate angle is checked, not just the destination: what stops a
        turn is usually something the corner meets on the way round.
        """
        bearing = normalise_angle(bearing)
        if abs(bearing) < 1e-9:
            return 0.0
        direction = 1.0 if bearing > 0.0 else -1.0
        steps = max(1, int(math.ceil(abs(bearing) / step)))
        cleared = 0.0
        for index in range(1, steps + 1):
            angle = direction * min(abs(bearing), index * step)
            if self.footprint.collides(points, (0.0, 0.0, angle)):
                return cleared
            cleared = abs(angle)
        return cleared

    def _begin_turn(self, bearing, reason):
        """Commit to turning ``bearing`` radians, measured by the IMU."""
        self.state = TURN
        self._committed = None
        self._turn_goal = normalise_angle(self._yaw + bearing)
        self._turn_initial = normalise_angle(bearing)
        self._turn_reason = reason
        self._turn_elapsed = 0.0
        self._last_angular = math.copysign(self.config.pivot_speed, bearing)
        self._note_turn_side(bearing)
        cfg = self.config
        if (self.course_is_goal and cfg.goal_detour_commit
                and self._yaw is not None
                and abs(normalise_angle(self.desired_bearing - bearing))
                > cfg.detour_min_offset):
            self._detour = (normalise_angle(self._yaw + bearing),
                            self._clock + cfg.detour_time)

    def _note_turn_side(self, angular):
        """Remember which way the rover is working round, for the hold."""
        if abs(angular) < 1e-9:
            return
        self._turn_side = 1.0 if angular > 0.0 else -1.0
        self._turn_side_until = self._clock + self.config.turn_direction_hold

    def _side_held(self):
        """Return +1/-1 while other-way pivots are refused, else 0."""
        cfg = self.config
        if not cfg.hold_turn_direction or self._clock >= self._turn_side_until:
            return 0.0
        return self._turn_side

    def _turn_command(self, error):
        """Return the angular rate that closes ``error`` without overshooting.

        Proportional, floored so it cannot stall inside the ESC deadband, and
        capped at the normal pivot speed so a large turn is no more violent
        than any other manoeuvre. With ``turn_profile`` the cap also falls
        as sqrt(2 * decel * error), the fastest rate that can still be shed
        before the target.
        """
        cfg = self.config
        ceiling = cfg.pivot_speed
        if cfg.turn_profile:
            ceiling = min(ceiling, math.sqrt(2.0 * cfg.turn_decel * abs(error)))
        magnitude = min(ceiling, max(cfg.turn_min_speed,
                                     cfg.turn_gain * abs(error)))
        magnitude = max(magnitude, cfg.turn_min_speed)
        return math.copysign(magnitude, error)

    def _turn_arrived(self, error):
        """Report whether the turn is done, allowing for rotation in flight.

        The body keeps turning for a moment after the command drops: one
        cycle of latency plus the ESC and gearbox lag. With ``turn_profile``
        the measured rate times ``turn_lead_time`` is counted as already
        achieved, so the stop is commanded in time to land inside the
        tolerance instead of a cycle late.
        """
        cfg = self.config
        if abs(error) <= cfg.turn_tolerance:
            return True
        if not cfg.turn_profile or self._last_dt <= 0.0:
            return False
        rate = self._yaw_delta / self._last_dt
        if rate * error <= 0.0:
            return False
        return abs(error) - abs(rate) * cfg.turn_lead_time <= cfg.turn_tolerance

    def _abandon_turn(self, reason, ahead):
        """Stop turning and go back to planning, without retrying at once."""
        self._turn_goal = None
        self.state = HALT
        self._halt_elapsed = 0.0
        self._last_angular = 0.0
        self._turn_cooldown_until = self._clock + self.config.turn_cooldown
        return Decision(0.0, 0.0, HALT, 'STOP', reason, front_distance=ahead)

    def _continue_turn(self, points, ahead, dt):
        """Drive the committed turn towards its heading, or end it.

        Returns None once the turn is over, so the caller falls through to
        planning from a fresh, stationary scan -- which is the whole sequence
        the rover is meant to follow: stop, decide where, turn exactly there,
        look again, go.
        """
        cfg = self.config
        self._turn_elapsed += dt
        error = self.turn_remaining
        if error is None:
            # The IMU dropped out mid-turn. Open-loop turning towards a
            # heading it can no longer measure is exactly the guesswork this
            # was fitted to remove, so it stops and re-plans from the scan.
            return self._abandon_turn('IMU lost mid-turn, re-planning', ahead)

        if self._turn_arrived(error):
            self._turn_goal = None
            self._last_angular = 0.0
            self.state = HALT
            self._halt_elapsed = 0.0
            self._last_ahead = None
            return None

        if self._turn_elapsed >= cfg.turn_timeout:
            return self._abandon_turn(
                f'turn stalled {math.degrees(error):+.0f}deg short after '
                f'{self._turn_elapsed:.0f}s: wheels slipping or something '
                f'against the body', ahead)

        # The room is re-checked every cycle, because the turn takes seconds
        # and people walk about. Only the rotation still to go is checked --
        # what the body has already swept through, it has already survived.
        reachable = self._pivot_clearance(points, error)
        if reachable < abs(error) - cfg.turn_tolerance:
            if cfg.turn_shorten_when_blocked:
                # Stop short where the body still fits, keeping what has
                # been turned so far. Only abandon outright when there is
                # nothing left to sweep at all.
                usable = reachable - cfg.turn_clearance_margin
                if usable > cfg.turn_tolerance:
                    self._turn_goal = normalise_angle(
                        self._yaw + math.copysign(usable, error))
                    error = math.copysign(usable, error)
                else:
                    self._turn_goal = None
                    self._last_angular = 0.0
                    self.state = HALT
                    self._halt_elapsed = 0.0
                    self._last_ahead = None
                    return None
            else:
                return self._abandon_turn(
                    f'turn to {math.degrees(self._turn_initial):+.0f}deg '
                    f'blocked with {math.degrees(error):+.0f}deg still to go',
                    ahead)

        angular = self._turn_command(error)
        return Decision(0.0, angular, TURN,
                        'TURN_LEFT' if angular > 0.0 else 'TURN_RIGHT',
                        f'{self._turn_reason}: '
                        f'{math.degrees(error):+.0f}deg to go of '
                        f'{math.degrees(self._turn_initial):+.0f}',
                        gap=self._last_gap, front_distance=ahead,
                        turn_remaining=error)

    def _clear_stall_history(self):
        """Forget the stall, so the next cycle is judged on its own merits."""
        self._history.clear()
        self._last_progress_clock = self._clock
        self._rotation_since_progress = 0.0
        self._turn_span = [0.0, 0.0, 0.0]

    def _recent_displacement(self):
        """Return how far the rover has got from where it was a window ago."""
        if len(self._history) < 2:
            return float('inf')
        oldest = self._history[0]
        return max(math.hypot(x - oldest[1], y - oldest[2])
                   for _, x, y in self._history)

    def _is_stuck(self):
        """Decide whether the rover is going nowhere with no prospect of it.

        Two distinct failures, and both must be caught. Either it has turned
        more than a full circle without covering ground -- it has looked
        everywhere there is to look and nothing was open -- or it has not
        moved and is barely turning either, which is a rover wedged in a
        corner. A rover partway through a deliberate turn matches neither.
        """
        cfg = self.config
        if self._clock - self._last_progress_clock < cfg.stuck_window:
            return False
        rotation = self._rotation_since_progress
        if (rotation >= cfg.max_search_rotation
                or rotation <= cfg.min_search_rotation):
            return True
        if cfg.detect_hunting:
            # A third failure: swinging back and forth over the same few
            # degrees. Plenty of rotation, almost none of it net -- the
            # heading never leaves a narrow band. Neither test above sees it,
            # and in a sealed box it ran for 28 s before the full-circle
            # test finally tripped.
            span = self._turn_span[2] - self._turn_span[1]
            return (rotation >= cfg.hunting_rotation
                    and span <= cfg.hunting_span)
        return False

    def _decide(self, points, dt):
        """Produce the decision itself; see :meth:`plan`."""
        cfg = self.config
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if points.size:
            keep = np.hypot(points[:, 0], points[:, 1]) <= cfg.max_consider_range
            points = points[keep]

        ahead = free_distance(points, self.footprint, heading=0.0,
                              limit=cfg.max_consider_range)
        # Used to hold off the course correction until the rover is properly
        # past whatever it went round, rather than still beside it.
        if ahead >= cfg.clear_distance:
            self._clear_for += dt
        else:
            self._clear_for = 0.0

        # A turn owns the rover until it reaches its heading, is blocked, or
        # times out. It comes first because nothing else should be able to
        # interrupt a half-completed turn: that is precisely the dithering
        # -- look left, think better of it, go right -- that this replaces.
        if self.state == TURN:
            decision = self._continue_turn(points, ahead, dt)
            if decision is not None:
                return decision

        if self.state == MANEUVER:
            self._commit_elapsed += dt
            decision = self._continue_maneuver(points, ahead)
            if decision is not None:
                return decision

        if self.state == CRUISE:
            if ahead > cfg.stop_distance and not self._is_banned('FORWARD'):
                return self._cruise(points, ahead)
            self.state = HALT
            self._halt_elapsed = 0.0

        if self.state == HALT:
            self._halt_elapsed += dt
            if not self._settled(ahead, dt):
                return Decision(0.0, 0.0, HALT, 'STOP',
                                f'obstacle at {ahead:.2f}m, settling before plan',
                                front_distance=ahead)
            return self._choose(points, ahead, dt)

        if self.state == TRAPPED:
            # Keep re-testing: whatever boxed the rover in may walk away.
            if ahead > cfg.clear_distance:
                self.state = CRUISE
                # The stall history is about the box it was in, not about the
                # open floor it is now looking at; keeping it would re-trap
                # the rover on its first cycle of freedom.
                self._clear_stall_history()
                return Decision(cfg.forward_speed, 0.0, CRUISE, 'FORWARD',
                                'path reopened', front_distance=ahead)
            return self._choose(points, ahead, dt)

        return self._choose(points, ahead, dt)

    def _detour_bearing(self, points):
        """Body bearing of the committed detour, or None if there is none.

        Clears the detour once the lane straight towards the goal is open,
        or when it has run its time, or without a heading to hold it by.
        """
        cfg = self.config
        if self._detour is None:
            return None
        world, until = self._detour
        if (not self.has_imu or self._clock > until
                or free_distance(points, self.footprint,
                                 heading=self.desired_bearing,
                                 limit=cfg.detour_clear + 0.5)
                >= cfg.detour_clear):
            self._detour = None
            return None
        return normalise_angle(world - self._yaw)

    def _steer_bearing(self, points):
        """Where to aim: the committed detour if there is one, else goal."""
        detour = (self._detour_bearing(points) if self.course_is_goal
                  else None)
        return self.desired_bearing if detour is None else detour

    def _partial_turn_is_useful(self, points, amount, bearing):
        """May a turn stop at ``amount`` short of ``bearing``?

        A full turn always may. One that stops short must leave the nose
        facing room to drive, or it is just a turn into the next obstacle:
        drive9 swung 115 of a wanted 135 deg between blocks, ended facing
        one 0.10 m away, turned back, and repeated that for 25 s.
        """
        cfg = self.config
        if amount >= abs(bearing) - cfg.turn_tolerance:
            return True
        end = math.copysign(amount, bearing)
        return (free_distance(points, self.footprint, heading=end,
                              limit=1.0) >= cfg.stop_distance + 0.10)

    def _goal_turn(self, points, ahead, gap=None):
        """Turn on the spot towards the goal, if that is worth doing.

        Picks the open bearing nearest the goal (the same body-width sweep
        that ranks openings everywhere else), and turns to it with the gyro
        if it is at least goal_turn_angle off the nose and brings the
        heading at least goal_turn_gain closer to the goal. Returns the
        TURN decision, or None to carry on as normal.
        """
        cfg = self.config
        if not (cfg.goal_turns and self._turns_available()):
            return None
        if self._detour_bearing(points) is not None:
            return None
        goal = normalise_angle(self.desired_bearing)
        if abs(goal) < cfg.goal_turn_angle:
            return None
        bearing, reach = nearest_open_heading(
            points, self.footprint, preferred=goal,
            needed=cfg.goal_needed_reach, limit=cfg.goal_reach_limit)
        bearing = normalise_angle(bearing)
        if abs(bearing) < cfg.goal_turn_angle:
            return None
        if reach <= cfg.stop_distance + 0.15:
            return None
        if (abs(normalise_angle(goal - bearing))
                > abs(goal) - cfg.goal_turn_gain):
            return None
        held = self._side_held()
        reachable = self._pivot_clearance(points, bearing)
        if held and bearing * held < 0.0 and reachable < abs(bearing) - cfg.turn_tolerance:
            return None
        amount = min(abs(bearing), max(0.0, reachable
                                       - cfg.turn_clearance_margin))
        if amount < cfg.turn_min_angle:
            return None
        if not self._partial_turn_is_useful(points, amount, bearing):
            return None
        self._begin_turn(math.copysign(amount, bearing),
                         f'goal {math.degrees(goal):+.0f}deg off, '
                         f'{reach:.2f}m open at '
                         f'{math.degrees(bearing):+.0f}deg')
        return Decision(0.0, self._turn_command(bearing), TURN, 'GOAL_TURN',
                        self._turn_reason, gap=gap if gap is not None
                        else self._last_gap, front_distance=ahead,
                        turn_remaining=math.copysign(amount, bearing))

    def _settled(self, ahead, dt):
        """Decide whether the rover has been still long enough to plan.

        'fixed' is the original timer. 'scan' accepts as soon as the lane
        ahead reads the same on two consecutive scans and the gyro shows no
        rotation; without a gyro it also wants twice the minimum time, as it
        has nothing but the scans to say the body has stopped.
        """
        cfg = self.config
        previous, self._last_ahead = self._last_ahead, ahead
        if self._halt_elapsed >= cfg.settle_time:
            return True
        if cfg.settle_mode != 'scan' or self._halt_elapsed < cfg.settle_min_time:
            return False
        if previous is None or abs(ahead - previous) > cfg.settle_range_tolerance:
            return False
        if self.has_imu:
            return abs(self._yaw_delta) / max(dt, 1e-3) <= cfg.settle_yaw_rate
        return self._halt_elapsed >= 2.0 * cfg.settle_min_time

    def _cruise(self, points, ahead):
        """Drive on, and steer back onto the original line of travel.

        Avoiding something leaves the rover pointing wherever the detour
        finished, and with nothing to pull it back it wanders off down that
        new heading -- it goes round the chair and then keeps going sideways
        across the room. Getting back on course is therefore an explicit part
        of cruising, not an afterthought.

        The way back is chosen the same way every other manoeuvre is: propose
        the candidates, sweep the whole body along each one against the scan,
        and take the best that survives. So the correction can be a gentle
        curve while still driving, or a turn on the spot when curving is
        blocked, and it inherits the same collision guarantee as everything
        else. The earlier version tried a single fixed-gain curve and gave up
        whenever the direct bearing was not clear for a metre, which in a room
        with furniture in it meant almost never.
        """
        cfg = self.config
        # Back on open floor: the corner the turn hold was for is behind us.
        self._turn_side_until = float('-inf')
        error = self.desired_bearing
        straight = Decision(cfg.forward_speed, 0.0, CRUISE, 'FORWARD',
                            f'lane clear for {ahead:.2f}m',
                            front_distance=ahead)
        if (not cfg.restore_heading) or abs(error) < cfg.realign_threshold:
            self._last_angular = 0.0
            return straight
        if self.course_is_goal:
            if self._detour_bearing(points) is not None:
                self._last_angular = 0.0
                return Decision(cfg.forward_speed, 0.0, CRUISE, 'FORWARD',
                                f'lane clear for {ahead:.2f}m; holding the '
                                f'detour until the way to the goal opens',
                                front_distance=ahead)
            decision = self._goal_turn(points, ahead)
            if decision is not None:
                return decision
        if (self.course_is_goal and cfg.goal_turn_when_behind
                and abs(error) > cfg.realign_max_error):
            # A goal is not a course that can be abandoned: adopting the
            # current heading would drive straight away from it, and since
            # the goal bearing is recomputed every cycle the reset would not
            # even stick. Turn towards it, measured if possible, as far as
            # the body can sweep; otherwise fall through to the candidate
            # search below, which scores against the goal bearing.
            if self._turns_available():
                reachable = self._pivot_clearance(points, error)
                goal = min(abs(error),
                           max(0.0, reachable - cfg.turn_clearance_margin))
                if goal >= cfg.turn_min_angle:
                    self._begin_turn(math.copysign(goal, error),
                                     f'goal {math.degrees(error):+.0f}deg '
                                     f'behind, turning to face it')
                    return Decision(0.0, self._turn_command(error), TURN,
                                    'GOAL_TURN', self._turn_reason,
                                    gap=self._last_gap, front_distance=ahead,
                                    turn_remaining=math.copysign(goal, error))
        elif abs(error) > cfg.realign_max_error:
            # Too far round to be a correction. Take where it is pointing now
            # as the course; otherwise the rover spends the run turning away
            # from an obstacle and then turning straight back into it.
            self._heading_offset = 0.0
            self._yaw_ref = self._yaw
            self._last_angular = 0.0
            return Decision(cfg.forward_speed, 0.0, CRUISE, 'FORWARD',
                            f'lane clear for {ahead:.2f}m; '
                            f'{math.degrees(error):+.0f}deg off is a turn-around, '
                            f'not a correction -- taking this as the new course',
                            front_distance=ahead)
        # Only correct with room to spare. Immediately past an obstacle there
        # is always a little space in its direction, and correcting into it
        # hauls the rover back into the thing it has just got round.
        if ahead < cfg.clear_distance or self._clear_for < cfg.realign_settle:
            self._last_angular = 0.0
            return straight

        # And only once the old course is at least as open as the way the
        # rover is already pointing. Having gone round a box to the right, the
        # box is now on the left -- which is exactly where the course lies --
        # and turning back into it is how the rover ended up nose against the
        # obstacle it had just cleared. Sweeping the candidates cannot catch
        # this on its own: the trajectories only reach 36 cm, so a box half a
        # metre away is beyond the horizon and every candidate looks fine.
        # Capping at clear_distance means a wide-open lane ahead does not set
        # an impossible bar for the course to beat.
        course_clear = free_distance(points, self.footprint, heading=error,
                                     limit=cfg.max_consider_range)
        if (course_clear < cfg.clear_distance
                or course_clear < cfg.realign_room_ratio * ahead):
            self._last_angular = 0.0
            return Decision(cfg.forward_speed, 0.0, CRUISE, 'FORWARD',
                            f'lane clear for {ahead:.2f}m, holding heading: '
                            f'course bearing only {course_clear:.2f}m clear',
                            front_distance=ahead)

        # Reverse is never a way back onto course, so it is not offered.
        candidates = [candidate for candidate in self.primitives()
                      if candidate.kind != 'reverse']
        evaluations = [self.score(self.evaluate(candidate, points), error)
                       for candidate in candidates]
        feasible = [ev for ev in evaluations if ev.feasible]
        if not feasible:
            self._last_angular = 0.0
            return straight

        feasible.sort(key=lambda ev: ev.score, reverse=True)
        chosen = feasible[0].primitive
        if abs(chosen.angular) < 1e-9:
            self._last_angular = 0.0
            return straight

        # If getting back on course means turning on the spot, turn to the
        # heading rather than spinning for a while. Coming back onto the
        # original line is the one manoeuvre where the target is known to the
        # degree, so guessing at it is pure waste.
        if (chosen.kind == 'pivot' and self._turns_available()
                and abs(error) >= cfg.turn_min_angle):
            self._begin_turn(error, f'{ahead:.2f}m clear, returning to course')
            return Decision(0.0, self._turn_command(error), TURN,
                            'REALIGN_TURN', self._turn_reason,
                            evaluations=evaluations, gap=self._last_gap,
                            front_distance=ahead, turn_remaining=error)

        # Commit it like any other manoeuvre. Re-deciding every cycle picked
        # a different arc each time -- five in half a second -- because the
        # candidates score within noise of each other, and the rover wobbled
        # instead of turning.
        self.state = MANEUVER
        self._committed = chosen
        self._commit_elapsed = 0.0
        self._begin_commit(chosen, error)
        self._last_angular = chosen.angular
        return Decision(chosen.linear, chosen.angular, MANEUVER,
                        f'REALIGN_{chosen.name}',
                        f'{ahead:.2f}m clear, turning '
                        f'{math.degrees(error):+.0f}deg back onto course',
                        evaluations=evaluations, gap=self._last_gap,
                        front_distance=ahead)

    def _continue_maneuver(self, points, ahead):
        """Hold the committed manoeuvre while it is still valid."""
        cfg = self.config
        primitive = self._committed
        if primitive is None:
            self.state = CRUISE
            return None
        if (self._commit_rotation >= self._commit_rotation_goal
                or self._commit_elapsed >= cfg.commit_time):
            self._committed = None
            self._halt_elapsed = 0.0
            self._last_ahead = None
            if ahead > cfg.clear_distance:
                self.state = CRUISE
            elif (cfg.replan_while_moving and primitive.kind == 'forward'
                  and ahead > cfg.stop_distance):
                # The arc has run out but nothing is close: choose the next
                # one now, from this scan, without stopping. A scan taken on
                # a gentle arc is barely smeared; the reason for planning
                # from rest is a scan taken while pivoting.
                self.state = MANEUVER
                return self._choose(points, ahead)
            else:
                self.state = HALT
            return None
        # Re-check every cycle: the world moves, and a committed manoeuvre
        # that has become unsafe must be abandoned immediately, not at the end
        # of its commit window.
        evaluation = self.evaluate(primitive, points)
        needed = cfg.min_progress
        if cfg.scaled_hold_check:
            # Same scaling score() applies: a reverse at 0.025 m/s can only
            # ever cover 7.5 cm, so holding it to 40% of min_progress (8.8
            # cm) dropped every reverse one cycle after choosing it.
            needed = min(cfg.min_progress,
                         abs(primitive.linear) * cfg.horizon * 0.9)
        still_good = (evaluation.free_rotation >= cfg.min_pivot_rotation * 0.4
                      if primitive.kind == 'pivot'
                      else evaluation.free_distance >= needed * 0.4)
        # Holding a manoeuvre for commit_time is what stops the rover
        # dithering, but a straight run is the one commitment that must not
        # outlive its justification. It is chosen while the lane is clear, and
        # if the lane closes below stop_distance before the commitment expires
        # then carrying on defeats the entire purpose of stopping. Turns are
        # exempt: an arc around an obstacle legitimately has very little room
        # straight ahead the whole way round.
        if (primitive.kind == 'forward' and abs(primitive.angular) < 0.05
                and ahead <= cfg.stop_distance):
            still_good = False
        if not still_good:
            self._committed = None
            self.state = HALT
            self._halt_elapsed = 0.0
            return Decision(0.0, 0.0, HALT, 'STOP',
                            f'{primitive.name} no longer clear, re-planning',
                            front_distance=ahead)
        return Decision(primitive.linear, primitive.angular, MANEUVER,
                        primitive.name,
                        f'holding {primitive.name} '
                        f'({cfg.commit_time - self._commit_elapsed:.1f}s left)',
                        gap=self._last_gap, front_distance=ahead)

    def _choose(self, points, ahead, dt=0.1):
        """Evaluate every primitive and commit to the best feasible one."""
        cfg = self.config
        # Openings are judged against the direction the rover set out in, not
        # simply straight ahead, so an avoidance that has swung it 40 degrees
        # off course still prefers the opening that leads back on course.
        gaps = find_gaps(points, self.required_gap_width,
                         max_range=cfg.gap_search_range)
        # Openings are ranked by where they actually lead, which needs the
        # scan and the body: an opening the rover cannot travel through is
        # not a way out, however wide its mouth.
        gap = best_gap(gaps, preferred_heading=self.desired_bearing,
                       footprint=self.footprint, points=points,
                       heading_weight=cfg.gap_heading_weight,
                       width_weight=cfg.gap_width_weight,
                       reach_weight=cfg.gap_reach_weight,
                       forward_arc=cfg.gap_forward_arc)
        self._last_gap = gap
        # Where to aim. Decided by sweeping bearings and measuring how far the
        # body could actually travel along each, rather than by taking the
        # middle of a detected opening. Openings have to be inferred from pairs
        # of returns, and in a room of chairs there are often none at all: with
        # nothing to aim at the planner fell back on straight ahead -- the one
        # bearing already known to be blocked -- whereupon the scoring
        # preferred whichever manoeuvre turned least, and the rover nudged into
        # the obstacle a few degrees at a time and reversed back out. The sweep
        # always has an answer, and because it measures with the body's own
        # width it reports room only where the rover actually fits.
        if self.course_is_goal:
            target_heading, target_reach = nearest_open_heading(
                points, self.footprint, preferred=self._steer_bearing(points),
                needed=cfg.goal_needed_reach, limit=cfg.goal_reach_limit)
        else:
            target_heading, target_reach = best_heading(
                points, self.footprint, preferred=self.desired_bearing,
                arc=cfg.gap_forward_arc, step=cfg.heading_step,
                limit=cfg.gap_search_range,
                reach_weight=cfg.gap_reach_weight,
                heading_weight=cfg.gap_heading_weight)
        self._target_reach = target_reach

        must_clear = ahead <= cfg.stop_distance
        spent = self._reversed_distance >= cfg.max_backoff

        # Stopped in front of something, with the scan reporting a bearing
        # that genuinely leads somewhere: turn to face it and then drive. This
        # is the sequence the rover is supposed to follow, and until the IMU
        # was fitted it could not be expressed -- a turn was a rate held for a
        # commit window, so "point 47 degrees left" was not something the
        # planner could ask for. Now it is, and it is preferred over arcing
        # because an arc towards an opening is a compromise between turning
        # and making ground, and next to an obstacle the turning is the part
        # that matters.
        #
        # Every condition here is a reason not to: too small a turn is better
        # absorbed by an arc, a bearing that leads nowhere is not worth facing,
        # and a turn the body cannot sweep through is not available at all. Any
        # of them and it falls through to the full evaluation below, which can
        # still arc, reverse or give up.
        held = self._side_held()
        if must_clear and self._turns_available():
            bearing = normalise_angle(target_heading)
            if held and bearing * held < 0.0:
                # The best bearing has swapped sides. If the body can only
                # get part of the way round to it, turning would undo the
                # turn just made for a fraction of the gain -- the corner
                # see-saw -- so the primitives below, filtered by the same
                # hold, decide instead. If it can sweep the whole way to an
                # opening that leads somewhere, that is not a see-saw, it is
                # the way out: refusing it sent the rover 225 degrees the
                # long way round in the full mission simulation.
                reachable = self._pivot_clearance(points, bearing)
                if reachable < abs(bearing) - cfg.turn_tolerance:
                    bearing = 0.0
            wanted = abs(bearing)
            # Turn as far towards the opening as the body can actually sweep,
            # not all or nothing. Demanding the whole angle be clear meant
            # that in a corner -- where the corners of a 55x50 cm body can
            # only swing twenty-odd degrees before meeting a wall -- the turn
            # was refused and the rover fell back on the old open-loop pivots.
            # Those re-decide their direction every cycle, so it swung left,
            # was stopped, swung right, was stopped, and stayed wedged in the
            # corner for the rest of the run. A part of the turn, committed
            # and held, gets the body round in stages: each stage ends facing
            # nearer the opening than it started, and the direction cannot
            # flip midway because the turn owns the rover until it finishes.
            reachable = self._pivot_clearance(points, bearing)
            goal = min(wanted, max(0.0, reachable - cfg.turn_clearance_margin))
            if (cfg.back_off_to_turn and wanted >= cfg.turn_min_angle
                    and target_reach > cfg.stop_distance
                    and goal < wanted - cfg.turn_tolerance
                    and self._reversed_distance < cfg.max_backoff
                    and not self._is_banned('REVERSE')
                    and free_distance(points, self.footprint, reverse=True,
                                      limit=1.0) >= 0.15):
                # The opening is there but the corners would hit something
                # before the body faces it: too close to turn. A real reason
                # to reverse -- back off a little, then turn the whole way.
                # Turning part-way instead left the rover facing a block,
                # pivoting back, and looping (simulated block field, and
                # what drive7 looked like on the floor).
                back = Primitive('REVERSE', -cfg.reverse_speed, 0.0, 'reverse')
                self.state = MANEUVER
                self._committed = back
                self._commit_elapsed = 0.0
                self._begin_commit(back, 0.0)
                self._last_angular = 0.0
                return Decision(back.linear, 0.0, MANEUVER, 'BACK_OFF_TO_TURN',
                                f'opening {math.degrees(bearing):+.0f}deg off '
                                f'but only {math.degrees(reachable):.0f}deg '
                                f'of turn clear here: backing off to turn',
                                gap=gap, front_distance=ahead)
            if (wanted >= cfg.turn_min_angle
                    and target_reach > cfg.stop_distance
                    and goal >= cfg.turn_min_angle
                    and (not self.course_is_goal
                         or self._partial_turn_is_useful(points, goal,
                                                         bearing))):
                partial = '' if goal >= wanted - cfg.turn_tolerance else (
                    f' (as far as {math.degrees(goal):.0f}deg for now)')
                self._begin_turn(
                    math.copysign(goal, bearing),
                    f'obstacle at {ahead:.2f}m, {target_reach:.2f}m of room '
                    f'{math.degrees(bearing):+.0f}deg off the nose{partial}')
                return Decision(0.0, self._turn_command(bearing), TURN,
                                'TURN_LEFT' if bearing > 0.0 else 'TURN_RIGHT',
                                self._turn_reason, gap=gap,
                                front_distance=ahead,
                                turn_remaining=math.copysign(goal, bearing))

        if self.course_is_goal:
            decision = self._goal_turn(points, ahead, gap=gap)
            if decision is not None:
                return decision

        def assess(allow_reverse):
            return [self.score(self.evaluate(primitive, points),
                               target_heading, must_clear, allow_reverse)
                    for primitive in self.primitives()
                    if not self._is_banned(primitive.name)]

        boxed_only = cfg.reverse_only_when_boxed
        evaluations = assess(allow_reverse=not spent and not boxed_only)
        feasible = [ev for ev in evaluations if ev.feasible]
        if cfg.reject_short_straight and not must_clear:
            # Just outside stop_distance -- typically right after backing off
            # -- straight on scores best because it travels furthest, then
            # crosses stop_distance a few centimetres later and halts again:
            # forward, stop, reverse, forward, for minutes. A straight run
            # that cannot last its own commit window is not offered.
            room = ahead - cfg.stop_distance
            short = room < cfg.forward_speed * cfg.commit_time
            others = [ev for ev in feasible if ev.primitive.name != 'FORWARD']
            if short and others and len(others) < len(feasible):
                for ev in feasible:
                    if ev.primitive.name == 'FORWARD':
                        ev.feasible = False
                        ev.reason = (f'straight on reaches stop_distance in '
                                     f'{room / cfg.forward_speed:.1f}s')
                feasible = others
        if held:
            # Refuse pivots the other way while working round one way,
            # unless that would leave nothing at all to do.
            def same_way(evs):
                return [ev for ev in evs
                        if not (ev.primitive.kind == 'pivot'
                                and ev.primitive.angular * held < 0.0)]
            keep = same_way(feasible)
            if not keep and spent and not boxed_only:
                # The only way left is to undo the turn. Backing off further
                # to make room for it is the better trade, so reverse comes
                # back before the hold is given up.
                evaluations = assess(allow_reverse=True)
                feasible = [ev for ev in evaluations if ev.feasible]
                keep = same_way(feasible)
            if keep and len(keep) < len(feasible):
                for ev in feasible:
                    if ev not in keep:
                        ev.feasible = False
                        ev.reason = 'holding the other turn direction'
                feasible = keep
        if not feasible and (spent or boxed_only):
            # Withholding reverse is meant to force a turn, not to strand
            # the rover. If refusing it leaves nothing at all, it comes
            # back.
            evaluations = assess(allow_reverse=True)
            feasible = [ev for ev in evaluations if ev.feasible]

        # "Some manoeuvre is feasible" is not the same as "there is a way
        # on": a rover can find a pivot or a 20 cm shuffle every single cycle
        # and still be going nowhere, so the displacement it has actually
        # achieved is what decides whether it is stuck.
        if not feasible or self._is_stuck():
            self.state = TRAPPED
            self._committed = None
            self._last_angular = 0.0
            reason = ('no feasible manoeuvre: boxed in on all sides'
                      if not feasible else
                      f'no progress in {cfg.stuck_window:.0f}s despite '
                      f'{len(feasible)} feasible manoeuvres: boxed in')
            # Give the rover a fresh window before judging it again. Reporting
            # TRAPPED means commanding zero, commanding zero means it does not
            # move, and not moving is what the stuck detector is looking for --
            # so without this the first stall becomes permanent, and the only
            # way out is the lane ahead opening past clear_distance. An escape
            # behind it or beside it would never be taken, which is what was
            # seen on the floor: three different arrangements, one frozen
            # state. Next cycle it will try the best thing it can see; if that
            # still gets it nowhere, it lands back here a window later.
            self._clear_stall_history()
            return Decision(0.0, 0.0, TRAPPED, 'STOP', reason,
                            evaluations=evaluations, gap=gap,
                            front_distance=ahead)

        feasible.sort(key=lambda ev: ev.score, reverse=True)
        chosen = feasible[0]
        primitive = chosen.primitive

        if primitive.name == 'FORWARD' and ahead > cfg.clear_distance:
            self.state = CRUISE
            self._committed = None
            self._last_angular = 0.0
            return Decision(primitive.linear, 0.0, CRUISE, 'FORWARD',
                            f'lane reopened, {ahead:.2f}m clear',
                            evaluations=evaluations, gap=gap,
                            front_distance=ahead)

        self.state = MANEUVER
        self._committed = primitive
        self._commit_elapsed = 0.0
        self._begin_commit(primitive, target_heading)
        self._last_angular = primitive.angular
        if primitive.kind == 'pivot':
            self._note_turn_side(primitive.angular)
        reason = self._explain(chosen, gap)
        return Decision(primitive.linear, primitive.angular, MANEUVER,
                        primitive.name, reason, evaluations=evaluations,
                        gap=gap, front_distance=ahead)

    def _explain(self, chosen, gap):
        """Put the decision in words a human can check against the room."""
        primitive = chosen.primitive
        parts = []
        if primitive.kind == 'pivot':
            parts.append(f'turning on the spot, '
                         f'{math.degrees(chosen.free_rotation):.0f}deg clear')
        elif primitive.kind == 'reverse':
            parts.append(f'backing off {chosen.free_distance:.2f}m to make room')
        else:
            parts.append(f'{chosen.free_distance:.2f}m free along this arc')
        if gap is not None and math.isfinite(gap.width):
            parts.append(f'aiming at a {gap.width:.2f}m opening '
                         f'{math.degrees(gap.centre_angle):+.0f}deg off the nose '
                         f'(body needs {self.required_gap_width:.2f}m)')
        elif gap is not None:
            parts.append('open space ahead')
        parts.append(f'clearance {chosen.min_clearance:.2f}m')
        return '; '.join(parts)

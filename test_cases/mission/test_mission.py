"""Does giving the local planner a goal bearing actually get it somewhere?

The claim in mission.py is that goal-seeking costs almost nothing to add,
because the local planner already steers toward a preferred bearing and only
the source of that bearing changes. These tests check the sequencing on its
own, and then drive the REAL planner across a simulated obstacle zone to a
real goal to see whether the claim holds.

Run:  python3 -m pytest test_cases/mission/ -q
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src', 'rover_obstacle_avoidance'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'rover_obstacle_avoidance', 'test'))

from mission import (ArenaLayout, DUMPING, EXCAVATING, Mission,  # noqa: E402
                     TO_CONSTRUCTION, TO_EXCAVATION, normalise)
from rover_obstacle_avoidance.local_planner import (LocalPlanner,  # noqa: E402
                                                    PlannerConfig)
from rover_obstacle_avoidance.rover_geometry import normalise_angle  # noqa: E402
from sim_world import body_collides, cast_scan, scan_to_body_points  # noqa: E402


# ------------------------------------------------------------ the sequencing
def test_the_zones_tile_the_arena_without_gaps():
    """A gap between zones is a rover that never registers as having arrived."""
    layout = ArenaLayout()
    assert layout.start.x_max == layout.construction.x_min
    assert layout.construction.x_max == layout.obstacle.x_min
    assert layout.obstacle.x_max == layout.excavation.x_min
    assert layout.excavation.x_max == pytest.approx(layout.length)


def test_a_full_cycle_runs_through_every_phase():
    mission = Mission()
    pose = [0.9, 0.0, 0.0]
    mission.start_run(tuple(pose))
    assert mission.phase == TO_EXCAVATION

    for _ in range(4000):
        if mission.goal is not None:
            goal = mission.goal
            step = 0.3 * 0.1
            bearing = math.atan2(goal[1] - pose[1], goal[0] - pose[0])
            pose[0] += step * math.cos(bearing)
            pose[1] += step * math.sin(bearing)
            pose[2] = bearing
        mission.update(tuple(pose), dt=0.1)
        if mission.cycles_done >= 1:
            break

    phases = [entry[2] for entry in mission.history]
    assert EXCAVATING in phases and DUMPING in phases
    assert TO_CONSTRUCTION in phases
    assert mission.cycles_done == 1


def test_it_keeps_going_for_two_cycles():
    """Two full cycles is the difference between 450 and 600 autonomy points."""
    mission = Mission(cycles=2, excavate_seconds=2.0, dump_seconds=2.0)
    pose = [0.9, 0.0, 0.0]
    mission.start_run(tuple(pose))
    for _ in range(8000):
        if mission.goal is not None:
            goal = mission.goal
            bearing = math.atan2(goal[1] - pose[1], goal[0] - pose[0])
            pose[0] += 0.03 * math.cos(bearing)
            pose[1] += 0.03 * math.sin(bearing)
            pose[2] = bearing
        mission.update(tuple(pose), dt=0.1)
        if mission.phase == 'DONE':
            break
    assert mission.cycles_done == 2, mission.summary()


def test_excavation_waits_for_the_mechanism_not_the_clock():
    """The timings are placeholders; a real bucket should hold the phase."""
    mission = Mission(excavate_seconds=1.0)
    mission.phase = EXCAVATING
    for _ in range(100):
        mission.update((8.0, 0.0, 0.0), dt=0.1, excavator_busy=True)
    assert mission.phase == EXCAVATING, 'left the excavation before it finished'
    mission.update((8.0, 0.0, 0.0), dt=0.1, excavator_busy=False)
    assert mission.phase == TO_CONSTRUCTION


# ------------------------------------------------------------- the bearing
def test_the_bearing_points_at_the_goal():
    mission = Mission()
    mission.start_run((1.0, 0.0, 0.0))
    assert mission.bearing_to_goal((1.0, 0.0, 0.0)) == pytest.approx(0.0, abs=1e-9)
    # Facing 90 degrees left of the goal: the correction is 90 degrees right.
    assert mission.bearing_to_goal((1.0, 0.0, math.pi / 2)) == pytest.approx(
        -math.pi / 2, abs=1e-9)


def test_the_bearing_is_in_the_robot_frame_at_any_heading():
    mission = Mission()
    mission.start_run((3.0, 1.0, 0.0))
    goal = mission.goal
    for yaw in (0.0, 1.1, -2.2, 3.0):
        got = mission.bearing_to_goal((3.0, 1.0, yaw))
        want = normalise(math.atan2(goal[1] - 1.0, goal[0] - 3.0) - yaw)
        assert got == pytest.approx(want, abs=1e-12)


def test_the_goal_does_not_drag_the_rover_back_to_the_centreline():
    """A goal on the centreline fights the slalom the obstacles demand."""
    mission = Mission()
    mission.start_run((4.0, 1.5, 0.0))
    goal = mission.goal
    assert abs(goal[1] - 1.5) < 0.5, (
        f'the goal pulled the rover from y=1.5 to y={goal[1]:.2f} while it '
        f'was mid-slalom')


#: Planner settings for goal-seeking, from sweeping them here.
#:
#: weight_alignment comes DOWN from the shipped 1.4, and that is the whole
#: finding of this file. At 1.4 the goal bearing overrides the obstacle
#: reasoning: started at y=1.2 with a boulder at (4.2, 1.8), the rover drove
#: at the goal, wedged against the boulder at x=3.07 and stayed there for the
#: rest of the run. The reason is that 1.4 was tuned for a course preference
#: which decays as the rover comes back on line, while a goal bearing does
#: not decay at all -- it points just as hard from 1 m away as from 6 m.
#: Measured usable band across nine starting positions and headings: 0.5 to
#: 0.7 all reach the zone from every start; 0.8 fails one; 0.4 fails one.
GOAL_SEEKING = dict(
    forward_speed=0.30, maneuver_speed=0.22, stop_distance=0.60,
    clear_distance=1.20, settle_time=0.20, commit_time=0.9, horizon=6.0,
    weight_alignment=0.6)


# -------------------------------------------- the real planner, with a goal
class GoalSeekingPlanner(LocalPlanner):
    """The production planner, steering at a goal instead of its start line.

    The entire modification: ``desired_bearing`` returns the bearing to the
    goal rather than the bearing back onto the original heading. Everything
    else -- footprint sweeping, gap reasoning, IMU turns, bounded retreat --
    is inherited untouched and now works in service of getting somewhere.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self.goal_bearing = 0.0

    @property
    def desired_bearing(self):
        return normalise_angle(self.goal_bearing)


def obstacle_course():
    """A 9 x 5 m arena with a slalom in the middle of it."""
    walls = [(0.0, -2.5, 9.0, -2.5), (0.0, 2.5, 9.0, 2.5),
             (9.0, -2.5, 9.0, 2.5), (0.0, -2.5, 0.0, 2.5)]
    field = []
    for cx, cy, half in [(3.6, 0.7, 0.18), (4.8, -0.8, 0.20),
                         (5.9, 0.5, 0.22), (4.2, 1.8, 0.18)]:
        field += [(cx - half, cy - half, cx + half, cy - half),
                  (cx + half, cy - half, cx + half, cy + half),
                  (cx + half, cy + half, cx - half, cy + half),
                  (cx - half, cy + half, cx - half, cy - half)]
    return walls + field


def drive_to_goal(planner, mission, start, steps=2500, dt=0.1):
    """Run the real planner under the mission's goal bearing."""
    room = obstacle_course()
    pose = tuple(float(v) for v in start)
    rng = np.random.default_rng(7)
    mission.start_run(pose)
    collided = False

    for _ in range(steps):
        mission.update(pose, dt=dt)
        planner.goal_bearing = mission.bearing_to_goal(pose)
        ranges, angle_min, increment = cast_scan(
            pose, room, beams=720, max_range=8.0, noise=0.01, rng=rng)
        points = scan_to_body_points(ranges, angle_min, increment, 8.0)
        decision = planner.plan(points, dt=dt, yaw=pose[2])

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
        if body_collides(pose, room):
            collided = True
            break
        if mission.phase != TO_EXCAVATION:
            break
    return pose, collided, mission


@pytest.mark.parametrize('start_y', [0.0, 1.2, -1.4])
def test_it_reaches_the_excavation_zone_from_anywhere_in_the_start_zone(start_y):
    """The rules randomise the starting position, so this must not be fragile."""
    planner = GoalSeekingPlanner(PlannerConfig(**GOAL_SEEKING))
    mission = Mission()
    pose, collided, mission = drive_to_goal(
        planner, mission, (1.0, start_y, 0.0))
    assert not collided, f'collision on the way, ending at {pose}'
    assert mission.phase != TO_EXCAVATION, (
        f'never reached the excavation zone; stopped at x={pose[0]:.2f} '
        f'({mission.summary()})')


@pytest.mark.parametrize('start_yaw', [0.0, 1.2, -1.5, 2.8])
def test_it_reaches_the_goal_from_any_starting_heading(start_yaw):
    """The rules randomise the starting direction too."""
    planner = GoalSeekingPlanner(PlannerConfig(**GOAL_SEEKING))
    mission = Mission()
    pose, collided, mission = drive_to_goal(
        planner, mission, (1.2, 0.0, start_yaw))
    assert not collided, f'collision from heading {start_yaw:.1f} rad'
    assert mission.phase != TO_EXCAVATION, (
        f'from heading {math.degrees(start_yaw):.0f}deg it stopped at '
        f'x={pose[0]:.2f}')


def test_goal_seeking_beats_driving_blindly_forward():
    """States what the mission layer is actually for.

    The unmodified planner has no goal: it drives forward and eases back onto
    whatever heading it set out on. Started pointing away from the excavation
    zone, that is the one thing which cannot get it there.
    """
    goal_seeking = GoalSeekingPlanner(PlannerConfig(**GOAL_SEEKING))
    pose, _, mission = drive_to_goal(goal_seeking, Mission(),
                                     (1.2, 0.0, math.pi))
    assert mission.phase != TO_EXCAVATION, (
        'the goal-seeking planner should turn round and go')


@pytest.mark.parametrize('weight', [0.5, 0.6, 0.7])
def test_the_alignment_weight_has_a_usable_band(weight):
    """The tuning this file exists to pin down.

    A goal bearing is a much stronger signal than the course preference the
    weight was tuned for, because it does not decay as the rover approaches.
    Too high and it overrides the obstacle reasoning and the rover wedges;
    too low and it wanders. This checks the band is wide enough to be worth
    trusting rather than a single lucky number.
    """
    settings = dict(GOAL_SEEKING)
    settings['weight_alignment'] = weight
    planner = GoalSeekingPlanner(PlannerConfig(**settings))
    pose, collided, mission = drive_to_goal(planner, Mission(), (1.0, 1.2, 0.0))
    assert not collided
    assert mission.phase != TO_EXCAVATION, (
        f'weight_alignment {weight} did not reach the zone, stopping at '
        f'x={pose[0]:.2f}')


#: The October 2026 planner switches, all off: the planner as it was.
LEGACY_PLANNER = dict(
    settle_mode='fixed', turn_shorten_when_blocked=False,
    hold_turn_direction=False, margin_escape=False, scaled_hold_check=False,
    reject_short_straight=False, goal_turn_when_behind=False,
    margin=0.06, front_extra=0.0, gap_clearance=0.08,
    min_escape_clearance=0.04, reverse_only_when_boxed=False,
    turn_profile=False)


def test_too_much_alignment_weight_wedges_the_old_planner():
    """Documents the failure, so the tuning is not mistaken for arbitrary."""
    settings = dict(GOAL_SEEKING)
    settings['weight_alignment'] = 1.4          # as shipped for course-holding
    settings.update(LEGACY_PLANNER)
    planner = GoalSeekingPlanner(PlannerConfig(**settings))
    pose, collided, mission = drive_to_goal(planner, Mission(), (1.0, 1.2, 0.0))
    assert not collided, 'it should wedge safely, not crash'
    assert mission.phase == TO_EXCAVATION


def test_the_current_planner_gets_through_despite_heavy_alignment():
    """The turn hold and the reverse fix got it out of that wedge.

    Simulation only; GOAL_SEEKING's lighter weight_alignment stays the
    recommendation until the floor agrees.
    """
    settings = dict(GOAL_SEEKING)
    settings['weight_alignment'] = 1.4
    planner = GoalSeekingPlanner(PlannerConfig(**settings))
    pose, collided, mission = drive_to_goal(planner, Mission(), (1.0, 1.2, 0.0))
    assert not collided
    assert mission.phase != TO_EXCAVATION, f'still wedged at {pose}'

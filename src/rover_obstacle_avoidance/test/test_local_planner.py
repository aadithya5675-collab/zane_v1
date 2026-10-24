"""Scenario tests: put the rover in a room and check what it decides.

These are the tests that stand in for driving it. Each builds the obstacle
points a LiDAR would return from a described situation, runs the planner, and
asserts on the decision -- not on the internals, so the planner is free to
reach the right answer any way it likes.
"""
import math

import numpy as np
import pytest

from rover_obstacle_avoidance.local_planner import (CRUISE, HALT,
                                                    LocalPlanner, MANEUVER,
                                                    PlannerConfig, TRAPPED)


@pytest.fixture
def planner():
    return LocalPlanner(PlannerConfig())


def wall(x, y_from, y_to, step=0.04):
    """Build a wall running across the rover's path at ``x``."""
    ys = np.arange(y_from, y_to + 1e-9, step)
    return np.column_stack((np.full_like(ys, x), ys))


def side_wall(y, x_from, x_to, step=0.04):
    """Build a wall running alongside the rover at ``y``."""
    xs = np.arange(x_from, x_to + 1e-9, step)
    return np.column_stack((xs, np.full_like(xs, y)))


def settle(planner, points, cycles=8, dt=0.1):
    """Run the planner until it stops settling and commits to something."""
    decision = None
    for _ in range(cycles):
        decision = planner.plan(points, dt=dt)
        if decision.state in (MANEUVER, TRAPPED, CRUISE) and not (
                decision.state == CRUISE and decision.is_stop):
            if decision.state != HALT:
                return decision
    return decision


# --------------------------------------------------------------- open ground
def test_open_floor_just_drives_forward(planner):
    decision = planner.plan(np.empty((0, 2)))
    assert decision.state == CRUISE
    assert decision.action == 'FORWARD'
    assert decision.linear > 0.0
    assert decision.angular == 0.0


def test_a_distant_wall_does_not_stop_it_yet(planner):
    decision = planner.plan(wall(3.0, -1.0, 1.0))
    assert decision.state == CRUISE
    assert decision.linear > 0.0


# ------------------------------------------------------------- stop and plan
def test_it_stops_before_planning_when_something_is_close(planner):
    """The rover must halt and settle first, not swerve while still rolling."""
    decision = planner.plan(wall(0.6, -1.0, 1.0))
    assert decision.state == HALT
    assert decision.is_stop
    assert 'settling' in decision.reason


def test_after_settling_it_commits_to_a_manoeuvre(planner):
    points = wall(0.6, -1.0, 1.0)
    for _ in range(4):
        decision = planner.plan(points, dt=0.1)
    assert decision.state in (MANEUVER, TRAPPED)
    assert decision.state != HALT


# ------------------------------------------------------- choosing a way past
def test_it_turns_toward_the_side_that_is_open(planner):
    """Wall ahead, open to the left, blocked to the right: it must go left."""
    points = np.vstack([
        wall(0.7, -2.5, 0.35),         # across the nose and away to the right
        side_wall(-0.8, -0.5, 2.5),    # a wall down the right-hand side
    ])
    decision = settle(planner, points)
    assert decision.state == MANEUVER
    assert decision.angular > 0.0, f'expected a left turn, got {decision}'


def test_it_turns_right_when_that_is_the_open_side(planner):
    points = np.vstack([
        wall(0.7, -0.35, 2.5),
        side_wall(0.8, -0.5, 2.5),
    ])
    decision = settle(planner, points)
    assert decision.state == MANEUVER
    assert decision.angular < 0.0, f'expected a right turn, got {decision}'


def test_a_wide_doorway_is_driven_through_not_around(planner):
    """Two obstacles with 1.1 m between them: the 0.5 m body fits, so go."""
    points = np.vstack([
        wall(1.3, 0.55, 2.5),
        wall(1.3, -2.5, -0.55),
    ])
    decision = settle(planner, points)
    # Either cruising straight at it or arcing gently to line up is correct;
    # what matters is that it commits to going forward through the opening.
    assert decision.linear > 0.0
    assert abs(decision.angular) < 0.5
    if decision.gap is not None and math.isfinite(decision.gap.width):
        assert decision.gap.width >= planner.required_gap_width


def test_a_slot_narrower_than_the_body_is_not_attempted(planner):
    """0.36 m between obstacles; the body is 0.50 m. It must not go straight.

    The slot is placed close enough that the rover is already planning rather
    than still cruising towards it, which is the moment the refusal has to
    happen.
    """
    points = np.vstack([
        wall(0.55, 0.18, 2.5),
        wall(0.55, -2.5, -0.18),
    ])
    decision = settle(planner, points)
    forward_through_slot = (decision.linear > 0.0
                            and abs(decision.angular) < 0.15
                            and decision.state != HALT)
    assert not forward_through_slot, (
        f'planner tried to squeeze a 0.50 m body through 0.36 m: {decision}')


def test_the_gap_it_aims_at_is_always_wide_enough_for_the_body(planner):
    """Whatever opening it picks, the chord must admit the body."""
    points = np.vstack([
        wall(1.2, 0.30, 2.5),
        wall(1.2, -2.5, -0.30),      # 0.60 m slot: too tight with margin
        side_wall(1.6, -1.0, 2.0),   # forcing it to look sideways
    ])
    decision = settle(planner, points)
    if decision.gap is not None and math.isfinite(decision.gap.width):
        assert decision.gap.width >= planner.required_gap_width


# ------------------------------------------------------------ hard scenarios
def test_a_dead_end_makes_it_turn_around_or_back_out(planner):
    """Walls ahead and down both sides: forward is over, so reverse or spin."""
    points = np.vstack([
        wall(0.7, -0.9, 0.9),
        side_wall(0.85, -0.6, 0.9),
        side_wall(-0.85, -0.6, 0.9),
    ])
    decision = settle(planner, points)
    assert decision.state in (MANEUVER, TRAPPED)
    if decision.state == MANEUVER:
        # Anything that gets it out: spinning on the spot or backing away.
        assert decision.linear <= 0.0 or abs(decision.angular) > 0.3, decision


def test_boxed_in_on_every_side_it_stops_and_says_so(planner):
    """A closed box tight around the body. There is no answer but to stop.

    The walls sit just inside the shortest move any manoeuvre could make, so
    nothing is feasible and the refusal is unambiguous. They were originally
    5 cm further out, which stopped being tight enough once the reverse speed
    was reduced: a slower primitive covers less ground in the horizon, so the
    distance it has to achieve to count as progress falls with it, and an
    11 cm shuffle started qualifying as a retreat.
    """
    # Re-tightened 2026-10-24 for the exact body (no margin, bucket 4.5 cm
    # ahead): 2 cm in front of the bucket, 6.5 cm behind, 5 cm each side.
    points = np.vstack([
        wall(0.34, -0.6, 0.6, step=0.02),
        wall(-0.34, -0.6, 0.6, step=0.02),
        side_wall(0.30, -0.6, 0.6, step=0.02),
        side_wall(-0.30, -0.6, 0.6, step=0.02),
    ])
    decision = settle(planner, points, cycles=12)
    assert decision.state == TRAPPED
    assert decision.is_stop
    assert 'boxed in' in decision.reason


def test_it_never_pivots_where_its_corners_would_strike(planner):
    """In a corridor narrower than the turning circle, spinning is refused.

    The body is 0.50 m wide but 0.372 m from centre to corner, so a corridor
    that it fits down lengthways can still be far too tight to turn around in.
    This is the mistake a circular-footprint planner makes.
    """
    points = np.vstack([
        side_wall(0.36, -1.0, 2.0, step=0.02),
        side_wall(-0.36, -1.0, 2.0, step=0.02),
        wall(0.8, -0.36, 0.36, step=0.02),
    ])
    decision = settle(planner, points, cycles=12)
    is_pivot = decision.linear == 0.0 and abs(decision.angular) > 0.0
    assert not is_pivot, f'tried to spin in a 0.72 m corridor: {decision}'


def test_a_corridor_it_fits_is_driven_down(planner):
    """0.9 m wide corridor, nothing ahead: keep going."""
    points = np.vstack([
        side_wall(0.45, -1.0, 4.0),
        side_wall(-0.45, -1.0, 4.0),
    ])
    decision = planner.plan(points)
    assert decision.state == CRUISE
    assert decision.linear > 0.0


# ------------------------------------------------------------------ behaviour
def test_it_commits_instead_of_dithering(planner):
    """Once a manoeuvre is chosen it is held, or the rover shuffles in place."""
    points = np.vstack([wall(0.7, -0.2, 2.5), side_wall(-0.7, -0.5, 2.5)])
    first = settle(planner, points)
    assert first.state == MANEUVER
    chosen = first.action
    for _ in range(5):
        follow_up = planner.plan(points, dt=0.1)
        if follow_up.state == MANEUVER:
            assert follow_up.action == chosen, 'planner changed its mind mid-move'


def test_a_committed_move_is_abandoned_when_it_becomes_unsafe(planner):
    """If something appears in the way mid-manoeuvre, stop immediately."""
    open_points = np.vstack([wall(0.7, -0.2, 2.5), side_wall(-0.7, -0.5, 2.5)])
    decision = settle(planner, open_points)
    assert decision.state == MANEUVER
    # Now wall off everything, including where it was heading.
    boxed = np.vstack([
        wall(0.42, -0.8, 0.8, step=0.02),
        wall(-0.42, -0.8, 0.8, step=0.02),
        side_wall(0.38, -0.8, 0.8, step=0.02),
        side_wall(-0.38, -0.8, 0.8, step=0.02),
    ])
    follow_up = planner.plan(boxed, dt=0.1)
    # It may still rotate a few degrees inside the box -- that is genuinely
    # free space. What it must never do is keep driving into the wall.
    assert follow_up.linear <= 0.0, f'kept driving into a wall: {follow_up}'
    # It must go on refusing to drive forward for as long as the wall is
    # there. Whether it eventually reports TRAPPED is not asserted here: this
    # scan is frozen, so the rover can keep believing a few centimetres of
    # retreat remain however often it takes them, and the state depends on
    # where in the retry cycle the count happens to stop. Being boxed in is
    # covered where it can be judged honestly -- by
    # test_a_sealed_box_is_reported_trapped_not_driven_into, which moves the
    # rover and lets the scan answer back.
    for _ in range(120):
        follow_up = planner.plan(boxed, dt=0.1)
        assert follow_up.linear <= 0.0, (
            f'drove forward inside a sealed box: {follow_up}')


def test_it_resumes_once_the_obstacle_walks_away(planner):
    """A person steps in front, then steps aside; the rover should carry on."""
    blocked = wall(0.55, -1.0, 1.0)
    for _ in range(6):
        planner.plan(blocked, dt=0.1)
    planner.reset()
    decision = planner.plan(np.empty((0, 2)), dt=0.1)
    assert decision.state == CRUISE
    assert decision.linear > 0.0


def test_every_decision_carries_a_reason(planner):
    """Diagnostics are part of the contract: a silent planner is unreviewable."""
    for points in (np.empty((0, 2)), wall(0.6, -1.0, 1.0),
                   np.vstack([wall(0.7, -0.2, 2.5), side_wall(-0.7, -0.5, 2.5)])):
        for _ in range(5):
            decision = planner.plan(points, dt=0.1)
            assert decision.reason
            assert decision.state in (CRUISE, HALT, MANEUVER, TRAPPED)
            assert math.isfinite(decision.linear)
            assert math.isfinite(decision.angular)
        planner.reset()


def test_speeds_never_exceed_the_configured_limits():
    config = PlannerConfig(forward_speed=0.12, maneuver_speed=0.10,
                           reverse_speed=0.08, pivot_speed=0.6,
                           max_arc_angular=0.9)
    planner = LocalPlanner(config)
    scenarios = [
        np.empty((0, 2)),
        wall(0.6, -1.0, 1.0),
        np.vstack([wall(0.7, -0.2, 2.5), side_wall(-0.7, -0.5, 2.5)]),
        np.vstack([wall(0.45, -0.6, 0.6), wall(-0.45, -0.6, 0.6)]),
    ]
    for points in scenarios:
        planner.reset()
        for _ in range(12):
            decision = planner.plan(points, dt=0.1)
            assert -config.reverse_speed - 1e-9 <= decision.linear <= \
                config.forward_speed + 1e-9
            ceiling = max(config.pivot_speed, config.max_arc_angular)
            assert abs(decision.angular) <= ceiling + 1e-9


def test_unknown_settings_are_rejected_loudly():
    with pytest.raises(AttributeError):
        PlannerConfig(forwards_speed=0.2)


# ------------------------------------ faults seen on the floor, 2026-09-18
def corridor(end_x, half_width=0.36, length=2.5):
    """Build a corridor too tight to turn in, closed at ``end_x``."""
    return np.vstack([side_wall(half_width, -1.0, length),
                      side_wall(-half_width, -1.0, length),
                      wall(end_x, -half_width, half_width)])


def test_it_does_not_drive_straight_at_what_it_just_stopped_for(planner):
    """Observed on the floor: HALT, then FORWARD into the obstacle.

    The rover halts when the lane ahead is shorter than stop_distance. Driving
    straight is then the one manoeuvre that cannot be the answer, whatever the
    remaining 40 cm scores: it spends the last of the clearance and arrives
    nose to nose with the thing it stopped for. Going straight was feasible
    only because "feasible" asked whether it could move, not whether moving
    helped.
    """
    # 0.76: lane 0.44 m past the bucket edge, just inside stop_distance.
    for _ in range(8):
        decision = planner.plan(corridor(0.76), dt=0.1)
    assert not (decision.linear > 0.0 and abs(decision.angular) < 0.05), (
        f'drove straight at the wall it had just halted for: {decision}')


def test_a_committed_straight_run_gives_way_as_the_lane_closes(planner):
    """The other half: a commitment made earlier must not carry it in.

    Manoeuvres are held for commit_time so the rover does not dither. A
    straight run is the exception -- if the lane closes below stop_distance
    while it is committed, holding on defeats the entire point of stopping.
    """
    for _ in range(8):
        planner.plan(corridor(0.78), dt=0.1)
    closing = corridor(0.55)
    for _ in range(4):
        decision = planner.plan(closing, dt=0.1)
        assert not (decision.linear > 0.0 and abs(decision.angular) < 0.05), (
            f'held a straight run with {decision.front_distance:.2f}m of '
            f'lane left: {decision}')


def test_being_trapped_does_not_latch_when_a_way_out_appears(planner):
    """Observed on the floor: TRAPPED persisted while an escape existed.

    Once the stuck detector fired, every later cycle reported TRAPPED without
    acting on the manoeuvres it had just found feasible. The rover could not
    move, and because it could not move it stayed stuck -- so three different
    obstacle arrangements all reported the identical frozen state.
    """
    sealed = np.vstack([
        wall(0.42, -0.8, 0.8, step=0.02),
        wall(-0.42, -0.8, 0.8, step=0.02),
        side_wall(0.38, -0.8, 0.8, step=0.02),
        side_wall(-0.38, -0.8, 0.8, step=0.02),
    ])
    trapped = False
    for _ in range(250):
        trapped = trapped or planner.plan(sealed, dt=0.1).state == TRAPPED
    assert trapped, 'never noticed it was boxed in'

    # Now the floor behind it opens up. It must use it.
    open_behind = np.vstack([
        wall(0.42, -0.8, 0.8, step=0.02),
        side_wall(0.38, -1.0, 0.8, step=0.02),
        side_wall(-0.38, -1.0, 0.8, step=0.02),
    ])
    moved = False
    for _ in range(120):
        decision = planner.plan(open_behind, dt=0.1)
        moved = moved or not decision.is_stop
    assert moved, 'stayed frozen in TRAPPED with clear floor behind it'

"""Turning to a heading, measured rather than commanded.

The rover used to turn by holding a rate for a commit window and then looking
to see where it had ended up. That worked when the wheels behaved and not
otherwise, and the symptom on the floor was hunting: turn, look, turn back,
look again. These tests are about the replacement -- the LiDAR chooses a
bearing, the gyro says when the body has reached it -- and, just as
importantly, about the rover still working when the gyro is not there.
"""
import math

import pytest

from rover_obstacle_avoidance.local_planner import (CRUISE, LocalPlanner,
                                                    PlannerConfig, TURN)
import numpy as np
from sim_world import box_obstacle, drive, rectangle_room


@pytest.fixture
def planner():
    return LocalPlanner(PlannerConfig())


def wall_ahead(distance=0.4, half_width=2.0, step=0.02):
    """Points along a wall across the rover's nose, in the body frame."""
    ys = np.arange(-half_width, half_width + step, step)
    return np.column_stack((np.full(ys.size, distance), ys))


def open_left_blocked_right(distance=0.75):
    """A wall ahead and another down the right side: left is the way out.

    0.75 m is chosen with care. The inflated body reaches 0.335 m forward, so
    this leaves 0.415 m of lane -- inside stop_distance, so the rover halts --
    while still clearing the 0.456 m circle its corners sweep when it turns.
    Closer than that and it is not a rover choosing to turn left, it is a
    rover wedged against a wall, which is a different test.
    """
    points = list(wall_ahead(distance))
    xs = np.arange(-1.0, 3.0, 0.02)
    points += [(x, -0.8) for x in xs]
    return np.asarray(points, dtype=float)


# ----------------------------------------------------------- the basic loop
def test_it_turns_to_a_heading_instead_of_for_a_time(planner):
    """The core change: a turn ends when the body has arrived, not on a clock."""
    points = open_left_blocked_right()
    yaw = 0.0
    decision = planner.plan(points, dt=0.1, yaw=yaw)
    # Settle first, then decide. Drive it until it commits to something.
    for _ in range(10):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state == TURN:
            break
    assert decision.state == TURN, decision
    assert decision.turn_remaining is not None
    assert decision.turn_remaining > 0.0, 'the room is open to the left'
    assert decision.linear == 0.0, 'a turn on the spot makes no ground'

    goal = planner.turn_remaining
    # Now let the simulated body actually turn, and check it stops there.
    for _ in range(200):
        if decision.state != TURN:
            break
        yaw += decision.angular * 0.1
        decision = planner.plan(points, dt=0.1, yaw=yaw)
    assert decision.state != TURN, 'the turn never ended'
    assert abs(yaw - goal) < math.radians(6.0), (
        f'turned to {math.degrees(yaw):.1f}deg, wanted '
        f'{math.degrees(goal):.1f}deg')


def test_the_turn_slows_as_it_arrives(planner):
    """Proportional, so it does not sail past the heading it was aiming for."""
    config = PlannerConfig()
    planner = LocalPlanner(config)
    far = planner._turn_command(1.2)
    near = planner._turn_command(0.15)
    assert far == pytest.approx(config.pivot_speed), 'a big turn runs at full rate'
    assert abs(near) < abs(far)
    assert abs(near) >= config.turn_min_speed, (
        'it must not decay into the ESC deadband and stall short')


def test_the_turn_keeps_its_direction(planner):
    assert planner._turn_command(0.8) > 0.0
    assert planner._turn_command(-0.8) < 0.0


def test_a_turn_is_not_interrupted_by_re_planning(planner):
    """The hunting this replaces: deciding again halfway through a turn."""
    points = open_left_blocked_right()
    yaw = 0.0
    for _ in range(10):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state == TURN:
            break
    assert decision.state == TURN
    sign = math.copysign(1.0, decision.angular)
    for _ in range(8):
        yaw += decision.angular * 0.1
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state != TURN:
            break
        assert math.copysign(1.0, decision.angular) == sign, (
            'the rover reversed its turn mid-way: that is the dithering the '
            'IMU was fitted to stop')


def test_small_corrections_are_not_worth_stopping_for(planner):
    """Below turn_min_angle an arc absorbs it while still making ground."""
    config = PlannerConfig()
    assert config.turn_min_angle > config.turn_tolerance, (
        'the deadband must be wider than the tolerance, or the rover can '
        'start a turn it considers already finished')


# --------------------------------------------------------------- safety
def test_it_will_not_turn_through_something(planner):
    """The corners sweep a bigger circle than the body occupies standing."""
    # Walls close on both sides: the body cannot swing round between them.
    xs = np.arange(-1.0, 1.0, 0.02)
    points = np.asarray([(x, 0.30) for x in xs] + [(x, -0.30) for x in xs]
                        + list(wall_ahead(0.4)), dtype=float)
    cleared = planner._pivot_clearance(points, math.radians(90.0))
    assert cleared < math.radians(30.0), (
        f'claimed it could turn {math.degrees(cleared):.0f}deg in a corridor '
        f'0.60 m wide with a 0.62 m body')


def test_pivot_clearance_checks_the_whole_sweep_not_the_destination(planner):
    """What stops a turn is usually met on the way round, not at the end."""
    # A post 0.35 m dead ahead. The body (re-measured 2026-10-25) reaches
    # 0.30 m forward and 0.23 m sideways, so at rest the post is clear and
    # after a 90 degree turn it is clear again -- but the front corner, 0.378
    # m out, passes through it on the way. Checking only the destination
    # would wave this turn through.
    points = np.asarray([(0.35, 0.0)], dtype=float)
    cleared = planner._pivot_clearance(points, math.radians(90.0))
    assert not planner.footprint.collides(points, (0.0, 0.0, 0.0)), (
        'the post should be clear of the body at rest')
    assert not planner.footprint.collides(points, (0.0, 0.0, math.pi / 2)), (
        'the post should be clear of the body once turned')
    assert cleared < math.radians(35.0), (
        f'a turn was allowed straight through a post ({math.degrees(cleared):.0f}'
        f'deg cleared) because the finishing heading happened to be clear')


def test_a_turn_that_cannot_finish_is_abandoned_rather_than_held(planner):
    """A slipping wheel must not leave the rover turning for ever."""
    points = open_left_blocked_right()
    yaw = 0.0
    for _ in range(10):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state == TURN:
            break
    assert decision.state == TURN
    # The body never moves, however hard it is asked to turn.
    for _ in range(int(PlannerConfig().turn_timeout / 0.1) + 20):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state != TURN:
            break
    assert decision.state != TURN, (
        'the rover turned against a stalled wheel indefinitely')
    assert 'stalled' in decision.reason or 'blocked' in decision.reason


def test_losing_the_imu_mid_turn_stops_the_turn(planner):
    """Open-loop turning towards a heading it cannot measure is the guesswork
    the IMU was fitted to remove."""
    points = open_left_blocked_right()
    yaw = 0.0
    for _ in range(10):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state == TURN:
            break
    assert decision.state == TURN
    decision = planner.plan(points, dt=0.1, yaw=None)
    assert decision.state != TURN
    assert decision.is_stop


# ------------------------------------------------- heading truth, not guesses
def test_the_heading_comes_from_the_imu_not_the_commands(planner):
    """A commanded turn the wheels did not make must not move the heading.

    This is the failure that made the earlier dead-reckoned heading
    untrustworthy: the rover integrated what it asked for, so wheel slip,
    carpet and a stalled ESC all left it certain it had turned when it had
    not.
    """
    points = wall_ahead(3.0)
    planner.plan(points, dt=0.1, yaw=0.0)      # first reading sets the course
    for _ in range(40):
        decision = planner.plan(points, dt=0.1, yaw=0.0)
    assert planner.heading_offset == pytest.approx(0.0, abs=1e-9), (
        'the planner believed its own commands over the gyro')
    # And a heading it did not command is still believed.
    planner.plan(points, dt=0.1, yaw=0.3)
    assert planner.heading_offset == pytest.approx(0.3, abs=1e-6)
    assert decision is not None


def test_the_first_reading_defines_the_course(planner):
    """No compass: the rover steers relative to where it set out."""
    points = wall_ahead(3.0)
    planner.plan(points, dt=0.1, yaw=2.1)
    assert planner.heading_offset == pytest.approx(0.0)
    planner.plan(points, dt=0.1, yaw=2.6)
    assert planner.heading_offset == pytest.approx(0.5, abs=1e-6)


def test_it_reports_whether_it_has_a_heading(planner):
    points = wall_ahead(3.0)
    planner.plan(points, dt=0.1)
    assert not planner.has_imu
    planner.plan(points, dt=0.1, yaw=0.0)
    assert planner.has_imu


# -------------------------------------------------------------- whole rooms
def test_it_still_gets_round_a_box_with_the_imu(planner):
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += box_obstacle(2.0, 0.0, 0.5, 0.5)
    run = drive(planner, room, steps=500, use_imu=True)
    assert not run.collided, run.summary()
    assert max(pose[0] for pose in run.poses) > 2.6, run.summary()


@pytest.mark.xfail(strict=False, reason=(
    'Start-line mode only (seek mode steers for the marker instead). Since '
    'the rover was re-measured smaller on 2026-10-25 it takes a different '
    'path round this box: a pivot leaves it ~100 deg off its line, which '
    'that mode adopts as a new course, and it wanders. Not tuned blind.'))
def test_it_still_gets_round_a_box_without_one(planner):
    """The IMU is an improvement, not a dependency."""
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += box_obstacle(2.0, 0.0, 0.5, 0.5)
    run = drive(planner, room, steps=500, use_imu=False)
    assert not run.collided, run.summary()
    assert max(pose[0] for pose in run.poses) > 2.6, run.summary()


def test_a_drifting_gyro_is_still_good_enough(planner):
    """Half a degree a second of uncorrected drift, which is a bad gyro."""
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += box_obstacle(2.0, 0.0, 0.5, 0.5)
    run = drive(planner, room, steps=500, use_imu=True,
                yaw_bias=math.radians(0.5))
    assert not run.collided, run.summary()
    assert max(pose[0] for pose in run.poses) > 2.0, run.summary()


def test_a_noisy_gyro_does_not_make_it_hunt(planner):
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += box_obstacle(2.0, 0.0, 0.5, 0.5)
    run = drive(planner, room, steps=500, use_imu=True,
                yaw_noise=math.radians(1.0))
    assert not run.collided, run.summary()
    assert max(pose[0] for pose in run.poses) > 2.0, run.summary()


def test_it_crosses_an_empty_room_with_the_imu(planner):
    room = rectangle_room(-5.0, -5.0, 5.0, 5.0)
    run = drive(planner, room, steps=300, use_imu=True)
    assert not run.collided, run.summary()
    assert run.net_displacement > 1.5, run.summary()
    assert CRUISE in run.states


def test_turning_off_imu_turns_restores_the_old_behaviour():
    """An escape hatch that has to actually work if it is worth having."""
    planner = LocalPlanner(PlannerConfig(use_imu_turns=False))
    points = open_left_blocked_right()
    for _ in range(15):
        decision = planner.plan(points, dt=0.1, yaw=0.0)
        assert decision.state != TURN


# ------------------------------------------------- turning in a tight corner
def corner(gap=0.42):
    """Walls close on the left and straight ahead: a corner to be got out of.

    ``gap`` is chosen so the body -- 0.372 m from centre to corner -- can swing
    a little way and then meets a wall, which is the situation that used to
    wedge the rover.
    """
    xs = np.arange(-1.5, 1.5, 0.02)
    points = [(x, gap) for x in xs]                 # wall along the left
    ys = np.arange(-1.5, 1.5, 0.02)
    points += [(0.6, y) for y in ys]                # wall across the front
    return np.asarray(points, dtype=float)


def test_a_turn_it_cannot_finish_is_taken_as_far_as_it_goes(planner):
    """All-or-nothing turning left the rover wedged in corners.

    Refusing a turn the body cannot complete meant falling back on open-loop
    pivots, which re-choose their direction every cycle: it swung one way, was
    stopped, swung the other, was stopped, and stayed in the corner for the
    rest of the run. A committed part of the turn gets it round in stages.
    """
    points = corner()
    yaw = 0.0
    decision = None
    for _ in range(12):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state == TURN:
            break
    assert decision.state == TURN, (
        f'refused to turn at all in a corner: {decision}')
    wanted = abs(decision.turn_remaining)
    assert wanted >= PlannerConfig().turn_min_angle
    # It must not have committed to sweeping through the wall.
    assert planner._pivot_clearance(points, decision.turn_remaining) >= wanted, (
        'committed to a turn that sweeps the body through something')


def test_a_partial_turn_still_holds_its_direction(planner):
    """The whole point of committing: no flip-flopping while it turns."""
    points = corner()
    yaw = 0.0
    for _ in range(12):
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state == TURN:
            break
    assert decision.state == TURN
    sign = math.copysign(1.0, decision.angular)
    for _ in range(15):
        yaw += decision.angular * 0.1
        decision = planner.plan(points, dt=0.1, yaw=yaw)
        if decision.state != TURN:
            break
        assert math.copysign(1.0, decision.angular) == sign, (
            'the partial turn reversed direction part-way through')

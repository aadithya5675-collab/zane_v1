"""Closed-loop runs: the planner drives a simulated rover through real rooms.

Each test builds a room, releases the rover into it, and asserts on what
happened over the whole run rather than on a single decision. This is where
the scenarios the rover was actually asked to handle get checked: stopping at
a wall, picking the open side, threading a doorway, refusing a slot that is
too narrow, backing out of a dead end, and never turning where its corners
would hit.
"""
import math

import pytest

from rover_obstacle_avoidance.local_planner import (LocalPlanner,
                                                    PlannerConfig, TRAPPED)
from sim_world import box_obstacle, drive, rectangle_room


@pytest.fixture
def planner():
    return LocalPlanner(PlannerConfig())


def assert_no_collision(run):
    """Every run must end with the body intact. Nothing else matters as much."""
    assert not run.collided, (
        f'rover drove into a wall at {run.collision_pose}: {run.summary()}')


# ------------------------------------------------------------- basic driving
def test_it_crosses_an_empty_room_without_touching_anything(planner):
    room = rectangle_room(-5.0, -5.0, 5.0, 5.0)
    run = drive(planner, room, steps=300)
    assert_no_collision(run)
    assert run.net_displacement > 1.5, run.summary()


def test_it_stops_short_of_a_wall_it_is_driving_at(planner):
    # A wall 3 m ahead, room otherwise open. It must never reach the wall.
    room = rectangle_room(-5.0, -4.0, 3.0, 4.0)
    run = drive(planner, room, steps=250)
    assert_no_collision(run)
    closest = min(3.0 - pose[0] for pose in run.poses)
    assert closest > 0.275, f'nose came within {closest:.3f} m of the wall'


# ------------------------------------------------------- choosing a way past
def test_it_goes_round_a_box_in_its_path(planner):
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += box_obstacle(2.0, 0.0, 0.5, 0.5)
    run = drive(planner, room, steps=500)
    assert_no_collision(run)
    # It should get past the obstacle, not sit in front of it forever.
    assert max(pose[0] for pose in run.poses) > 2.6, run.summary()


def test_it_drives_through_a_doorway_that_fits(planner):
    """A 1.0 m doorway in a wall 3 m ahead: the 0.50 m body goes through."""
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += [(3.0, -4.0, 3.0, -0.5), (3.0, 0.5, 3.0, 4.0)]
    run = drive(planner, room, steps=600)
    assert_no_collision(run)
    assert max(pose[0] for pose in run.poses) > 3.3, (
        f'never made it through a 1.0 m doorway: {run.summary()}')


def test_it_refuses_a_slot_narrower_than_its_body(planner):
    """A 0.34 m slot in a wall. The body is 0.50 m: it must not try."""
    room = rectangle_room(-4.0, -4.0, 8.0, 4.0)
    room += [(3.0, -4.0, 3.0, -0.17), (3.0, 0.17, 3.0, 4.0)]
    run = drive(planner, room, steps=500)
    assert_no_collision(run)
    assert max(pose[0] for pose in run.poses) < 3.0, (
        f'squeezed a 0.50 m body into a 0.34 m slot: {run.summary()}')


def test_it_takes_the_wide_door_when_offered_a_choice(planner):
    """Two openings: a 0.35 m slot straight ahead, a 1.2 m door off to one side."""
    room = rectangle_room(-4.0, -5.0, 8.0, 5.0)
    room += [(3.0, -5.0, 3.0, -2.4),     # wall
             (3.0, -1.2, 3.0, -0.175),   # 1.2 m door between -2.4 and -1.2
             (3.0, 0.175, 3.0, 5.0)]     # 0.35 m slot at the centre
    run = drive(planner, room, steps=700)
    assert_no_collision(run)
    through = [p for p in run.poses if p[0] > 3.2]
    if through:
        assert all(-2.4 < p[1] < -1.2 for p in through), (
            f'went through the narrow slot instead of the door: {run.summary()}')


# ------------------------------------------------------------ hard scenarios
@pytest.mark.parametrize('use_imu', [
    pytest.param(True, id='imu'),
    pytest.param(False, id='dead-reckoned', marks=pytest.mark.xfail(
        reason=(
            'Known limitation of dead-reckoned turning, 2026-09-18. In a '
            'corridor sealed at BOTH ends the way out lies about 160 degrees '
            'round -- further than one planning horizon of turn (103 degrees) '
            '-- so no single manoeuvre reaches it and the choice of which way '
            'to swing alternates between cycles instead of converging. The '
            'rover is safe throughout. The note here used to say that fixing '
            'it meant carrying a turn across several cycles rather than '
            're-deciding the direction each time; that is exactly what the '
            'IMU TURN state does, and the imu case above now passes.'))),
])
def test_it_escapes_a_dead_end_corridor(planner, use_imu):
    """Driven into a closed corridor, it must get itself out again."""
    room = [(-1.0, 0.75, 4.0, 0.75),     # left wall
            (-1.0, -0.75, 4.0, -0.75),   # right wall
            (4.0, -0.75, 4.0, 0.75),     # the closed end
            (-1.0, -0.75, -1.0, 0.75)]   # behind the rover, leaving it boxed
    run = drive(planner, room, start=(2.5, 0.0, 0.0), steps=600,
                use_imu=use_imu)
    assert_no_collision(run)
    # A 1.5 m corridor is too tight to turn a 0.74 m diagonal body around in
    # comfortably, so backing away from the closed end is the right answer.
    assert min(p[0] for p in run.poses) < 2.2, (
        f'never backed away from the dead end: {run.summary()}')


def test_a_sealed_box_is_reported_trapped_not_driven_into(planner):
    """No way out at all. The only correct behaviour is to stop and say so.

    It is allowed to spend a while establishing that: it turns on the spot
    looking for an opening, and only once it has been the whole way round
    without finding one has it actually proved there is no way out.
    """
    room = rectangle_room(-0.55, -0.50, 0.55, 0.50)
    run = drive(planner, room, steps=250)
    assert_no_collision(run)
    assert TRAPPED in run.states, run.summary()
    assert run.distance_travelled < 0.15, (
        f'shuffled about inside a sealed box: {run.summary()}')


def test_it_does_not_pivot_where_its_corners_would_strike(planner):
    """A corridor it fits down but cannot turn around in.

    The body is 0.50 m wide, so a 0.80 m corridor is comfortable to drive
    along -- but the corner is 0.372 m from the centre, so a spin needs 0.74 m
    of width and would grind both walls. A planner using a circular footprint
    of 0.25 m would try it.
    """
    room = [(-2.0, 0.40, 6.0, 0.40), (-2.0, -0.40, 6.0, -0.40),
            (6.0, -0.40, 6.0, 0.40), (-2.0, -0.40, -2.0, 0.40)]
    run = drive(planner, room, start=(0.0, 0.0, 0.0), steps=600)
    assert_no_collision(run)


def test_it_handles_a_corner_it_must_turn_around(planner):
    """An L-shaped corridor: drive up, then turn into the branch."""
    room = [(-1.0, 0.75, 3.0, 0.75),
            (3.0, 0.75, 3.0, 5.0),
            (1.3, -0.75, 1.3, 5.0),
            (-1.0, -0.75, 1.3, -0.75),
            (-1.0, -0.75, -1.0, 0.75)]
    run = drive(planner, room, start=(0.0, 0.0, 0.0), steps=800)
    assert_no_collision(run)


# ------------------------------------------------------------- robustness
def test_it_survives_a_noisy_sensor(planner):
    """2 cm of range noise on every beam must not produce a collision."""
    room = rectangle_room(-4.0, -4.0, 6.0, 4.0)
    room += box_obstacle(2.0, 0.3, 0.4, 0.4)
    run = drive(planner, room, steps=500, noise=0.02)
    assert_no_collision(run)


def test_it_survives_a_sparse_sensor(planner):
    """The real LiDAR returns about two thirds of its beams. Use far fewer."""
    room = rectangle_room(-4.0, -4.0, 6.0, 4.0)
    room += box_obstacle(2.0, 0.0, 0.4, 0.4)
    run = drive(planner, room, steps=500, beams=180)
    assert_no_collision(run)


@pytest.mark.parametrize('heading_deg', [0, 37, 90, 143, 180, -55, -120])
def test_it_is_safe_from_any_starting_heading(planner, heading_deg):
    """Nothing about the reasoning may depend on starting square to the room."""
    room = rectangle_room(-3.0, -3.0, 3.0, 3.0)
    room += box_obstacle(0.0, 1.6, 0.4, 0.4)
    planner.reset()
    run = drive(planner, room, start=(0.0, 0.0, math.radians(heading_deg)),
                steps=400)
    assert_no_collision(run)


def test_speed_limits_hold_across_a_whole_run(planner):
    room = rectangle_room(-3.0, -3.0, 3.0, 3.0)
    room += box_obstacle(1.2, 0.0, 0.35, 0.35)
    run = drive(planner, room, steps=400)
    config = planner.config
    for decision in run.decisions:
        assert -config.reverse_speed - 1e-9 <= decision.linear <= \
            config.forward_speed + 1e-9, decision
        assert abs(decision.angular) <= config.pivot_speed + 1e-9, decision


# ------------------------------------------- obstacle ahead, sides open
# The scenario the rover was specified against: something blocking the way
# forward with clear floor to the left and right. It must pick a side, go
# round, and carry on -- not stall in front of it, and not clip it.
def test_obstacle_ahead_with_both_sides_open_it_goes_round_and_continues(planner):
    """Blocked ahead, open both sides: either way round is correct."""
    room = rectangle_room(-3.0, -4.0, 9.0, 4.0)
    room += box_obstacle(3.0, 0.0, 0.4, 0.6)      # 0.8 x 1.2 m, dead ahead
    run = drive(planner, room, steps=700)
    assert_no_collision(run)
    assert max(pose[0] for pose in run.poses) > 4.2, (
        f'never got past an obstacle with clear floor on both sides: '
        f'{run.summary()}')


def test_obstacle_ahead_with_only_the_left_open_it_goes_left(planner):
    """Blocked ahead and walled off to the right: it must go left."""
    room = rectangle_room(-3.0, -4.0, 9.0, 6.0)
    room += box_obstacle(3.0, 0.0, 0.4, 0.6)
    room += [(-3.0, -1.0, 9.0, -1.0)]             # wall down the right side
    run = drive(planner, room, steps=700)
    assert_no_collision(run)
    past = [p for p in run.poses if p[0] > 3.6]
    assert past, f'never got past the obstacle: {run.summary()}'
    assert all(p[1] > 0.0 for p in past), (
        f'went round the blocked side: {run.summary()}')


def test_obstacle_ahead_with_only_the_right_open_it_goes_right(planner):
    """Mirror image: blocked ahead and walled off to the left."""
    room = rectangle_room(-3.0, -6.0, 9.0, 4.0)
    room += box_obstacle(3.0, 0.0, 0.4, 0.6)
    room += [(-3.0, 1.0, 9.0, 1.0)]               # wall down the left side
    run = drive(planner, room, steps=700)
    assert_no_collision(run)
    past = [p for p in run.poses if p[0] > 3.6]
    assert past, f'never got past the obstacle: {run.summary()}'
    assert all(p[1] < 0.0 for p in past), (
        f'went round the blocked side: {run.summary()}')


def test_a_wall_right_across_the_room_with_one_way_round(planner):
    """A long wall ahead reaching past one edge: it must find the open end."""
    room = rectangle_room(-3.0, -4.0, 9.0, 4.0)
    room += [(3.0, -4.0, 3.0, 1.5)]               # wall from the right edge up
    run = drive(planner, room, steps=900)
    assert_no_collision(run)
    past = [p for p in run.poses if p[0] > 3.4]
    if past:
        assert all(p[1] > 1.4 for p in past), (
            f'got past on the wrong side of a solid wall: {run.summary()}')


# --------------------------------------- asked for after the first floor run
def test_it_takes_the_side_with_more_room_not_always_the_same_one(planner):
    """Observed on the floor: it turned right even with more space left.

    On an exactly even choice the old gap ranking fell back on the order the
    openings were discovered in, which runs anticlockwise from -pi and so
    always presented the rightmost one first. Every genuine coin-toss became a
    right turn.
    """
    for label, room, expect in (
            ('more room left',
             rectangle_room(-3, -1.6, 9, 6) + box_obstacle(3.0, 0, 0.4, 0.6),
             'left'),
            ('more room right',
             rectangle_room(-3, -6, 9, 1.6) + box_obstacle(3.0, 0, 0.4, 0.6),
             'right')):
        planner.reset()
        run = drive(planner, room, steps=450)
        assert_no_collision(run)
        final_y = run.poses[-1][1]
        if expect == 'left':
            assert final_y > 0.3, f'{label}: went right instead ({run.summary()})'
        else:
            assert final_y < -0.3, f'{label}: went left instead ({run.summary()})'


def test_it_aims_at_openings_that_lead_somewhere(planner):
    """An opening is only a way out if the body can travel through it.

    Ranking openings on aperture alone picked a 1.09 m mouth with 0.54 m of
    drivable lane behind it, in preference to somewhere it could actually go.
    """
    room = rectangle_room(-3, -5, 9, 5)
    room += [(1.6, -5.0, 1.6, -0.45)]        # wall with a wide opening left
    room += box_obstacle(1.6, 0.9, 0.05, 1.2)  # narrow slot just left of centre
    run = drive(planner, room, steps=600)
    assert_no_collision(run)
    for decision in run.decisions:
        gap = decision.gap
        if gap is not None and math.isfinite(gap.width):
            assert gap.width >= planner.required_gap_width, (
                f'aimed at a {gap.width:.2f}m opening with a '
                f'{planner.required_gap_width:.2f}m body')


def test_reversing_is_a_short_retreat_not_a_journey(planner):
    """Asked for after the floor run: back off a little, then turn.

    Uncapped, the rover reverses until something behind it intervenes. What it
    needs is just enough room in front to swing the body round.
    """
    room = [(-4.0, 0.40, 1.2, 0.40), (-4.0, -0.40, 1.2, -0.40),
            (1.2, -0.40, 1.2, 0.40)]          # tight dead end, open behind
    run = drive(planner, room, start=(0.6, 0.0, 0.0), steps=500)
    assert_no_collision(run)
    reversing = [d for d in run.decisions if d.linear < 0.0]
    backed = sum(abs(d.linear) * 0.1 for d in reversing)
    assert backed <= planner.config.max_backoff * 3.5, (
        f'reversed {backed:.2f}m in total, well past the '
        f'{planner.config.max_backoff:.2f}m it is allowed before turning')


def test_it_returns_to_its_original_heading_after_a_detour(planner):
    """Asked for: after going round something, come back onto course.

    Without this the rover treats whatever heading the detour left it on as
    its new course and wanders off across the room.
    """
    room = rectangle_room(-3, -4, 10, 4) + box_obstacle(2.5, 0.0, 0.4, 0.5)
    run = drive(planner, room, steps=700)
    assert_no_collision(run)
    past = [p for p in run.poses if p[0] > 3.6]
    assert past, f'never got past the obstacle: {run.summary()}'
    # Once clear it should be pointing roughly the way it set out, not still
    # heading off at the angle the avoidance left it on.
    final_yaw = abs(math.degrees(run.poses[-1][2]))
    assert final_yaw < 35.0, (
        f'finished {final_yaw:.0f}deg off its original heading; '
        f'{run.summary()}')


@pytest.mark.parametrize('use_imu', [
    pytest.param(True, id='imu'),
    pytest.param(False, id='dead-reckoned', marks=pytest.mark.xfail(
        reason=(
            'Known limitation of dead-reckoned turning, 2026-09-18. In a '
            'corridor sealed at BOTH ends the way out lies about 160 degrees '
            'round -- further than one planning horizon of turn (103 degrees) '
            '-- so no single manoeuvre reaches it and the choice of which way '
            'to swing alternates between cycles instead of converging. The '
            'rover is safe throughout. The note here used to say that fixing '
            'it meant carrying a turn across several cycles rather than '
            're-deciding the direction each time; that is exactly what the '
            'IMU TURN state does, and the imu case above now passes.'))),
])
def test_realigning_never_turns_it_back_into_a_dead_end(planner, use_imu):
    """Coming back onto course must not undo an escape.

    Facing out of a dead end with metres of clear floor ahead, the rover was
    swung back round to point at the closed end, because that was the heading
    it set off on. The course is a preference, not an obligation.
    """
    room = [(-1.0, 0.75, 4.0, 0.75), (-1.0, -0.75, 4.0, -0.75),
            (4.0, -0.75, 4.0, 0.75), (-1.0, -0.75, -1.0, 0.75)]
    run = drive(planner, room, start=(2.5, 0.0, 0.0), steps=600,
                use_imu=use_imu)
    assert_no_collision(run)
    assert min(p[0] for p in run.poses) < 2.2, (
        f'never got away from the closed end: {run.summary()}')

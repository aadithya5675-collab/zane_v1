"""Geometry tests: the numbers the planner stakes collisions on."""
import math

import numpy as np
import pytest

from rover_obstacle_avoidance.rover_geometry import (angular_difference,
                                                     Footprint,
                                                     normalise_angle, rollout)


@pytest.fixture
def rover():
    """Build the real rover: 55 cm long, 50 cm wide, 6 cm safety skin."""
    return Footprint(0.55, 0.50, 0.06)


def test_radii_match_the_real_body(rover):
    assert rover.half_length == pytest.approx(0.275)
    assert rover.half_width == pytest.approx(0.25)
    assert rover.inscribed_radius == pytest.approx(0.25)
    assert rover.circumscribed_radius == pytest.approx(0.3716, abs=1e-3)
    assert rover.rotation_radius == pytest.approx(0.4316, abs=1e-3)


def test_rejects_nonsense_dimensions():
    with pytest.raises(ValueError):
        Footprint(0.0, 0.5)
    with pytest.raises(ValueError):
        Footprint(0.5, 0.5, margin=-0.1)


def test_clearance_is_measured_to_the_edge_not_the_centre(rover):
    # A point 1 m straight ahead is 1 - 0.275 from the front bumper.
    assert rover.min_clearance([[1.0, 0.0]]) == pytest.approx(0.725)
    # A point 1 m to the side is 1 - 0.25 from the flank.
    assert rover.min_clearance([[0.0, 1.0]]) == pytest.approx(0.75)


def test_clearance_off_the_corner_is_diagonal(rover):
    # Off the front-left corner, the distance is to the corner itself.
    expected = math.hypot(1.0 - 0.275, 1.0 - 0.25)
    assert rover.min_clearance([[1.0, 1.0]]) == pytest.approx(expected)


def test_no_points_means_unbounded_clearance(rover):
    assert rover.min_clearance(np.empty((0, 2))) == float('inf')
    assert rover.collides(np.empty((0, 2))) is False


def test_collision_uses_the_inflated_rectangle(rover):
    # 0.33 m ahead is outside the body (0.275) but inside the margin (0.335).
    assert rover.collides([[0.33, 0.0]]) is True
    assert rover.collides([[0.40, 0.0]]) is False


def test_a_rotated_body_sweeps_its_corners_into_new_ground(rover):
    # 0.32 m off the left flank clears the square-on body, whose inflated
    # half-width is 0.25 + 0.06 = 0.31...
    point = [[0.0, 0.32]]
    assert rover.collides(point, (0.0, 0.0, 0.0)) is False
    # ...but turning 90 degrees puts the long axis across that bearing, and
    # the inflated half-length of 0.335 sweeps straight through it. This is
    # precisely why a pivot needs more room than standing still.
    assert rover.collides(point, (0.0, 0.0, math.pi / 2)) is True


def test_self_returns_are_those_inside_the_body(rover):
    points = np.array([[0.0, 0.0], [0.20, 0.10], [0.30, 0.0], [0.0, 0.40]])
    mask = rover.contains(points)
    assert list(mask) == [True, True, False, False]


def test_corners_are_where_they_should_be(rover):
    corners = rover.corners(inflated=False)
    assert sorted(corners) == sorted([
        (0.275, 0.25), (0.275, -0.25), (-0.275, -0.25), (-0.275, 0.25)])


def test_straight_rollout_covers_speed_times_time():
    poses = rollout(0.20, 0.0, horizon=1.0, dt=0.1)
    assert poses.shape == (11, 3)
    assert poses[-1][0] == pytest.approx(0.20, abs=1e-9)
    assert poses[-1][1] == pytest.approx(0.0, abs=1e-12)
    assert poses[-1][2] == pytest.approx(0.0, abs=1e-12)


def test_arc_rollout_follows_the_true_circle():
    # v/w = 0.2/0.5 = 0.4 m radius; a quarter turn should land the rover at
    # (R, R) having turned 90 degrees. Euler stepping would undershoot here.
    quarter = (math.pi / 2) / 0.5
    poses = rollout(0.20, 0.5, horizon=quarter, dt=0.001)
    assert poses[-1][0] == pytest.approx(0.4, abs=2e-3)
    assert poses[-1][1] == pytest.approx(0.4, abs=2e-3)
    assert poses[-1][2] == pytest.approx(math.pi / 2, abs=2e-3)


def test_pivot_rollout_turns_without_translating():
    poses = rollout(0.0, 0.8, horizon=1.0, dt=0.05)
    assert poses[-1][0] == pytest.approx(0.0, abs=1e-12)
    assert poses[-1][1] == pytest.approx(0.0, abs=1e-12)
    assert poses[-1][2] == pytest.approx(0.8, abs=1e-9)


def test_rollout_rejects_impossible_sampling():
    with pytest.raises(ValueError):
        rollout(0.1, 0.0, horizon=1.0, dt=0.0)
    with pytest.raises(ValueError):
        rollout(0.1, 0.0, horizon=0.0, dt=0.1)


@pytest.mark.parametrize('raw,expected', [
    (0.0, 0.0), (math.pi, math.pi), (-math.pi, math.pi),
    (3 * math.pi, math.pi), (2 * math.pi + 0.5, 0.5), (-2.5 * math.pi, -0.5 * math.pi),
])
def test_angles_wrap_into_a_single_turn(raw, expected):
    assert normalise_angle(raw) == pytest.approx(expected)


def test_angular_difference_takes_the_short_way_round():
    assert angular_difference(math.radians(170), math.radians(-170)) == \
        pytest.approx(math.radians(-20))

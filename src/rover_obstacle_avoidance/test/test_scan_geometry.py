"""Scan handling and gap finding, including replay of a real recorded scan."""
import json
import math
import os

import numpy as np
import pytest

from rover_obstacle_avoidance.rover_geometry import Footprint
from rover_obstacle_avoidance.scan_geometry import (best_gap, despeckle,
                                                    drop_self_returns,
                                                    find_gaps, free_distance,
                                                    prepare_scan,
                                                    scan_to_points)

DATA = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'tools',
                    'testdata', 'scan_sensitivity_openroom.json')


@pytest.fixture
def rover():
    return Footprint(0.55, 0.50, 0.06)


def ring(distance, start_deg, end_deg, step_deg=1.0):
    """Build points on an arc, standing in for a wall or a pillar."""
    angles = np.radians(np.arange(start_deg, end_deg + 1e-9, step_deg))
    return np.column_stack((distance * np.cos(angles),
                            distance * np.sin(angles)))


def wall(x, y_from, y_to, step=0.02):
    """Build a wall across the rover's path at ``x``."""
    ys = np.arange(y_from, y_to + 1e-9, step)
    return np.column_stack((np.full_like(ys, x), ys))


# ----------------------------------------------------------------- conversion
def test_scan_converts_bearings_to_points():
    # Four beams at 0, 90, 180, 270 degrees, all at 2 m.
    points = scan_to_points([2.0] * 4, 0.0, math.pi / 2, 0.05, 16.0)
    assert points.shape == (4, 2)
    assert points[0] == pytest.approx([2.0, 0.0], abs=1e-9)
    assert points[1] == pytest.approx([0.0, 2.0], abs=1e-9)


def test_yaw_offset_turns_a_backward_lidar_around():
    # This LiDAR is mounted facing the rover's rear, so beam zero is behind.
    points = scan_to_points([2.0], 0.0, 0.1, 0.05, 16.0, yaw_offset=math.pi)
    assert points[0] == pytest.approx([-2.0, 0.0], abs=1e-9)


def test_missing_returns_are_dropped_not_feared():
    # inf means the ray was clear, nan means no measurement; neither is an
    # obstacle, and both must vanish rather than becoming a phantom wall.
    ranges = [1.0, float('inf'), float('nan'), 2.0, 0.0, 99.0]
    points = scan_to_points(ranges, 0.0, 0.1, 0.05, 16.0)
    assert points.shape[0] == 2


def test_empty_scan_gives_no_points():
    assert scan_to_points([], 0.0, 0.1, 0.05, 16.0).shape == (0, 2)


# -------------------------------------------------------------- self-filtering
def test_the_rovers_own_deck_is_filtered_out(rover):
    points = np.array([[0.0, 0.0],      # dead centre: a mast
                       [0.26, 0.20],    # on the deck, near the front corner
                       [0.50, 0.0],     # a real obstacle ahead
                       [0.0, 0.60]])    # a real obstacle to the side
    kept = drop_self_returns(points, rover)
    assert kept.shape[0] == 2
    assert kept[0] == pytest.approx([0.50, 0.0])


def test_despeckle_keeps_near_returns_even_when_isolated():
    # A lone return at 0.6 m could be a chair leg; it must survive. A lone one
    # at 4 m is far more likely to be a glancing reflection.
    points = np.array([[0.6, 0.0], [4.0, 0.0]])
    kept = despeckle(points, radius=0.12, protect_within=1.0)
    assert kept.shape[0] == 1
    assert kept[0] == pytest.approx([0.6, 0.0])


def test_despeckle_keeps_clustered_far_returns():
    points = np.array([[4.0, 0.0], [4.0, 0.05], [4.0, 0.10]])
    assert despeckle(points, radius=0.12, protect_within=0.5).shape[0] == 3


# ------------------------------------------------------------- free distance
def test_free_distance_measures_from_the_bumper(rover):
    # A wall at 2 m: the nose already sticks out 0.275 + 0.06 of margin.
    points = wall(2.0, -0.4, 0.4)
    assert free_distance(points, rover) == pytest.approx(2.0 - 0.335, abs=1e-6)


def test_obstacles_beside_the_lane_do_not_block_it(rover):
    # 0.45 m off-axis is outside the 0.31 m half-lane, so the rover drives past.
    points = np.array([[1.0, 0.45], [1.0, -0.45]])
    assert free_distance(points, rover, limit=5.0) == 5.0


def test_obstacles_inside_the_lane_do_block_it(rover):
    points = np.array([[1.0, 0.20]])
    assert free_distance(points, rover) == pytest.approx(1.0 - 0.335, abs=1e-6)


def test_free_distance_looks_behind_when_asked(rover):
    points = wall(-1.5, -0.3, 0.3)
    assert free_distance(points, rover, reverse=True) == \
        pytest.approx(1.5 - 0.335, abs=1e-6)


def test_open_space_returns_the_limit(rover):
    assert free_distance(np.empty((0, 2)), rover, limit=4.0) == 4.0


# -------------------------------------------------------------------- gaps
def test_a_wide_doorway_is_found_and_admits_the_rover():
    # Two posts 1.2 m apart, straight ahead.
    points = np.array([[1.5, 0.6], [1.5, -0.6]])
    gaps = find_gaps(points, required_width=0.66)
    admitting = [g for g in gaps if g.admits(0.66)]
    assert admitting
    doorway = min(admitting, key=lambda g: abs(g.centre_angle))
    assert doorway.width == pytest.approx(1.2, abs=1e-6)
    assert doorway.centre_angle == pytest.approx(0.0, abs=1e-6)


def test_a_narrow_slot_is_refused():
    # Posts only 0.4 m apart: narrower than the 0.50 m body, never mind margin.
    points = np.array([[1.5, 0.2], [1.5, -0.2]])
    gaps = find_gaps(points, required_width=0.66)
    forward = [g for g in gaps
               if abs(g.centre_angle) < math.radians(20) and g.width < 1.0]
    assert not forward


def test_gap_width_is_the_chord_not_the_angle():
    # The same 40-degree span is a crack up close and a doorway further out.
    near = find_gaps(np.array([[0.5, 0.18], [0.5, -0.18]]), required_width=0.1)
    far = find_gaps(np.array([[3.0, 1.09], [3.0, -1.09]]), required_width=0.1)
    near_forward = min(near, key=lambda g: abs(g.centre_angle))
    far_forward = min(far, key=lambda g: abs(g.centre_angle))
    assert near_forward.width == pytest.approx(0.36, abs=1e-6)
    assert far_forward.width == pytest.approx(2.18, abs=1e-6)


def test_completely_open_space_is_one_unbounded_gap():
    gaps = find_gaps(np.empty((0, 2)), required_width=0.66)
    assert len(gaps) == 1
    assert gaps[0].width == float('inf')


def test_a_solid_wall_across_the_front_leaves_no_forward_gap():
    points = wall(1.2, -1.5, 1.5, step=0.05)
    gaps = find_gaps(points, required_width=0.66, max_range=4.0)
    forward = [g for g in gaps if abs(g.centre_angle) < math.radians(45)]
    assert not forward


def test_best_gap_prefers_the_opening_straight_ahead():
    # One opening dead ahead, a wider one hard over to the left.
    points = np.array([[2.0, 0.5], [2.0, -0.5],
                       [0.1, 2.0], [-0.1, 2.0]])
    gaps = find_gaps(points, required_width=0.66)
    chosen = best_gap(gaps, preferred_heading=0.0)
    assert abs(chosen.centre_angle) < math.radians(45)


def test_best_gap_of_nothing_is_nothing():
    assert best_gap([], 0.0) is None


# ------------------------------------------------------------ recorded scan
@pytest.mark.skipif(not os.path.exists(DATA), reason='recorded scan not present')
def test_real_recorded_scan_survives_the_pipeline(rover):
    frames = json.load(open(DATA))
    assert frames, 'recording is empty'
    for frame in frames[:5]:
        ranges = [float('inf') if r is None else r for r in frame['ranges']]
        points = prepare_scan(ranges, frame['angle_min'],
                              frame['angle_increment'], frame['range_min'],
                              frame['range_max'], rover, yaw_offset=math.pi,
                              max_range=5.0)
        assert points.shape[1] == 2
        # The rover was recorded on a cluttered bench, so it should see plenty
        # of real structure, and none of it inside its own footprint.
        assert points.shape[0] > 50
        assert not rover.contains(points).any()

"""Does tilting the LiDAR actually find competition-sized craters?

The competition puts craters "up to 40-50 cm width" in the obstacle zone and
takes 30 points off for driving across one. These tests answer, before
anybody touches the mounting bracket, whether a tilted RPLIDAR can see them,
at what tilt, and how much of a false-alarm problem tilled sand will be.

Run:  python3 -m pytest test_cases/crater_detection/ -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_ground import Ground, cast_tilted_scan, scan_angles  # noqa: E402
from tilted_lidar import GroundMemory, TiltedLidar  # noqa: E402

HEIGHT = 0.15           # as mounted today (laser_offset_z)
#: 10 degrees, not the 7 this started at. 7 gave a comfortable 1.22 m
#: lookahead and missed 5 cm and 8 cm craters entirely -- see study_tilt.py
#: and the note in tilted_lidar.py about a dish having a far wall to graze.
TILT = 10.0             # degrees; 0.85 m lookahead


# ------------------------------------------------------------- the geometry
def test_the_ground_line_is_straight():
    """The claim the whole method rests on, checked rather than assumed.

    Beams from a scanner are coplanar; a plane cut by the ground plane is a
    line. So every beam should land at the same distance ahead, whatever its
    bearing -- the rover gets a straight profile of the sand, not an arc.
    """
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = np.radians(np.linspace(-60.0, 60.0, 61))
    points = lidar.ground_point(angles)
    assert np.allclose(points[:, 0], lidar.lookahead, atol=1e-9)
    # And it spreads sideways enough to cover a 0.50 m body.
    assert points[:, 1].max() > 0.6


@pytest.mark.parametrize('tilt,expected', [
    (5.0, 1.714), (7.0, 1.221), (10.0, 0.851), (15.0, 0.560)])
def test_lookahead_matches_the_table_in_the_docstring(tilt, expected):
    """If these drift, the documented mounting advice is wrong."""
    lidar = TiltedLidar(height=0.15, tilt_deg=tilt)
    assert lidar.lookahead == pytest.approx(expected, abs=0.005)


def test_expected_range_is_infinite_where_the_beam_misses_the_ground():
    """Side and rear beams never reach the sand and must not be judged."""
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    expected = lidar.expected_range(np.radians([0.0, 45.0, 89.0, 150.0, 180.0]))
    assert np.isfinite(expected[0]) and np.isfinite(expected[1])
    assert not np.isfinite(expected[2])
    assert not np.isfinite(expected[3]) and not np.isfinite(expected[4])


def test_flat_ground_reads_as_flat():
    """No craters anywhere: nothing may be reported."""
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ranges = cast_tilted_scan(Ground(), angles, height=HEIGHT, tilt_deg=TILT)
    parts = lidar.classify(ranges, angles)
    assert len(parts['flat']) > 100, 'the ground line should be well sampled'
    assert len(parts['crater']) == 0, f'invented {len(parts["crater"])} craters'
    assert len(parts['boulder']) == 0


# --------------------------------------------------------------- detection
@pytest.mark.parametrize('depth', [0.05, 0.10, 0.20, 0.35])
def test_a_competition_sized_crater_is_detected(depth):
    """40-50 cm wide, at the lookahead distance, at a range of depths."""
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ground = Ground().add_crater(lidar.lookahead, 0.0, 0.25, depth)
    ranges = cast_tilted_scan(ground, angles, height=HEIGHT, tilt_deg=TILT)
    parts = lidar.classify(ranges, angles)
    assert len(parts['crater']) >= 3, (
        f'a {depth * 100:.0f} cm deep, 50 cm wide crater produced only '
        f'{len(parts["crater"])} crater returns')
    # And it is reported roughly where it actually is.
    assert abs(np.mean(parts['crater'][:, 1])) < 0.2


def test_a_crater_the_beam_falls_into_is_still_detected():
    """A deep hole returns nothing at all, and absence is the reading.

    This is the case a naive filter throws away: no return looks like clear
    space, and clear space is exactly what a hole is not.
    """
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ground = Ground().add_crater(lidar.lookahead, 0.0, 0.25, 0.4)
    ranges = cast_tilted_scan(ground, angles, height=HEIGHT, tilt_deg=TILT,
                              dropout_beyond=lidar.lookahead * 1.05)
    parts = lidar.classify(ranges, angles)
    assert len(parts['crater']) >= 3, (
        'a hole that swallowed the beam was read as open ground')


def test_a_boulder_is_detected_as_a_boulder_not_a_crater():
    """30-40 cm rocks are the other half of the obstacle field."""
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ground = Ground().add_boulder(lidar.lookahead - 0.15, 0.0, 0.18, 0.30)
    ranges = cast_tilted_scan(ground, angles, height=HEIGHT, tilt_deg=TILT)
    parts = lidar.classify(ranges, angles)
    assert len(parts['boulder']) >= 3, 'the rock was missed'
    assert len(parts['crater']) <= 2, 'the rock was reported as a hole'


def test_craters_and_boulders_are_told_apart_in_the_same_scan():
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ground = (Ground()
              .add_crater(lidar.lookahead, 0.45, 0.25, 0.25)
              .add_boulder(lidar.lookahead - 0.1, -0.45, 0.18, 0.30))
    ranges = cast_tilted_scan(ground, angles, height=HEIGHT, tilt_deg=TILT)
    parts = lidar.classify(ranges, angles)
    assert len(parts['crater']) >= 2 and len(parts['boulder']) >= 2
    assert np.mean(parts['crater'][:, 1]) > 0.15, 'crater reported on the wrong side'
    assert np.mean(parts['boulder'][:, 1]) < -0.15, 'boulder on the wrong side'


# ------------------------------------------------- the false alarm question
@pytest.mark.parametrize('roughness', [0.0, 0.01, 0.02, 0.03])
def test_rough_sand_does_not_invent_craters(roughness):
    """The failure that would make this useless on tilled sand.

    Sensitivity is dr/r = d/h, so at a 15 cm mounting height ground 3 cm low
    reads 20 percent long. Tilled sand has humps of that order. If the
    tolerance is too tight the rover spends the run dodging its own noise.
    """
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ground = Ground(roughness=roughness, seed=3)
    ranges = cast_tilted_scan(ground, angles, height=HEIGHT, tilt_deg=TILT,
                              noise=0.01)
    parts = lidar.classify(ranges, angles)
    ground_beams = len(parts['flat']) + len(parts['crater'])
    false_rate = len(parts['crater']) / max(ground_beams, 1)
    assert false_rate < 0.15, (
        f'{roughness * 100:.0f} cm of sand roughness produced a '
        f'{false_rate:.0%} false crater rate -- raise far_tolerance or '
        f'mount the LiDAR higher')


def test_scanner_noise_alone_does_not_invent_craters():
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ranges = cast_tilted_scan(Ground(), angles, height=HEIGHT, tilt_deg=TILT,
                              noise=0.02)
    parts = lidar.classify(ranges, angles)
    assert len(parts['crater']) <= 5


# ------------------------------------------------- what the planner receives
def test_obstacles_hands_back_holes_and_rocks_together():
    """Craters and rocks are the same thing to a footprint sweep.

    Returning them as one point array is what lets the existing planner
    handle holes without a single change to it.
    """
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ground = (Ground()
              .add_crater(lidar.lookahead, 0.4, 0.25, 0.3)
              .add_boulder(lidar.lookahead - 0.1, -0.4, 0.18, 0.3))
    points = lidar.obstacles(cast_tilted_scan(
        ground, angles, height=HEIGHT, tilt_deg=TILT), angles)
    assert points.shape[1] == 2 and len(points) > 4


def test_side_and_rear_beams_survive_as_ordinary_obstacles():
    """A tilted scanner must not go blind sideways.

    Past the forward arc the beams stay near horizontal and keep working as
    plain obstacle detection, which is what makes a modest tilt affordable.
    """
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=TILT)
    angles = scan_angles(720)
    ranges = np.full(angles.shape, np.inf)
    behind = np.abs(np.abs(angles) - math.pi) < 0.2
    ranges[behind] = 1.5                       # a wall behind the rover
    parts = lidar.classify(ranges, angles)
    assert len(parts['lateral']) > 5
    assert np.all(parts['lateral'][:, 0] < 0.0), 'rear returns landed in front'


# -------------------------------------------------------------- the memory
def test_a_crater_is_remembered_after_it_leaves_the_scan():
    """The gap this closes: one line of sight, and a hole at 1.2 m.

    By the time the rover is close enough to fall in, the crater is long out
    of the scan plane. Without memory the planner sees clear ground and
    drives straight into it.
    """
    memory = GroundMemory()
    memory.add([[1.2, 0.0]])
    for _ in range(10):                         # 1 m of driving, no turning
        memory.advance(distance=0.1, delta_yaw=0.0, dt=0.1)
    points = memory.points
    assert len(points) == 1
    assert points[0][0] == pytest.approx(0.2, abs=1e-6), (
        'the remembered hole did not move with the rover')


def test_remembered_ground_rotates_when_the_rover_turns():
    memory = GroundMemory()
    memory.add([[1.0, 0.0]])
    memory.advance(distance=0.0, delta_yaw=math.pi / 2, dt=0.1)
    point = memory.points[0]
    # Turning 90 degrees left puts what was ahead on the rover's right.
    assert point[0] == pytest.approx(0.0, abs=1e-9)
    assert point[1] == pytest.approx(-1.0, abs=1e-9)


def test_memory_forgets_rather_than_growing_without_bound():
    memory = GroundMemory(lifetime=1.0)
    memory.add([[1.0, 0.0], [1.0, 0.3]])
    for _ in range(20):
        memory.advance(distance=0.0, delta_yaw=0.0, dt=0.1)
    assert len(memory.points) == 0, 'stale ground was kept for ever'


def test_memory_does_not_pile_up_duplicates_of_the_same_hole():
    """The same crater is seen on every scan for seconds on end."""
    memory = GroundMemory()
    for _ in range(50):
        memory.add([[1.2, 0.0]])
    assert len(memory.points) == 1


def test_memory_drops_ground_left_far_behind():
    memory = GroundMemory(max_range=2.0)
    memory.add([[1.5, 0.0]])
    for _ in range(10):
        memory.advance(distance=0.1, delta_yaw=0.0, dt=0.1)
    assert len(memory.points) == 1
    for _ in range(30):
        memory.advance(distance=0.1, delta_yaw=0.0, dt=0.1)
    assert len(memory.points) == 0

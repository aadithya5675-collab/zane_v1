"""Does the wall filter remove walls without eating the rocks beside them?

Two failures matter here and they pull in opposite directions. Keeping the
walls means navigating by them, which is a disqualification rule. Discarding
too generously means throwing away a boulder that happens to sit near a wall,
which is a collision. These tests hold both ends.

Run:  python3 -m pytest test_cases/wall_filter/ -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wall_filter import Arena, WallFilter  # noqa: E402


def to_body(world_points, pose):
    """Convert arena-frame points into the robot frame."""
    x, y, yaw = pose
    cos_y, sin_y = math.cos(-yaw), math.sin(-yaw)
    out = []
    for wx, wy in world_points:
        dx, dy = wx - x, wy - y
        out.append((cos_y * dx - sin_y * dy, sin_y * dx + cos_y * dy))
    return np.array(out, dtype=float)


def wall_points(arena, step=0.05):
    """Sample the whole arena boundary, as a scan would see it."""
    points = []
    for x in np.arange(arena.x_min, arena.x_max + step, step):
        points += [(x, arena.y_min), (x, arena.y_max)]
    for y in np.arange(arena.y_min, arena.y_max + step, step):
        points += [(arena.x_min, y), (arena.x_max, y)]
    return points


#: These tests were written in the legacy centred frame (y from -2.5 to
#: 2.5), so they say so explicitly. New code uses Arena(), the corner frame.
ARENA = Arena.centred()


# --------------------------------------------------------------- the basics
def test_every_wall_return_is_discarded():
    """The compliance property. Nothing on the boundary reaches the planner."""
    pose = (4.5, 0.0, 0.0)
    body = to_body(wall_points(ARENA), pose)
    obstacles, wall = WallFilter(ARENA).split(body, pose)
    assert len(obstacles) == 0, (
        f'{len(obstacles)} wall returns reached the planner; the rover would '
        f'be navigating by the walls')
    assert len(wall) == len(body)


def test_a_boulder_in_open_arena_survives():
    pose = (2.0, 0.0, 0.0)
    boulder = [(4.0, 0.5), (4.1, 0.5), (4.0, 0.6)]
    body = to_body(wall_points(ARENA) + boulder, pose)
    obstacles, _ = WallFilter(ARENA).split(body, pose)
    assert len(obstacles) == len(boulder)


@pytest.mark.parametrize('gap', [0.25, 0.4, 0.6, 1.0])
def test_a_boulder_near_a_wall_is_kept(gap):
    """The dangerous failure: losing a rock because it sits by a wall."""
    pose = (4.0, 0.0, 0.0)
    boulder = [(5.0, ARENA.y_max - gap), (5.1, ARENA.y_max - gap)]
    body = to_body(wall_points(ARENA) + boulder, pose)
    obstacles, _ = WallFilter(ARENA).split(body, pose)
    assert len(obstacles) == len(boulder), (
        f'a boulder {gap:.2f} m from the wall was discarded as wall')


def test_returns_from_beyond_the_wall_are_discarded():
    """Reflections and a slightly wrong pose both put points outside."""
    pose = (4.5, 0.0, 0.0)
    outside = [(4.5, ARENA.y_max + 0.3), (ARENA.x_max + 0.5, 0.0)]
    body = to_body(outside, pose)
    obstacles, wall = WallFilter(ARENA).split(body, pose)
    assert len(obstacles) == 0 and len(wall) == 2


def test_an_empty_scan_is_handled():
    obstacles, wall = WallFilter(ARENA).split(np.empty((0, 2)), (1.0, 0.0, 0.0))
    assert len(obstacles) == 0 and len(wall) == 0


@pytest.mark.parametrize('yaw', [0.0, 0.8, -1.5, 3.0])
def test_it_works_at_any_heading(yaw):
    pose = (4.5, 0.5, yaw)
    boulder = [(6.0, 0.0)]
    body = to_body(wall_points(ARENA) + boulder, pose)
    obstacles, _ = WallFilter(ARENA).split(body, pose)
    assert len(obstacles) == 1


# ----------------------------------------------------- pose uncertainty
def test_the_wall_band_widens_as_the_pose_goes_stale():
    """A filter trusting a stale pose either keeps walls or eats rocks."""
    wall_filter = WallFilter(ARENA)
    assert wall_filter.tolerance_for(0.0) == pytest.approx(0.15)
    assert wall_filter.tolerance_for(4.0) > wall_filter.tolerance_for(0.0)
    assert wall_filter.tolerance_for(100.0) == pytest.approx(0.60)


def test_a_modest_pose_error_still_removes_the_walls():
    """Localization will not be perfect; the filter must tolerate that.

    The rover believes it is 20 cm from where it is. The walls must still go,
    because a handful of surviving wall returns is exactly what the planner
    would then steer by.
    """
    truth = (4.5, 0.0, 0.0)
    believed = (4.7, 0.15, math.radians(2.0))
    body = to_body(wall_points(ARENA), truth)
    obstacles, _ = WallFilter(ARENA).split(body, believed, since_fix=3.0)
    leak = len(obstacles) / len(body)
    assert leak < 0.05, (
        f'{leak:.0%} of the wall survived a 20 cm pose error')


def test_it_refuses_to_claim_confidence_on_a_very_stale_pose():
    """Past a point the honest answer is that it cannot tell."""
    wall_filter = WallFilter(ARENA)
    assert wall_filter.confident(since_fix=2.0)
    assert not wall_filter.confident(since_fix=30.0)


# --------------------------------------------------- the whole point of it
def test_without_the_filter_the_planner_is_steering_by_walls():
    """Documents the problem, so the fix is not mistaken for decoration.

    In an empty arena every single return is wall. A planner fed this is
    navigating entirely by structure the rules say may not be used.
    """
    pose = (4.5, 0.0, 0.0)
    body = to_body(wall_points(ARENA), pose)
    assert len(body) > 300
    unfiltered = body
    filtered, _ = WallFilter(ARENA).split(body, pose)
    assert len(unfiltered) > 300 and len(filtered) == 0


def test_a_realistic_scan_keeps_only_the_obstacle_field():
    """Walls plus a slalom: exactly what the judges describe building."""
    pose = (2.0, 0.0, 0.0)
    field = []
    for cx, cy in [(4.0, 0.8), (5.2, -0.9), (6.1, 0.3)]:
        for dx in (-0.15, 0.0, 0.15):
            for dy in (-0.15, 0.0, 0.15):
                field.append((cx + dx, cy + dy))
    body = to_body(wall_points(ARENA) + field, pose)
    obstacles, wall = WallFilter(ARENA).split(body, pose)
    assert len(obstacles) == len(field), (
        f'expected {len(field)} obstacle returns, got {len(obstacles)}')
    assert len(wall) > 300


# ----------------------------------------------- frames and the line fit
def test_the_default_arena_is_the_shared_corner_frame():
    """Same frame as sim/arena.py: x 0..9, y 0..5."""
    arena = Arena()
    assert (arena.x_min, arena.x_max, arena.y_min, arena.y_max) == (
        0.0, 9.0, 0.0, 5.0)
    assert (Arena.centred().y_min, Arena.centred().y_max) == (-2.5, 2.5)


@pytest.mark.parametrize('gap', [0.10, 0.15, 0.30, 0.45])
def test_a_rock_close_to_a_wall_survives_a_stale_pose(gap):
    """The band widens to 60 cm on a stale pose; the rock must not go."""
    pose = (4.0, 0.0, 0.0)
    rock = [(5.0 + dx, ARENA.y_max - gap) for dx in (0.0, 0.05, 0.1)]
    body = to_body(wall_points(ARENA) + rock, pose)
    obstacles, _ = WallFilter(ARENA).split(body, pose, since_fix=100.0)
    assert len(obstacles) == len(rock), (
        f'rock {gap:.2f} m from the wall was eaten on a stale pose')


def test_without_the_line_fit_a_stale_pose_eats_the_rock():
    """Documents what the fit is for."""
    pose = (4.0, 0.0, 0.0)
    rock = [(5.0, ARENA.y_max - 0.3)]
    body = to_body(wall_points(ARENA) + rock, pose)
    obstacles, _ = WallFilter(ARENA, fit_walls=False).split(
        body, pose, since_fix=100.0)
    assert len(obstacles) == 0


def test_the_line_fit_still_removes_walls_under_pose_error():
    truth = (4.5, 0.0, 0.0)
    believed = (4.7, 0.15, math.radians(2.0))
    body = to_body(wall_points(ARENA), truth)
    obstacles, _ = WallFilter(ARENA).split(body, believed, since_fix=100.0)
    assert len(obstacles) / len(body) < 0.05


def test_a_rock_near_an_unseen_wall_survives_a_stale_pose():
    """Glass walls the LiDAR cannot see leave nothing to fit a line to."""
    pose = (4.0, 0.0, 0.0)
    rock = [(5.0 + dx, ARENA.y_max - 0.35) for dx in (0.0, 0.05, 0.1)]
    obstacles, _ = WallFilter(ARENA).split(to_body(rock, pose), pose,
                                           since_fix=100.0)
    assert len(obstacles) == len(rock)


def test_the_corner_frame_works_the_same():
    arena = Arena()
    pose = (4.0, 2.5, 0.0)
    rock = [(5.0, arena.y_max - 0.2), (5.05, arena.y_max - 0.2)]
    body = to_body(wall_points(arena) + rock, pose)
    obstacles, _ = WallFilter(arena).split(body, pose, since_fix=50.0)
    assert len(obstacles) == len(rock)

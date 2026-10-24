"""Checks that the simulator measures what it claims to, and that stage-1
autonomy does its job in it.

    python -m pytest sim/ -q                 # fast checks, ~1 minute
    python -m pytest sim/ -q -m slow         # plus a full mission, ~3 minutes
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arena import (Boulder, Layout, default_markers,  # noqa: E402
                   random_boulders)
from autonomy import fence_points  # noqa: E402
from drive import Esc  # noqa: E402
from perception import MarkerLocalizer  # noqa: E402
from planning import ObstacleMap, plan_route  # noqa: E402
from world import World  # noqa: E402


def unwrapped_turn(world, left, right, seconds):
    """Yaw rate while holding wheel speeds, unwrapped across +/-pi."""
    total, prev = 0.0, world.pose()[2]
    for _ in range(int(seconds / 0.1)):
        world.step(left, right, 0.1)
        yaw = world.pose()[2]
        total += (yaw - prev + math.pi) % (2 * math.pi) - math.pi
        prev = yaw
    return total / seconds


# ----------------------------------------------------------------- arena
def test_zones_match_the_printed_dimensions():
    layout = Layout()
    assert layout.start.size == (2.0, 2.0)
    assert layout.construction.size == (2.0, 1.5)
    assert layout.obstacle.size == (5.5, 5.0)
    assert layout.excavation.size == (1.5, 5.0)
    assert layout.berm.size == pytest.approx((1.25, 0.9))
    assert layout.berm.x_min >= 0 and layout.berm.y_max <= 1.5


@pytest.mark.parametrize('seed', range(10))
def test_random_fields_follow_the_rules(seed):
    rng = np.random.default_rng(seed)
    rocks = random_boulders(rng)
    in_obstacle = [b for b in rocks if 2.0 <= b.x <= 7.5]
    assert len(in_obstacle) >= 3
    assert all(0.30 <= b.diameter <= 0.40 for b in in_obstacle)
    layout = Layout()
    assert not any(layout.start.contains(b.x, b.y) for b in rocks)


def test_only_two_markers_one_per_destination():
    markers = default_markers()
    assert len(markers) == 2
    assert markers[0].x > 8.9 and markers[1].x < 0.1


# ----------------------------------------------------------------- sensors
def test_the_lidar_cannot_see_the_glass_walls():
    """In an empty arena every beam is a miss: there is nothing to steer by."""
    world = World([], default_markers(), (4.5, 2.5, 0.0), seed=0,
                  sand_kwargs=dict(furrow_amp=0, bump_amp=0, grain=0))
    ranges, _ = world.lidar.scan(world.data)
    assert np.isfinite(ranges).sum() == 0


def test_the_lidar_sees_a_rock_at_the_right_range():
    rock = Boulder(5.5, 2.5, 0.36, 0.30)
    world = World([rock], default_markers(), (4.5, 2.5, 0.0), seed=0,
                  sand_kwargs=dict(furrow_amp=0, bump_amp=0, grain=0))
    lidar = world.lidar
    ranges, _ = lidar.scan(world.data)
    angles = lidar.angle_min + np.arange(lidar.beams) * lidar.increment + math.pi
    ahead = np.abs(np.arctan2(np.sin(angles), np.cos(angles))) < 0.03
    nearest = np.nanmin(np.where(np.isfinite(ranges[ahead]), ranges[ahead], np.nan))
    lidar_x = 4.5 + world.geometry['lidar_centre'][0]
    assert nearest == pytest.approx(5.5 - 0.18 - lidar_x, abs=0.06)


def test_a_rock_below_the_scan_plane_is_invisible():
    """The planar-LiDAR blind spot, stated as a test rather than discovered."""
    rock = Boulder(5.5, 2.5, 0.36, 0.10)
    world = World([rock], default_markers(), (4.5, 2.5, 0.0), seed=0,
                  sand_kwargs=dict(furrow_amp=0, bump_amp=0, grain=0))
    ranges, _ = world.lidar.scan(world.data)
    assert np.isfinite(ranges).sum() == 0


@pytest.mark.parametrize('pose', [(3.0, 4.0, -0.2), (5.0, 2.5, 0.1),
                                  (6.0, 1.5, math.pi), (3.0, 1.0, 2.9)])
def test_markers_give_centimetre_fixes(pose):
    """Within ~6 m of a marker. Beyond that one 0.40 m marker is still
    DETECTED, but the pose it gives is ambiguous and is rejected."""
    world = World([], default_markers(), pose, seed=0)
    loc = MarkerLocalizer(default_markers(), world.camera_intrinsics(),
                          world.camera_mount(), seed=0)
    fix = loc.locate(world.camera_image())
    assert fix is not None, f'no marker seen from {pose}'
    x, y, yaw = world.pose()
    assert math.hypot(fix.x - x, fix.y - y) < 0.20
    assert abs((fix.yaw - yaw + math.pi) % (2 * math.pi) - math.pi) < math.radians(4)
    world.close()


# ----------------------------------------------------------------- drive
def test_esc_model_reproduces_the_duty_map_surprises():
    """A crawl command drives briskly, and reverse far faster than asked."""
    esc = Esc()
    assert esc.target(0.02, 0.0)[0] > 0.08
    assert esc.target(-0.025, 0.0)[0] < -0.1
    assert esc.target(0.25, 0.0)[0] == pytest.approx(0.25)


def test_pivot_rate_is_isotropic_and_near_coulomb_theory():
    """Guards the two physics bugs found building this: a pyramidal friction
    cone made turning depend on compass heading, and a bare wheel with no
    motor inertia chattered and hopped."""
    flat = dict(furrow_amp=0, bump_amp=0, grain=0)
    rates = []
    for yaw in (0.0, 1.0, 2.0, -1.0):
        world = World([], default_markers(), (4.5, 2.5, yaw), seed=0,
                      sand_kwargs=flat, rolling_resistance=0.0)
        rates.append(unwrapped_turn(world, -0.133, 0.133, 4.0))
    ideal = 0.266 / 0.415
    assert max(rates) - min(rates) < 0.05 * ideal
    # Coulomb friction for this wheel layout predicts about 54 percent.
    assert 0.40 * ideal < np.mean(rates) < 0.60 * ideal


# ----------------------------------------------------------------- planning
def test_the_fence_comes_from_the_pose_not_the_wall():
    body = fence_points((0.5, 2.5, math.pi))     # facing the west wall
    assert body.size
    ahead = body[(body[:, 0] > 0) & (np.abs(body[:, 1]) < 0.3)]
    assert ahead[:, 0].min() == pytest.approx(0.4, abs=0.01)


def test_routes_go_round_a_known_wall_of_rocks():
    grid = ObstacleMap(hits_to_occupy=1, max_range=20.0)
    pts = np.array([[4.0, y] for y in np.arange(0.0, 3.8, 0.05)])
    for _ in range(3):
        grid.add_scan(pts, (0.0, 0.0, 0.0))
    route = plan_route(grid, (2.0, 1.0), (7.0, 1.0))
    assert route is not None
    assert max(p[1] for p in route) > 3.8, 'the route went through the rocks'


def test_one_glint_held_for_three_scans_does_not_make_a_rock():
    """Three hits 0.1 s apart from the same spot are one observation."""
    grid = ObstacleMap()
    glint = np.array([[2.0, 0.0]])
    for k in range(3):
        grid.add_scan(glint, (1.0, 1.0, 0.0), t=0.1 * k)
    assert not grid.occupied.any()
    for k in range(3):
        grid.add_scan(glint, (1.0, 1.0, 0.0), t=1.0 + 0.3 * k)
    assert grid.occupied.any(), 'independent hits should still count'


def test_moving_counts_as_an_independent_look():
    grid = ObstacleMap()
    for k in range(3):
        x = 1.0 + 0.12 * k
        grid.add_scan(np.array([[3.0 - 0.12 * k, 0.0]]), (x, 1.0, 0.0),
                      t=0.1 * k)
    assert grid.occupied.any()


def test_seeing_through_a_cell_clears_it():
    grid = ObstacleMap(hits_to_occupy=1, clear_rays=True)
    grid.add_scan(np.array([[1.0, 0.0]]), (1.0, 1.0, 0.0), t=0.0)
    i, j = grid.cell(2.0, 1.0)
    assert grid.occupied[i, j]
    for k in range(3):
        grid.add_scan(np.array([[3.0, 0.0]]), (1.0, 1.0, 0.0), t=1.0 + k)
    assert not grid.occupied[i, j], 'a ray through it should have cleared it'
    far = grid.cell(4.0, 1.0)
    assert grid.occupied[far]


def test_a_ray_grazing_a_rock_does_not_erode_it():
    grid = ObstacleMap(hits_to_occupy=1, clear_rays=True)
    rock = np.array([[2.0, 0.0], [2.0, 0.05]])
    grid.add_scan(rock, (1.0, 1.0, 0.0), t=0.0)
    i, j = grid.cell(3.0, 1.0)
    for k in range(5):
        grid.add_scan(np.vstack((rock, [[3.0, 0.1]])), (1.0, 1.0, 0.0),
                      t=1.0 + k)
    assert grid.occupied[grid.cell(3.0, 1.0)]


def test_ray_clearing_is_off_by_default():
    grid = ObstacleMap(hits_to_occupy=1)
    grid.add_scan(np.array([[1.0, 0.0]]), (1.0, 1.0, 0.0), t=0.0)
    for k in range(3):
        grid.add_scan(np.array([[3.0, 0.0]]), (1.0, 1.0, 0.0), t=1.0 + k)
    assert grid.occupied[grid.cell(2.0, 1.0)]


def test_optional_decay_forgets_unconfirmed_cells():
    grid = ObstacleMap(hits_to_occupy=1, decay_per_s=0.5, clear_rays=False)
    grid.add_scan(np.array([[1.0, 0.0]]), (1.0, 1.0, 0.0), t=0.0)
    grid.add_scan(np.empty((0, 2)), (1.0, 1.0, 0.0), t=3.0)
    assert not grid.occupied.any()


def test_stage1_discards_wall_returns_before_mapping():
    """The disqualification rule, end to end through the mission code."""
    from autonomy import Stage1
    from arena import LENGTH
    stage = Stage1(localizer=None)
    pose = (6.5, 2.5, 0.0)          # east wall 2.5 m ahead, inside range
    stage.estimator.x, stage.estimator.y = pose[0], pose[1]
    stage.phase = 'TO_EXCAVATION'
    # A wall return 1 m ahead of the far wall would be x = LENGTH; make the
    # scan see the east wall dead ahead and one rock.
    angles = np.linspace(-math.pi, math.pi, 720, endpoint=False)
    ranges = np.full(720, np.inf)
    ahead = np.argmin(np.abs(angles))
    for k in range(-60, 61):
        a = angles[ahead + k]
        ranges[ahead + k] = (LENGTH - pose[0]) / math.cos(a)
    rock_beam = np.argmin(np.abs(angles - 0.6))
    ranges[rock_beam - 1:rock_beam + 2] = 1.2
    # tick() takes laser-frame scans; the laser faces backwards.
    laser = np.roll(ranges, 360)
    stage.tick((laser, -math.pi, 2 * math.pi / 720, 0.15, 12.0), 0.0, 0.1)
    assert stage.walls_discarded > 50
    assert 1 <= stage.map.hits.sum() <= 3, (
        'expected the rock, and only the rock, in the map')


# ----------------------------------------------------------------- mission
@pytest.mark.slow
@pytest.mark.xfail(strict=False, reason=(
    'Since 2026-10-24 the planner uses the bare body with NO safety margin, '
    'by operator instruction. In this mission it then either times out '
    '(seed 1, diagram) or, with turn_mix 0.5, finishes but touches 2 rocks. '
    'With margin=0.06 it completes cleanly. Kept as a visible record of the '
    'cost of zero margin, not hidden by raising it.'))
def test_a_full_two_cycle_mission_on_the_diagram_layout():
    from run import run_episode
    ep = run_episode(1, 'diagram', cycles=2)
    assert ep.outcome == 'DONE', ep.summary()
    assert ep.touched == 0 and ep.wall_hits == 0, ep.summary()

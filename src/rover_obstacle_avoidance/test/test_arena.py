"""The arena: dropped into a floor full of obstacles, it has to get out.

The rest of the suite proves the planner handles situations someone thought
of, and that it never drives the body through a wall. This file is about the
thing the rover is actually going to be asked to do -- put down in a space
with obstacles all over it and left to it -- and it runs the production
configuration, which means the heading comes from the gyro.

The gyro modelled here is not a perfect one. Every run carries drift and
per-reading noise, because a heading that is merely good is the only kind
that exists, and a planner that only works with an exact one is not finished.
"""
import math

import numpy as np
import pytest

from rover_obstacle_avoidance.local_planner import (LocalPlanner,
                                                    PlannerConfig, TRAPPED)
from sim_world import box_obstacle, drive, rectangle_room

#: Drift and noise applied to the simulated gyro in every run here. 0.3 deg/s
#: of uncorrected drift is worse than the real part managed on the bench, and
#: 0.5 deg of per-reading noise is coarser than its quantisation.
GYRO_BIAS = math.radians(0.3)
GYRO_NOISE = math.radians(0.5)


def arena(seed, obstacles=10, size=7.0, clear=0.8):
    """A walled arena with obstacles scattered through it.

    Denser than the stress suite's rooms, because "an arena filled with
    obstacles" is a harder brief than "a room with some furniture".
    """
    rng = np.random.default_rng(seed)
    room = rectangle_room(-size / 2, -size / 2, size / 2, size / 2)
    placed = attempts = 0
    while placed < obstacles and attempts < 400:
        attempts += 1
        cx = float(rng.uniform(-size / 2 + 0.7, size / 2 - 0.7))
        cy = float(rng.uniform(-size / 2 + 0.7, size / 2 - 0.7))
        half_x = float(rng.uniform(0.12, 0.5))
        half_y = float(rng.uniform(0.12, 0.5))
        # Leave the rover's own starting footprint clear, or the run begins
        # inside an obstacle and proves nothing.
        if abs(cx) < half_x + clear and abs(cy) < half_y + clear:
            continue
        room += box_obstacle(cx, cy, half_x, half_y)
        placed += 1
    return room


def run_arena(seed, **kwargs):
    """Drive the production configuration through one arena."""
    planner = LocalPlanner(PlannerConfig())
    options = dict(steps=700, noise=0.015, use_imu=True,
                   yaw_bias=GYRO_BIAS, yaw_noise=GYRO_NOISE)
    options.update(kwargs)
    return planner, drive(planner, arena(seed, **{
        k: v for k, v in kwargs.items()
        if k in ('obstacles', 'size', 'clear')}), **{
        k: v for k, v in options.items()
        if k not in ('obstacles', 'size', 'clear')})


SEEDS = list(range(16))


@pytest.mark.parametrize('seed', SEEDS)
def test_it_never_touches_anything_in_the_arena(seed):
    """The one property that must never break."""
    _, run = run_arena(seed)
    assert not run.collided, (
        f'seed {seed}: collision at {run.collision_pose} -- {run.summary()}')


@pytest.mark.parametrize('seed', SEEDS)
def test_it_keeps_moving_through_the_arena(seed):
    """Liveness. A rover that stops in a corner is safe and useless.

    The threshold is deliberately modest: in a dense arena a good deal of the
    run is legitimately spent stopped, settling and turning. What this catches
    is the rover that parks.
    """
    _, run = run_arena(seed)
    assert run.distance_travelled > 1.5, (
        f'seed {seed}: barely moved -- {run.summary()}')


@pytest.mark.parametrize('seed', SEEDS[:8])
def test_it_does_not_end_the_run_given_up(seed):
    """TRAPPED is allowed as a moment; it must not be where the run ends.

    Being boxed in is a real state and reporting it is correct. Reporting it
    and never coming out is the failure -- the arena always has a way through,
    and the rover has a full 360 degree scan with which to find it.
    """
    _, run = run_arena(seed)
    tail = [d.state for d in run.decisions[-40:]]
    assert not all(state == TRAPPED for state in tail), (
        f'seed {seed}: finished the run stuck in TRAPPED -- {run.summary()}')


@pytest.mark.parametrize('seed', SEEDS[:8])
def test_it_covers_ground_rather_than_circling_one_spot(seed):
    """Escaping means getting somewhere, not orbiting where it started."""
    _, run = run_arena(seed)
    xs = [p[0] for p in run.poses]
    ys = [p[1] for p in run.poses]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    assert span > 1.0, (
        f'seed {seed}: stayed within {span:.2f}m of where it started -- '
        f'{run.summary()}')


@pytest.mark.parametrize('seed', [0, 3, 7, 11])
def test_it_gets_out_of_a_dense_arena(seed):
    """Twice the clutter, and a tighter gap to start in."""
    _, run = run_arena(seed, obstacles=16, size=7.0, clear=0.75, steps=800)
    assert not run.collided, (
        f'seed {seed}: collision in dense clutter -- {run.summary()}')
    assert run.distance_travelled > 1.0, (
        f'seed {seed}: gave up in dense clutter -- {run.summary()}')


@pytest.mark.parametrize('seed', [1, 5, 9])
def test_the_arena_is_survivable_on_a_sparse_noisy_scan(seed):
    """Worst credible sensor and a drifting gyro at the same time."""
    _, run = run_arena(seed, beams=180, noise=0.03,
                       yaw_bias=math.radians(1.0))
    assert not run.collided, (
        f'seed {seed}: collision on a sparse scan -- {run.summary()}')


@pytest.mark.parametrize('seed', SEEDS[:6])
def test_a_gyro_that_dies_mid_run_does_not_cause_a_collision(seed):
    """The IMU is an improvement, not a dependency.

    Half the run with a measured heading and half without, which is what a
    module losing power looks like from the planner's side. It should carry
    on, more approximately, and still not hit anything.
    """
    planner = LocalPlanner(PlannerConfig())
    room = arena(seed)
    first = drive(planner, room, steps=300, noise=0.015, use_imu=True,
                  yaw_bias=GYRO_BIAS, yaw_noise=GYRO_NOISE)
    assert not first.collided, f'seed {seed}: collision before the IMU died'
    second = drive(planner, room, start=first.poses[-1], steps=300,
                   noise=0.015, use_imu=False)
    assert not second.collided, (
        f'seed {seed}: collision after the IMU dropped out -- '
        f'{second.summary()}')


def test_it_finds_the_one_way_out_of_a_walled_arena():
    """A single 1.1 m doorway in the far wall, obstacles in between."""
    room = [(-3.0, -3.0, 3.0, -3.0), (-3.0, 3.0, 3.0, 3.0),
            (-3.0, -3.0, -3.0, 3.0),
            (3.0, -3.0, 3.0, -0.55), (3.0, 0.55, 3.0, 3.0)]
    room += box_obstacle(1.2, 0.0, 0.35, 0.35)
    room += box_obstacle(0.0, 1.4, 0.4, 0.3)
    room += box_obstacle(0.0, -1.4, 0.4, 0.3)
    planner = LocalPlanner(PlannerConfig())
    run = drive(planner, room, start=(-2.0, 0.0, 0.0), steps=900,
                noise=0.01, use_imu=True, yaw_bias=GYRO_BIAS,
                yaw_noise=GYRO_NOISE)
    assert not run.collided, f'collision escaping the arena: {run.summary()}'
    assert max(p[0] for p in run.poses) > 3.1, (
        f'never got through the doorway: {run.summary()}')

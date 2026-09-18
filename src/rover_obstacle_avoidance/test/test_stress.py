"""Randomised rooms: the safety property has to hold in places nobody designed.

Hand-written scenarios only prove the planner handles the situations someone
thought of. These generate cluttered rooms from a fixed set of seeds and
assert the one thing that must never happen -- the body touching anything --
plus the weaker liveness property that the rover does not simply sit still on
open floor.

Seeds are fixed so a failure is reproducible; the seed is printed in the
assertion message so a bad room can be rebuilt and inspected.
"""
import math

import numpy as np
import pytest

from rover_obstacle_avoidance.local_planner import LocalPlanner, PlannerConfig
from sim_world import box_obstacle, drive, rectangle_room


def cluttered_room(seed, obstacles=6, size=6.0):
    """Build a walled room with random boxes, none on top of the rover."""
    rng = np.random.default_rng(seed)
    room = rectangle_room(-size / 2, -size / 2, size / 2, size / 2)
    placed = 0
    attempts = 0
    while placed < obstacles and attempts < 200:
        attempts += 1
        cx = float(rng.uniform(-size / 2 + 0.8, size / 2 - 0.8))
        cy = float(rng.uniform(-size / 2 + 0.8, size / 2 - 0.8))
        half_x = float(rng.uniform(0.12, 0.55))
        half_y = float(rng.uniform(0.12, 0.55))
        # Keep the rover's starting footprint clear, or the run begins in a
        # collision and proves nothing about the planner.
        if abs(cx) < half_x + 0.7 and abs(cy) < half_y + 0.7:
            continue
        room += box_obstacle(cx, cy, half_x, half_y)
        placed += 1
    return room


SEEDS = list(range(24))


@pytest.mark.parametrize('seed', SEEDS)
def test_it_never_hits_anything_in_a_random_room(seed):
    planner = LocalPlanner(PlannerConfig())
    room = cluttered_room(seed)
    run = drive(planner, room, steps=600, noise=0.01)
    assert not run.collided, (
        f'seed {seed}: collision at {run.collision_pose} -- {run.summary()}')


@pytest.mark.parametrize('seed', SEEDS[:12])
def test_it_never_hits_anything_from_an_odd_heading(seed):
    planner = LocalPlanner(PlannerConfig())
    room = cluttered_room(seed, obstacles=8)
    heading = (seed * 47) % 360
    run = drive(planner, room, start=(0.0, 0.0, math.radians(heading)),
                steps=600, noise=0.015, beams=360)
    assert not run.collided, (
        f'seed {seed}, heading {heading}deg: collision at '
        f'{run.collision_pose} -- {run.summary()}')


@pytest.mark.parametrize('seed', SEEDS[:12])
def test_it_actually_goes_somewhere_in_an_open_room(seed):
    """Liveness: a planner that never moves is trivially safe and useless."""
    planner = LocalPlanner(PlannerConfig())
    room = cluttered_room(seed, obstacles=3, size=8.0)
    run = drive(planner, room, steps=500)
    assert run.distance_travelled > 1.0, (
        f'seed {seed}: barely moved -- {run.summary()}')


@pytest.mark.parametrize('seed', [3, 7, 11, 19])
def test_it_survives_a_very_sparse_noisy_scan(seed):
    """Worst credible sensor: few beams and coarse noise."""
    planner = LocalPlanner(PlannerConfig())
    room = cluttered_room(seed, obstacles=5)
    run = drive(planner, room, steps=500, beams=120, noise=0.03)
    assert not run.collided, (
        f'seed {seed}: collision on a sparse scan -- {run.summary()}')


@pytest.mark.parametrize('seed', [1, 5, 13])
def test_a_tighter_margin_is_still_safe(seed):
    """The margin is a tunable; shrinking it must not produce collisions."""
    planner = LocalPlanner(PlannerConfig(margin=0.03, forward_speed=0.15))
    room = cluttered_room(seed, obstacles=6)
    run = drive(planner, room, steps=500)
    assert not run.collided, (
        f'seed {seed}: collision with a 3 cm margin -- {run.summary()}')

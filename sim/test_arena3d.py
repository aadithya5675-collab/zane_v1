"""Checks on the 3D arena: the rules' geometry, the random field, the rover's
orientation, and that sand is conserved while it is dug, carried and dumped.

    python -m pytest sim/test_arena3d.py -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import terrain as T  # noqa: E402
from arena3d import Arena3D, load_rover, scatter_rocks  # noqa: E402
from arena import LENGTH, WIDTH, Layout  # noqa: E402


@pytest.fixture(scope='module')
def arena():
    """One arena shared by the read-only checks (it takes seconds to build)."""
    a = Arena3D(seed=7)
    a.set_bucket(math.radians(65))
    a.advance(0.5)
    return a


def sand_budget(a):
    """Carved - deposited - grains alive - carved-but-unspawned, m^3: zero if
    the sand is conserved (compaction is tracked apart and not counted)."""
    alive = int(a.grain_active.sum()) * a.grain_volume
    return a.terrain.carved - a.terrain.deposited - alive - a._credit


# ----------------------------------------------------------------- arena
def test_sand_bed_covers_the_arena_exactly():
    assert T.NCOL == 577 and T.NROW == 321
    assert (T.NCOL - 1) * T.RES == pytest.approx(LENGTH)
    assert (T.NROW - 1) * T.RES == pytest.approx(WIDTH)


def test_rock_fields_are_random_and_follow_the_rules():
    layout = Layout()
    fields = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        rocks = scatter_rocks(rng, layout)
        fields.append(tuple(round(r.x, 2) for r in rocks))
        obstacle = [r for r in rocks if r.zone == 'obstacle']
        assert len(obstacle) >= 3                      # "at least 3 boulders"
        for r in obstacle:
            assert 0.30 <= r.diameter <= 0.40          # "30-40 cm across"
            assert layout.obstacle.contains(r.x, r.y)
        for r in rocks:
            assert not layout.start.contains(r.x, r.y, margin=-r.radius)
            assert not layout.construction.contains(r.x, r.y, margin=-r.radius)
        heights = [r.height for r in obstacle]
        assert max(heights) - min(heights) > 0.02      # "varying heights"
    assert len(set(fields)) == len(fields)


def test_new_seed_every_launch():
    assert Arena3D.__init__.__defaults__[0] is None


# ----------------------------------------------------------------- rover
def test_bucket_and_camera_face_forward_together():
    r = load_rover()
    pivot_x = r['bucket_pivot'][0]
    front_axle = max(c[0] for c in r['wheel_centres'].values())
    assert pivot_x > front_axle                        # bucket ahead of the wheels
    assert r['bucket_lip_tip'][0] > 0                  # lip reaches forward
    assert r['x_max'] == pytest.approx(pivot_x + r['bucket_lip_tip'][0], abs=0.01)


def test_rover_starts_upright_on_sand_in_the_starting_zone(arena):
    x, y, _ = arena.pose()
    assert arena.layout.start.contains(x, y)
    w, qx, qy, qz = arena.data.qpos[3:7]
    assert 1 - 2 * (qx * qx + qy * qy) > math.cos(math.radians(8))
    cam = arena.model.cam_pos[arena.model.camera('front').id]
    assert cam[0] > 0.18                               # webcam at the bucket end


def test_forward_drives_toward_the_bucket_end():
    a = Arena3D(seed=3)
    a.set_bucket(math.radians(65))
    a.advance(0.5)
    x0 = a.pose()[0]
    a.drive(0.2, 0.0)
    a.advance(2.0)
    assert a.pose()[0] - x0 > 0.25                     # start faces +x


# ----------------------------------------------------------------- sand
def test_relax_conserves_volume_and_reaches_repose():
    h = np.zeros((T.NROW, T.NCOL))
    h[150:160, 280:290] = 0.2                          # a column of sand
    t = T.SandTerrain(h)
    before = t.h.sum()
    rows, cols = t.window(4.0, 5.0, 2.0, 3.0)
    for _ in range(40):
        t.relax(rows, cols, iterations=20)
    assert t.h.sum() == pytest.approx(before, rel=1e-9)
    slope = np.abs(np.diff(t.h[rows, cols], axis=1)).max() / T.RES
    assert slope < math.tan(math.radians(T.REPOSE_DEG)) * 1.3


def test_deposit_adds_exactly_its_volume():
    t = T.SandTerrain(np.zeros((T.NROW, T.NCOL)))
    t.deposit(1.0, 1.0, 1e-3)
    assert t.h.sum() * T.CELL_AREA == pytest.approx(1e-3, rel=1e-6)


def test_curled_bucket_holds_its_load():
    a = Arena3D(seed=1)
    a.set_bucket(math.radians(63))
    a.advance(1.0)
    pos, rot = a._bucket_frame()
    world = pos + a._slots @ rot.T
    for k, i in enumerate(np.argsort(world[:, 2])[:30]):
        a._activate(k, world[i], np.zeros(3))
    a.advance(0.5)
    a.drive(-0.15, 0.0)
    a.advance(1.5)
    assert a.grains_in_bucket() == 30


def test_digging_fills_the_bucket_and_conserves_sand():
    # Drive into the middle heap, bucket down, then curl it.
    a = Arena3D(seed=1, start=(7.0, 2.1, 0.0))
    a.set_bucket(0.0)
    a.advance(0.5)
    a.drive(0.12, 0.0)
    a.advance(4.0)
    a.drive(0.0, 0.0)
    a.set_bucket(math.radians(63))
    a.advance(1.0)
    assert a.dug > 5e-4                                # it cut at least 0.5 L
    assert a.grains_in_bucket() >= 20
    assert abs(sand_budget(a)) < 1e-9

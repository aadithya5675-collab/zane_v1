"""Checks on the 3D arena: the rules' geometry, the random field, the rover's
parts and electrics, the M-sand, and that sand is conserved while it is dug,
carried and dumped.

    python -m pytest sim/test_arena3d.py -q
"""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import terrain as T  # noqa: E402
from arena import LENGTH, WIDTH, Layout  # noqa: E402
from arena3d import CARRY, Arena3D, load_rover, scatter_rocks  # noqa: E402
from granular import Sand  # noqa: E402
from msand import (MSAND, compaction_resistance, cutting_force,  # noqa: E402
                   wheel_sinkage, wheel_state)
from powertrain import Battery, DcMotor, Esc, Servo  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope='module')
def arena():
    """One arena shared by the read-only checks (it takes seconds to build)."""
    a = Arena3D(seed=7)
    a.advance(0.5)
    return a


def sand_budget(a):
    """Carved - deposited - particles alive - carved-but-unmade, m^3: zero if
    sand is conserved (compaction is tracked apart and not counted)."""
    alive = a.sand.count * a.sand.volume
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


def test_the_rover_weighs_what_the_wheels_carry(arena):
    arena.set_throttle(0.0, 0.0)
    arena.advance(1.0)
    total = sum(w['load'] for w in arena.wheel)
    assert total == pytest.approx(arena.weight, rel=0.15)


# ----------------------------------------------------------------- electrics
def test_og555_constants_come_from_its_rated_point():
    m = DcMotor()
    assert m.w_no_load * 60 / (2 * math.pi) == pytest.approx(625, rel=1e-3)
    assert m.torque_stall == pytest.approx(2.29, abs=0.01)
    # at the rated point the model gives the rated torque and current
    w = 500 * 2 * math.pi / 60
    m.step(12.0, w)
    assert m.current == pytest.approx(4.05, rel=0.02)
    assert m.torque == pytest.approx(0.458, rel=0.02)
    assert m.kt < m.ke                                 # gearbox losses


def test_neutral_brakes_and_battery_counts_energy():
    m = DcMotor()
    assert m.step(0.0, 20.0) < 0                       # shorted: back-EMF brakes
    b = Battery(cells=6)
    assert b.ocv() == pytest.approx(25.2)
    b.draw(100.0, 36.0)                                # 100 W for 36 s = 1 Wh
    assert b.used_wh == pytest.approx(1.0, rel=1e-6)
    assert b.voltage() < b.ocv()                       # it sags under load
    e = Esc()
    assert e.throttle(7.5) == 0.0 and e.throttle(7.55) == 0.0     # deadband
    assert e.throttle(10.0) == pytest.approx(1.0)
    assert e.throttle(5.0) == pytest.approx(-1.0)


def test_servo_travel_and_torque_limit():
    s = Servo()
    assert s.limits[1] - s.limits[0] == pytest.approx(math.radians(270))
    s.command(math.radians(200))
    assert s.target == pytest.approx(math.radians(135))
    assert abs(s.step(0.0, 0.0)) <= s.torque_stall
    # no torque left to push the way it is already turning at full speed
    assert abs(s.step(0.0, s.speed_no_load)) == pytest.approx(0.0, abs=1e-9)


def test_duty_speed_follows_the_motor_on_sand():
    a = Arena3D(seed=3)
    a.advance(0.3)
    speeds = []
    for throttle in (0.10, 0.20):
        a.set_throttle(throttle, throttle)
        a.advance(2.5)
        speeds.append(a.speed())
    assert 0.05 < speeds[0] < speeds[1]                # faster with more volts
    assert a.battery.used_wh > 0.0


# ----------------------------------------------------------------- M-sand
def test_terramechanics_trends():
    w, b, d = 10.0, 0.058, 0.125
    assert wheel_sinkage(2 * w, b, d) > wheel_sinkage(w, b, d)
    assert compaction_resistance(2 * w, b, d) > compaction_resistance(w, b, d)
    low = wheel_state(w, 0.19, 0.2, 0.0625, b)['mu']
    high = wheel_state(w, 0.10, 0.2, 0.0625, b)['mu']
    assert high > low                                   # traction builds with slip
    assert cutting_force(0.04, 0.15, 0.1) > 2 * cutting_force(0.02, 0.15, 0.1)
    assert MSAND.repose_deg > 35                        # angular grains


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


def test_deposits_add_exactly_their_volume():
    t = T.SandTerrain(np.zeros((T.NROW, T.NCOL)))
    t.deposit(1.0, 1.0, 1e-3)
    # three landed particles (a 4 mm particle stands for ~0.45 mL of bed)
    t.deposit_many([2.0, 2.01, 3.3], [1.0, 1.02, 4.0], 4.5e-7)
    assert t.h.sum() * T.CELL_AREA == pytest.approx(1e-3 + 1.35e-6, rel=1e-6)


# ----------------------------------------------------------------- particles
def _curl(theta):
    c, s = math.cos(-theta), math.sin(-theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_a_held_load_weighs_on_the_bucket():
    b = json.load(open(os.path.join(HERE, 'assets', 'rover_v2', 'rover.json')))
    sand = Sand(3000, 0.004, b, MSAND, LENGTH, WIDTH)
    h = np.zeros((T.NROW, T.NCOL))
    bpos, rot, zero = np.array([4.0, 2.5, 0.06]), _curl(CARRY), np.zeros(3)
    for _ in range(120):
        sand.spawn(60, bpos, rot, zero, h, T.RES)
        sand.step(0.004, bpos, rot, zero, zero, h, T.RES)
    for _ in range(250):
        sand.step(0.004, bpos, rot, zero, zero, h, T.RES)
    held = sand.in_bucket(sand.active_index(), bpos, rot).sum()
    assert held * sand.mass > 0.8                     # ~1 kg: the design payload
    assert -sand.force[2] == pytest.approx(held * sand.mass * 9.81, rel=0.05)


def test_curled_bucket_holds_its_load_while_driving():
    a = Arena3D(seed=1)
    a.set_bucket(CARRY)
    a.advance(0.5)
    bpos, rot = a._bucket_frame()
    a.sand.spawn(600, bpos, rot, np.zeros(3), a.terrain.h, T.RES)
    a.advance(0.5)
    before = a.grains_in_bucket()
    a.set_throttle(-0.15, -0.15)
    a.advance(2.0)
    assert before > 500
    assert a.grains_in_bucket() >= 0.95 * before


def test_a_dragging_drum_shoves_sand_aside_instead_of_scooping():
    # The drum clears hard ground by ~1.2 cm at any curl, so once the tyres
    # sink into loose M-sand it drags through the bed even when carrying.
    # With the lip clear of the sand, what it cuts is pushed aside.
    a = Arena3D(seed=5)
    a.set_bucket(CARRY)
    a.advance(0.3)
    a.set_throttle(0.12, 0.12)
    a.advance(2.0)
    assert a.dug > 1e-4                                # it does drag
    assert a.spawned == 0                              # but none of it is scooped
    assert abs(sand_budget(a)) < 1e-9


def test_spinning_tyres_throw_sand_and_conserve_it():
    # A full-throttle start in loose M-sand spins the tyres; their lugs
    # throw sand back, carved from the bed, and it lands again.
    a = Arena3D(seed=3)
    a.advance(0.3)
    a.set_duty(8.2, 8.2)
    a.advance(1.0)
    assert a.thrown > 50
    assert abs(sand_budget(a)) < 1e-9
    a.set_duty(7.5, 7.5)
    a.advance(2.0)
    assert a.sand.count == 0 and abs(sand_budget(a)) < 1e-9


def test_digging_fills_the_bucket_and_conserves_sand():
    # Drive into the middle heap, bucket down, then curl it and back off.
    a = Arena3D(seed=1, start=(7.0, 2.1, 0.0))
    a.set_bucket(0.0)
    a.advance(0.8)
    a.set_throttle(0.10, 0.10)
    a.advance(3.5)
    a.set_throttle(0.0, 0.0)
    a.set_bucket(CARRY)
    a.advance(1.2)
    litres, kg = a.bucket_load()
    assert a.dug > 5e-4                                # it cut at least 0.5 L
    assert kg > 0.5                                    # and carries it
    assert abs(sand_budget(a)) < 1e-9
    # tip it out while backing off: it all rejoins the heightfield
    a.set_bucket(math.radians(-110))
    a.set_throttle(-0.08, -0.08)
    a.advance(3.0)
    assert a.bucket_load()[1] < 0.05
    assert abs(sand_budget(a)) < 1e-9


def test_lite_quality_builds():
    a = Arena3D(seed=5, quality='lite')
    a.advance(0.2)
    assert a.sand.radius > 0.005

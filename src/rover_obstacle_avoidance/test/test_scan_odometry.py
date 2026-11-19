"""LiDAR odometry (scan_odometry.py): translation from scans, heading from the gyro."""
import math
import time

import numpy as np

from rover_obstacle_avoidance.scan_odometry import ScanOdometry


def room(rng):
    """A 5 x 4 m room with three blocks in it: world points."""
    walls = []
    for t in np.linspace(0, 1, 120):
        walls += [(-1.0 + 5 * t, -2.0), (-1.0 + 5 * t, 2.0), (-1.0, -2 + 4 * t), (4.0, -2 + 4 * t)]
    for bx, by in ((1.2, 0.6), (2.0, -0.7), (2.8, 0.3)):
        walls += [(bx + dx, by + dy) for dx in np.linspace(-0.07, 0.07, 6) for dy in (-0.07, 0.07)]
    return np.array(walls) + rng.normal(0, 0.005, (len(walls), 2))


def scan(world, x, y, yaw, rng):
    c, s = math.cos(yaw), math.sin(yaw)
    d = world - (x, y)
    body = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
    return body + rng.normal(0, 0.01, body.shape)


def test_drive_and_pivot_with_the_command_1_7x_too_fast():
    rng = np.random.default_rng(1)
    world = room(rng)
    odo = ScanOdometry()
    x = y = yaw = 0.0
    dr = np.zeros(2)
    est = np.zeros(2)
    for k in range(300):                       # 30 s at 10 Hz: straight, pivot, straight
        v, w = (0.07, 0.0) if k < 120 or k >= 200 else (0.0, 0.3)
        yaw += w * 0.1
        x += v * 0.1 * math.cos(yaw)
        y += v * 0.1 * math.sin(yaw)
        step = 1.7 * v * 0.1 * np.array([math.cos(yaw), math.sin(yaw)])
        dr += step
        m = odo.step(scan(world, x, y, yaw, rng), yaw, est + step)
        est = np.array(m) if m is not None else est + step
    assert math.hypot(est[0] - x, est[1] - y) < 0.05
    assert math.hypot(dr[0] - x, dr[1] - y) > 0.3          # what dead reckoning would say


def test_a_sparse_scan_still_matches():
    """Far walls: thinned points 12 cm apart, never the same spots twice --
    nearest neighbours 6 cm off, beyond the tightest gate. The match must
    keep its last good estimate, not give up."""
    def walls(offset):
        t = np.arange(offset, 1.0, 0.12 / 5.0)
        return np.vstack([np.column_stack((-2.0 + 5 * t, np.full_like(t, -2.5))),
                          np.column_stack((-2.0 + 5 * t, np.full_like(t, 2.5))),
                          np.column_stack((np.full_like(t, 3.0), -2.5 + 5 * t))])
    odo = ScanOdometry()
    assert odo.step(walls(0.0), 0.0, (0.0, 0.0)) is None          # the keyframe
    moved = walls(0.012) - (0.05, 0.0)                              # 5 cm ahead, other spots
    m = odo.step(moved, 0.0, (0.0, 0.0))
    assert m is not None
    assert abs(m[0] - 0.05) < 0.02 and abs(m[1]) < 0.02


def test_nothing_to_match_returns_none():
    odo = ScanOdometry()
    few = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert odo.step(few, 0.0, (0.0, 0.0)) is None
    assert odo.step(few, 0.0, (0.1, 0.0)) is None


def test_fast_enough_for_the_pi():
    rng = np.random.default_rng(2)
    world = room(rng)
    odo = ScanOdometry()
    odo.step(scan(world, 0, 0, 0, rng), 0.0, (0, 0))
    start = time.perf_counter()
    for k in range(20):
        odo.step(scan(world, 0.007 * k, 0, 0, rng), 0.0, (0.007 * k, 0))
    assert (time.perf_counter() - start) / 20 < 0.03        # s per scan on a laptop

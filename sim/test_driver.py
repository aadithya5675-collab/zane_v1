"""Checks on hand driving: the keys act like a transmitter on the rover's
own duty map, and the rover answers them as it would on sand.

    python -m pytest sim/test_driver.py -q
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arena3d import Arena3D  # noqa: E402
from drive import duty_profile  # noqa: E402
from driver import Driver  # noqa: E402

FRAME = 1.0 / 60.0


def hold(driver, seconds, speed=0.0, **keys):
    for _ in range(int(round(seconds / FRAME))):
        out = driver.update(FRAME, speed=speed, **keys)
    return out


def test_full_w_is_the_rovers_top_duty_after_a_squeeze():
    p = duty_profile()
    d = Driver(p)
    left, right, _ = hold(d, 0.1, drive=1.0)
    assert p.neutral < left < p.max_forward             # still squeezing
    left, right, _ = hold(d, 0.6, drive=1.0)
    assert left == pytest.approx(p.max_forward) and right == pytest.approx(p.max_forward)
    left, right, _ = hold(d, 0.2)                       # let go: springs back
    assert left == right == p.neutral


def test_s_brakes_while_rolling_then_reverses():
    p = duty_profile()
    d = Driver(p)
    left, right, _ = hold(d, 0.5, drive=-1.0, speed=0.6)
    assert d.mode == 'brake' and left == right == p.neutral
    left, right, _ = hold(d, 0.8, drive=-1.0, speed=0.0)
    assert d.mode == 'reverse'
    assert p.max_reverse <= left < p.min_reverse         # a clean reverse, past the jitter band


def test_a_pivots_left_standing_still_and_shift_is_gentler():
    p = duty_profile()
    d = Driver(p)
    left, right, _ = hold(d, 1.0, steer=1.0)
    assert left < p.neutral < right                      # sides run apart: yaw left
    gentle = Driver(p)
    gl, gr, _ = hold(gentle, 1.0, steer=1.0, precise=True)
    assert right - left > gr - gl


def test_space_is_a_handbrake_and_the_bucket_slews():
    p = duty_profile()
    d = Driver(p, bucket=0.0)
    left, right, bucket = hold(d, 1.0, drive=1.0, handbrake=True, bucket=1.0)
    assert left == right == p.neutral
    assert bucket == pytest.approx(math.radians(90), abs=math.radians(2))
    _, _, bucket = hold(d, 2.0, bucket=1.0)
    assert bucket == pytest.approx(math.radians(135))    # the servo's end stop
    d.preset(3)
    assert d.bucket == pytest.approx(math.radians(-110))


def test_driving_the_rover_by_keys():
    a = Arena3D(seed=3)
    a.advance(0.3)
    d = Driver(a.profile)

    def run(seconds, **keys):
        for _ in range(int(round(seconds / FRAME))):
            a.set_duty(*d.update(FRAME, speed=a.speed(), **keys)[:2])
            a.advance(FRAME)

    run(3.0, drive=1.0)
    top = a.speed()
    assert 0.6 < top < 1.6                              # the real rover's full W on M-sand
    run(1.5, handbrake=True)
    assert abs(a.speed()) < 0.1                         # the ESC's drag brake stops it
    run(2.0, drive=-1.0)
    assert a.speed() < -0.1                             # then it reverses
    run(0.5, handbrake=True)
    yaw0 = a.pose()[2]
    run(2.0, steer=1.0)
    turned = math.remainder(a.pose()[2] - yaw0, math.tau)
    # A pivots it left -- on the raked bed, not only on a flat one: the
    # tyres stand on the bed averaged over their patch (terrain.PATCH_SIGMA)
    assert turned > math.radians(40)

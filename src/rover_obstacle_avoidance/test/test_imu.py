"""The heading maths, tested without a gyro attached.

Everything here is about the part of the IMU that can be wrong quietly. A
dead sensor announces itself; a gyro with a mis-measured zero reads perfectly
plausible numbers while the rover's idea of which way it is pointing walks
steadily away from the truth.
"""
import ast
import math
import os

import pytest

from rover_obstacle_avoidance.mpu6050 import MPU6050, YawTracker, normalise


def test_bias_is_the_mean_of_the_stationary_samples():
    tracker = YawTracker()
    bias, spread = tracker.calibrate([0.01, 0.02, 0.03])
    assert bias == pytest.approx(0.02)
    assert spread == pytest.approx(0.02)
    assert tracker.calibrated


def test_calibration_removes_the_drift_it_measured():
    """The whole point: a biased gyro must integrate to nothing at rest."""
    offset = math.radians(2.0)                 # 2 deg/s, an ordinary MPU6050
    tracker = YawTracker()
    tracker.calibrate([offset] * 200)
    for _ in range(600):                       # a minute at 10 Hz
        tracker.update(offset, 0.1)
    assert abs(math.degrees(tracker.yaw)) < 0.1, (
        'a calibrated tracker must not invent a turn while sitting still')


def test_without_calibration_the_heading_walks_away():
    """States the failure the calibration exists to prevent."""
    offset = math.radians(2.0)
    tracker = YawTracker()
    for _ in range(100):                       # ten seconds
        tracker.update(offset, 0.1)
    assert math.degrees(tracker.yaw) > 15.0


def test_a_real_turn_is_integrated_accurately():
    tracker = YawTracker()
    tracker.calibrate([0.0] * 10)
    rate = 0.6                                 # rad/s, the rover's pivot speed
    for _ in range(25):                        # 2.5 s
        tracker.update(rate, 0.1)
    assert tracker.yaw == pytest.approx(1.5, abs=1e-6)


def test_yaw_wraps_rather_than_growing_without_bound():
    tracker = YawTracker()
    tracker.calibrate([0.0])
    for _ in range(100):
        tracker.update(1.0, 0.1)               # 10 rad, over a full turn
    assert -math.pi <= tracker.yaw < math.pi


def test_invert_flips_the_sign():
    """For a board mounted upside down."""
    upright = YawTracker()
    flipped = YawTracker(invert=True)
    upright.calibrate([0.0])
    flipped.calibrate([0.0])
    upright.update(0.5, 0.1)
    flipped.update(0.5, 0.1)
    assert upright.yaw == pytest.approx(-flipped.yaw)


def test_a_late_or_stalled_sample_is_not_integrated():
    """Scheduler jitter must not be turned into a turn that never happened."""
    tracker = YawTracker()
    tracker.calibrate([0.0])
    tracker.update(0.6, 5.0)                   # a five second gap
    tracker.update(0.6, 0.0)
    tracker.update(0.6, -0.1)
    assert tracker.yaw == 0.0


def test_the_bias_is_re_learned_while_standing_still():
    """The gyro's zero walks with temperature; this follows it."""
    tracker = YawTracker(still_time=0.5, bias_gain=0.2)
    tracker.calibrate([0.0] * 10)
    warmed = math.radians(0.5)                 # the zero has moved a little
    for _ in range(300):
        tracker.update(warmed, 0.02, moving=False)
    assert tracker.bias == pytest.approx(warmed, abs=math.radians(0.05)), (
        'a rover standing still for six seconds should have learnt the new '
        'zero')
    assert tracker.stationary


def test_a_deliberate_turn_is_not_mistaken_for_standing_still():
    """Re-learning the bias during a turn would teach it that turning is rest."""
    tracker = YawTracker(still_time=0.5, bias_gain=0.2)
    tracker.calibrate([0.0] * 10)
    for _ in range(100):
        tracker.update(0.6, 0.02, moving=True)
    assert abs(tracker.bias) < math.radians(0.01)
    assert not tracker.stationary
    assert tracker.yaw == pytest.approx(1.2, abs=1e-6)


def test_driving_straight_is_not_stillness():
    """The case the accelerometer used to get wrong, and the command gets right.

    Rolling forward at a constant speed reads exactly 1 g and zero rotation,
    so an accelerometer-and-gyro stillness test calls it stationary. The
    commanded twist knows the wheels are turning.
    """
    tracker = YawTracker(still_time=0.2, bias_gain=0.5)
    tracker.calibrate([0.0])
    drift = math.radians(1.0)
    for _ in range(200):                       # driving straight, gyro quiet
        tracker.update(drift, 0.02, moving=True)
    assert not tracker.stationary
    assert abs(tracker.bias) < math.radians(0.01), (
        'the bias was re-learnt while the rover was driving')


def test_stillness_falls_back_to_the_gyro_when_no_command_is_known():
    """moving=None must not be read as "definitely moving"."""
    tracker = YawTracker(still_time=0.2, bias_gain=0.2)
    tracker.calibrate([0.0])
    for _ in range(50):
        tracker.update(0.0, 0.02, moving=None)
    assert tracker.stationary


def test_two_bytes_become_a_signed_value():
    assert MPU6050._signed(0x00, 0x01) == 1
    assert MPU6050._signed(0x7F, 0xFF) == 32767
    assert MPU6050._signed(0xFF, 0xFF) == -1
    assert MPU6050._signed(0x80, 0x00) == -32768


@pytest.mark.parametrize('angle,expected', [
    (0.0, 0.0), (math.pi / 2, math.pi / 2), (3 * math.pi, -math.pi),
    (-3 * math.pi, -math.pi), (2 * math.pi, 0.0),
])
def test_angles_wrap_into_a_single_turn(angle, expected):
    assert normalise(angle) == pytest.approx(expected)


# --------------------------------------------------- gyroscope only, enforced
def test_the_driver_never_reads_the_accelerometer():
    """An operator requirement, so it gets a test rather than a comment.

    The accelerometer registers are 0x3B..0x40. The driver must not name them,
    must not offer an accel range, and must not expose a method that returns
    acceleration. This is checked against the source because the alternative
    is checking it against hardware, and the point is to catch it before then.
    """
    source = open(os.path.join(
        os.path.dirname(__file__), '..', 'rover_obstacle_avoidance',
        'mpu6050.py')).read()
    tree = ast.parse(source)

    banned = {'_ACCEL_XOUT_H', '_ACCEL_CONFIG', '_ACCEL_RANGES', 'accel_range'}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    names |= {t.id for node in ast.walk(tree)
              if isinstance(node, ast.Assign)
              for t in node.targets if isinstance(t, ast.Name)}
    leaked = banned & names
    assert not leaked, f'accelerometer crept back into the driver: {leaked}'

    assert '0x3B' not in source, (
        'the accelerometer data register is named in the driver')
    assert not hasattr(MPU6050, 'read'), (
        'the combined accel+gyro read must not exist; use read_gyro')
    assert hasattr(MPU6050, 'read_gyro')


def test_the_accelerometer_is_put_in_standby_before_waking():
    """Not reading it is not enough; it should not be powered either."""
    source = open(os.path.join(
        os.path.dirname(__file__), '..', 'rover_obstacle_avoidance',
        'mpu6050.py')).read()
    standby = source.index('_ACCEL_STANDBY)')
    wake = source.index('_write(_PWR_MGMT_1, 0x00)')
    assert standby < wake, (
        'the accelerometer must be put in standby BEFORE the chip is woken, '
        'or it powers up for a moment first')


def test_the_node_never_reads_the_accelerometer():
    """Same guard, one level up."""
    source = open(os.path.join(
        os.path.dirname(__file__), '..', 'rover_obstacle_avoidance',
        'imu_node.py')).read()
    for banned in ('accel_range', '.read()', 'gravity'):
        assert banned not in source, (
            f'{banned!r} appears in imu_node.py; the accelerometer is not used')

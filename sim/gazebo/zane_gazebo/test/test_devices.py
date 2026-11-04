"""The emulated hardware, checked against the rover's own drivers.

Run in WSL (Unix sockets, /dev/shm):
    cd ~/zane_sim/ws/src/zane_gazebo && python3 -m pytest test -q
"""
import math
import os
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, 'hw'))


@pytest.fixture
def sim_root(tmp_path, monkeypatch):
    root = tmp_path / 'zane_sim'
    root.mkdir()
    monkeypatch.setenv('ZANE_SIM_ROOT', str(root))
    import importlib
    import lgpio
    import smbus2
    importlib.reload(lgpio)
    importlib.reload(smbus2)
    return str(root)


# ------------------------------------------------------------- ESC / lgpio
def test_lgpio_without_chip_fails_like_lgpio(sim_root):
    import lgpio
    with pytest.raises(lgpio.error):
        lgpio.gpiochip_open(4)


def test_motor_driver_pulses_reach_the_esc(sim_root):
    import lgpio
    from zane_gazebo.esc_sim import prepare_chip, read_line
    chip = os.path.join(sim_root, 'gpiochip4')
    prepare_chip(chip)
    h = lgpio.gpiochip_open(4)
    lgpio.gpio_claim_output(h, 12)
    assert read_line(chip, 12) is None            # claimed, no pulses
    lgpio.tx_pwm(h, 12, 50.0, 7.85)
    assert read_line(chip, 12) == (50.0, 7.85)
    lgpio.tx_pwm(h, 12, 50.0, 0.0)                # duty 0: line low
    assert read_line(chip, 12) is None
    with pytest.raises(lgpio.error):
        lgpio.tx_pwm(h, 13, 50.0, 7.5)            # never claimed
    lgpio.gpiochip_close(h)


def test_esc_map():
    from zane_gazebo.esc_model import Esc, MOTOR
    esc = Esc([(7.6, 0.0), (7.81, 0.5), (8.0, 1.5)],
              [(7.22, 0.0), (7.18, 1.0), (7.10, 2.0)])
    assert esc.volts(None) == 0.0
    assert esc.volts((50.0, 7.5)) == 0.0
    assert esc.volts((50.0, 7.81)) == pytest.approx(0.5)
    assert esc.volts((50.0, 7.18)) == pytest.approx(-1.0)
    assert esc.volts((50.0, 8.2)) == pytest.approx(1.5 + 0.2 / 0.19)  # on
    # the ESC reads pulse width: 7.85 % at 50 Hz is 1.57 ms, as 15.7 % at 100
    assert esc.volts((100.0, 15.62)) == pytest.approx(esc.volts((50.0, 7.81)))
    assert esc.target((50.0, 8.0)) == pytest.approx(1.5 / MOTOR['ke'])


def test_motor_constants_match_powertrain():
    from zane_gazebo.esc_model import MOTOR
    assert MOTOR['stiffness'] == pytest.approx(0.035, abs=0.001)
    assert MOTOR['friction'] == pytest.approx(0.050, abs=0.001)


# -------------------------------------------------------- MPU6050 / smbus2
@pytest.fixture
def bus(sim_root):
    from zane_gazebo.mpu6050_model import Mpu6050
    from zane_gazebo.mpu6050_sim import Bus, serve
    chip = Mpu6050(bias_dps=(0.0, 0.0, 1.8), noise_density=0.0,
                   bias_walk=0.0, reset_time=0.12, seed=1)
    server = serve(os.path.join(sim_root, 'i2c-1'), Bus({0x68: chip}))
    yield chip
    server.shutdown()


def test_rover_driver_runs_on_the_emulated_chip(bus):
    """The rover's own MPU6050 class: reset, wake, configure, read."""
    pytest.importorskip('rover_obstacle_avoidance')
    from rover_obstacle_avoidance.mpu6050 import MPU6050
    imu = MPU6050(bus=1, address=0x68)
    assert imu.who_am_i == 0x68
    assert imu.accel_standby
    assert imu.sample_rate == pytest.approx(200.0)
    assert bus.bandwidth == 20.0                   # DLPF_CFG 4
    assert bus.lsb_per_dps == 65.5                 # +/-500 deg/s
    for k in range(200):                           # 1 s still, at 200 Hz
        bus.update((0.0, 0.0, 0.0), k * 0.005)
    assert math.degrees(imu.read_gyro()[2]) == pytest.approx(1.8, abs=0.02)
    for k in range(200, 400):                      # turning left 30 deg/s
        bus.update((0.0, 0.0, math.radians(30.0)), k * 0.005)
    assert math.degrees(imu.read_gyro()[2]) == pytest.approx(31.8, abs=0.05)
    imu.close()


def test_missing_bus_and_nak(sim_root, bus):
    import errno
    import smbus2
    with pytest.raises(FileNotFoundError):
        smbus2.SMBus(3)
    b = smbus2.SMBus(1)
    with pytest.raises(OSError) as info:            # nobody at 0x69
        b.read_byte_data(0x69, 0x75)
    assert info.value.errno == errno.EREMOTEIO
    b.write_byte_data(0x68, 0x6B, 0x80)             # DEVICE_RESET
    with pytest.raises(OSError):                    # resetting: NAK
        b.read_byte_data(0x68, 0x6B)
    time.sleep(0.15)
    assert b.read_byte_data(0x68, 0x6B) == 0x40     # back, asleep
    b.close()


def test_pll_on_a_sleeping_gyro_hangs_the_chip(bus):
    from zane_gazebo.mpu6050_model import Nak
    bus.transfer([('w', [0x6B, 0x01])])            # wake onto the X PLL
    with pytest.raises(Nak):
        bus.transfer([('w', [0x75]), ('r', 1)])


# ------------------------------------------------------------- RPLIDAR A1
def test_sllidar_binning_matches_the_driver():
    from zane_gazebo.sllidar_model import Rplidar
    lidar = Rplidar(noise=0.0, dropout=0.0, speed_jitter=0.0, seed=3)
    assert lidar.multiple == 3 and lidar.bins == 1080
    # a wall 1 m ahead of the laser frame's x axis, 2 m everywhere else
    angles = np.linspace(-math.pi, math.pi, 1440)
    ranges = np.where(np.abs(angles) < math.radians(10), 1.0, 2.0)
    scans = []
    for k in range(1, 30):
        scans += lidar.feed(k * 0.025, ranges, -math.pi, 2 * math.pi / 1439)
    scan = scans[1]
    assert len(scan.ranges) == 1080
    assert scan.angle_min == -math.pi
    assert scan.angle_increment == pytest.approx(2 * math.pi / 1079)
    assert scan.scan_time == pytest.approx(1 / 13.6, rel=1e-6)
    published = np.array(scan.ranges)
    a = scan.angle_min + np.arange(1080) * scan.angle_increment
    ahead = np.abs(a) < math.radians(8)
    behind = np.abs(np.abs(a) - math.pi) < math.radians(20)
    assert np.allclose(published[ahead], 1.0, atol=0.001)
    assert np.allclose(published[behind][np.isfinite(published[behind])],
                       2.0, atol=0.001)
    # ~588 samples spread over 1080 bins, each over 3: nearly all filled
    assert np.isfinite(published).mean() > 0.97


def test_sllidar_dropout_and_range_limits():
    from zane_gazebo.sllidar_model import Rplidar
    lidar = Rplidar(noise=0.0, dropout=0.08, seed=5)
    angles = np.linspace(-math.pi, math.pi, 1440)
    ranges = np.where(angles > 0, 0.10, 20.0)      # too close / too far
    scans = []
    for k in range(1, 20):
        scans += lidar.feed(k * 0.025, ranges, -math.pi, 2 * math.pi / 1439)
    assert scans and not np.isfinite(scans[0].ranges).any()

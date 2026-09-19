#!/usr/bin/env python3
"""Check the IMU before trusting a single turn to it.

Run this once, on the floor, before the first drive with the IMU fitted. It
answers the three questions that decide whether the rover can turn:

  1. Is the board there and talking?
  2. Is the gyro's zero small and steady, so the heading does not walk away
     while the rover sits still?
  3. Does turning the rover left make the number go UP?

Question three is the one that matters most and the one nobody checks. If the
sign is wrong every correction becomes a turn the wrong way: the rover turns
away from the heading it wants, the error grows, it turns harder, and it does
that until the turn times out. Nothing downstream can catch it -- to the
planner the readings look perfectly reasonable.

Usage, on the Pi:

  python3 ~/zane_v1/tools/verify_imu.py            # live heading
  python3 ~/zane_v1/tools/verify_imu.py --drift 60 # 60 s of drift measurement
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'src', 'rover_obstacle_avoidance'))

from rover_obstacle_avoidance.mpu6050 import MPU6050, YawTracker  # noqa: E402


def calibrate(imu, tracker, seconds, rate):
    """Measure the gyro zero, with the rover held still."""
    print(f'Calibrating for {seconds:.1f}s -- DO NOT TOUCH THE ROVER')
    samples = []
    gravity = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        accel, gyro, _ = imu.read()
        samples.append(gyro[2])
        gravity.append(math.sqrt(sum(a * a for a in accel)))
        time.sleep(1.0 / rate)
    bias, spread = tracker.calibrate(samples)
    mean_gravity = sum(gravity) / len(gravity)
    print(f'  bias    {math.degrees(bias):+8.3f} deg/s '
          f'({len(samples)} samples)')
    print(f'  spread  {math.degrees(spread):8.3f} deg/s')
    print(f'  gravity {mean_gravity:8.2f} m/s^2 (want ~9.81)')
    if spread > math.radians(3.0):
        print('  WARNING: the rover was not still. Re-run it.')
    if abs(mean_gravity - 9.81) > 1.5:
        print('  WARNING: gravity is wrong. Check the accelerometer range.')
    return bias


def main():
    """Read the IMU and report what it says."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bus', type=int, default=1)
    parser.add_argument('--address', type=lambda v: int(v, 0), default=0x68)
    parser.add_argument('--rate', type=float, default=100.0,
                        help='samples per second')
    parser.add_argument('--calibrate', type=float, default=3.0,
                        help='seconds of stationary calibration')
    parser.add_argument('--invert', action='store_true',
                        help='flip the sign, for an upside-down board')
    parser.add_argument('--drift', type=float, default=0.0,
                        help='sit still for this many seconds and report how '
                             'far the heading wandered')
    args = parser.parse_args()

    imu = MPU6050(bus=args.bus, address=args.address)
    print(f'MPU6050 at 0x{args.address:02x}, WHO_AM_I 0x{imu.who_am_i:02x}, '
          f'sampling {imu.sample_rate:.0f} Hz')

    tracker = YawTracker(invert=args.invert)
    calibrate(imu, tracker, args.calibrate, args.rate)

    if args.drift > 0.0:
        print(f'\nHolding still for {args.drift:.0f}s. DO NOT TOUCH THE ROVER.')
        start = time.monotonic()
        last = start
        worst = 0.0
        while time.monotonic() - start < args.drift:
            now = time.monotonic()
            _, gyro, _ = imu.read()
            tracker.update(gyro[2], now - last)
            last = now
            worst = max(worst, abs(tracker.yaw))
            time.sleep(1.0 / args.rate)
        elapsed = time.monotonic() - start
        print(f'  drifted {math.degrees(tracker.yaw):+.2f} deg in '
              f'{elapsed:.0f}s ({math.degrees(tracker.yaw) / elapsed * 60:+.2f}'
              f' deg/min), worst excursion {math.degrees(worst):.2f} deg')
        # A turn takes a handful of seconds. Anything under a degree a minute
        # is irrelevant over that; much more and long runs will wander.
        if abs(math.degrees(tracker.yaw) / elapsed) > 0.05:
            print('  WARNING: more drift than expected. Re-calibrate on a '
                  'surface that is not vibrating, and check the board is '
                  'screwed down rather than resting on its wires.')
        imu.close()
        return

    print('\nLive heading. TURN THE ROVER LEFT BY HAND: the number must go UP.')
    print('Turn it a known 90 degrees and check it reads about +90.')
    print('If left makes it go DOWN, set invert_yaw: true in '
          'config/rover_params.yaml.')
    print('Ctrl-C to stop.\n')
    last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            accel, gyro, _ = imu.read()
            gravity = math.sqrt(sum(a * a for a in accel))
            yaw = tracker.update(gyro[2], now - last, gravity=gravity)
            last = now
            bar = int(max(-30, min(30, math.degrees(yaw) / 6.0)))
            marker = ' ' * (30 + min(bar, 0)) + '#' * abs(bar)
            print(f'\ryaw {math.degrees(yaw):+7.1f} deg  '
                  f'rate {math.degrees(gyro[2] - tracker.bias):+7.1f} deg/s  '
                  f'still={str(tracker.stationary):5} |{marker:<61}|',
                  end='', flush=True)
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        print('\nstopped')
    finally:
        imu.close()


if __name__ == '__main__':
    main()

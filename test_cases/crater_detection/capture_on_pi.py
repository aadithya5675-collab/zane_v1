#!/usr/bin/env python3
"""MONDAY SCRIPT. Measure what tilted scans of real ground actually look like.

Simulation settled the geometry and the trade between tilt, mounting height
and lookahead. It cannot settle the one number that decides whether any of it
works on the day: how much a *flat* patch of sand varies, which is what
far_tolerance has to sit above. Too tight and the rover dodges its own noise;
too loose and it drives into holes.

So this does not assume a tolerance. It measures the spread of real returns
against the flat-ground prediction and tells you what to set.

HOW TO USE IT
-------------
1. Tilt the LiDAR nose-down. Config A needs no new mount, just a wedge:
       height 0.15 m (as now), tilt 10 degrees
   Measure the real height and angle -- do not trust the wedge's marking. A
   degree of error at 10 degrees moves the predicted range by 10 percent,
   which is most of the tolerance budget.

2. Park on the flattest ground available, nothing within 2 m:
       python3 test_cases/crater_detection/capture_on_pi.py --calibrate \\
           --height 0.15 --tilt 10

   It prints the measured tilt, the spread, and a recommended tolerance. If
   the tilt it deduces disagrees with the tape measure, believe this one --
   it is fitted from hundreds of beams.

3. Put something crater-like in front of it -- a bucket, a dug hollow, a
   box on its side -- at the reported lookahead distance:
       python3 test_cases/crater_detection/capture_on_pi.py --watch

   It prints live counts of flat / boulder / crater returns. Move the object
   and watch the numbers follow it.

4. Record a few scans for offline work:
       python3 test_cases/crater_detection/capture_on_pi.py --record craters.json

Needs ROS on the path and the LiDAR running:
    source /opt/ros/jazzy/setup.bash && source ~/rover_ws/install/setup.bash
    ros2 launch sllidar_ros2 sllidar_a1_launch.py scan_mode:=Sensitivity
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tilted_lidar import TiltedLidar  # noqa: E402


def collect(count, timeout=30.0):
    """Grab ``count`` scans from /scan as (ranges, angles) pairs."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    scans = []

    class Grabber(Node):
        def __init__(self):
            super().__init__('tilt_capture')
            self.create_subscription(LaserScan, '/scan', self._cb,
                                     qos_profile_sensor_data)

        def _cb(self, msg):
            angles = (msg.angle_min
                      + np.arange(len(msg.ranges)) * msg.angle_increment)
            ranges = np.asarray(msg.ranges, dtype=float)
            ranges = np.where((ranges < msg.range_min)
                              | (ranges > msg.range_max), np.inf, ranges)
            scans.append((ranges, angles))

    rclpy.init()
    node = Grabber()
    deadline = node.get_clock().now().nanoseconds / 1e9 + timeout
    while len(scans) < count:
        rclpy.spin_once(node, timeout_sec=0.5)
        if node.get_clock().now().nanoseconds / 1e9 > deadline:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not scans:
        raise RuntimeError('no scans on /scan -- is the LiDAR running?')
    return scans


def fit_tilt(ranges, angles, height, yaw_offset):
    """Deduce the real tilt from the returns themselves.

    On flat ground r(phi) = h / (sin(tilt) cos(phi)), so r * cos(phi) is the
    constant h / sin(tilt) for every forward beam. Fitting that constant is
    far more trustworthy than a protractor against a bracket, and it folds in
    any error in the mounting height at the same time.
    """
    angles = angles - yaw_offset
    forward = np.abs(np.arctan2(np.sin(angles), np.cos(angles))) < math.radians(45)
    usable = forward & np.isfinite(ranges) & (ranges > 0.05)
    if usable.sum() < 20:
        raise RuntimeError(
            f'only {usable.sum()} usable forward returns -- is the LiDAR '
            f'tilted at all, and is there ground in front of it?')
    product = ranges[usable] * np.cos(angles[usable])
    constant = float(np.median(product))
    tilt = math.asin(min(1.0, height / constant))
    residual = product / constant - 1.0
    return math.degrees(tilt), constant, residual


def calibrate(args):
    """Measure the tilt and the flat-ground spread, and advise a tolerance."""
    scans = collect(args.scans)
    print(f'captured {len(scans)} scans')
    yaw_offset = math.radians(args.yaw_offset)

    tilts, spreads, residuals = [], [], []
    for ranges, angles in scans:
        try:
            tilt, constant, residual = fit_tilt(ranges, angles, args.height,
                                                yaw_offset)
        except RuntimeError as error:
            print(f'  skipped a scan: {error}')
            continue
        tilts.append(tilt)
        spreads.append(float(np.percentile(np.abs(residual), 95)))
        residuals.append(residual)
    if not tilts:
        raise SystemExit('no scan could be fitted; check the mounting')

    measured_tilt = float(np.median(tilts))
    all_residual = np.concatenate(residuals)
    p95 = float(np.percentile(np.abs(all_residual), 95))
    p99 = float(np.percentile(np.abs(all_residual), 99))
    lidar = TiltedLidar(height=args.height, tilt_deg=measured_tilt)

    print()
    print(f'  nominal tilt        {args.tilt:.1f} deg (what you set)')
    print(f'  MEASURED tilt       {measured_tilt:.2f} deg (believe this one)')
    print(f'  lookahead           {lidar.lookahead:.2f} m')
    print(f'  flat-ground spread  95th pct {p95:.1%}, 99th pct {p99:.1%}')
    print()
    if abs(measured_tilt - args.tilt) > 1.0:
        print(f'  NOTE: measured tilt is {measured_tilt - args.tilt:+.1f} deg '
              f'from nominal. Use the measured value in the config, or the '
              f'expected-range curve is biased and every reading with it.')
        print()

    # Sit above the noise with margin, but never so loose that a 5 cm crater
    # at this height hides under it. dr/r = d/h is the signal being measured.
    floor = 0.05 / args.height
    recommended = max(2.0 * p99, 0.05)
    print(f'  RECOMMENDED far_tolerance: {recommended:.2f}')
    print('    (twice the 99th percentile of flat-ground scatter)')
    print(f'  A 5 cm crater at {args.height:.2f} m gives about '
          f'{floor:.0%} range change.')
    if recommended > floor * 0.7:
        print()
        print('  WARNING: the noise floor is close to the crater signal.')
        print('  Shallow craters will be missed. Options, in order:')
        print('    - lower the LiDAR (sensitivity is depth/height)')
        print('    - increase the tilt (a dish needs tan(tilt) > depth/radius)')
        print('    - find flatter ground to calibrate on')
    else:
        print('  Comfortable margin: shallow craters should be detectable.')


def watch(args):
    """Print live classification counts, for waving a bucket at it."""
    lidar = TiltedLidar(height=args.height, tilt_deg=args.tilt,
                        far_tolerance=args.tolerance)
    yaw_offset = math.radians(args.yaw_offset)
    print(f'lookahead {lidar.lookahead:.2f} m -- put the test object there')
    print('flat / boulder / crater, Ctrl-C to stop')
    try:
        while True:
            ranges, angles = collect(1)[0]
            parts = lidar.classify(ranges, angles - yaw_offset)
            crater_y = (f'{np.mean(parts["crater"][:, 1]):+.2f}'
                        if len(parts['crater']) else '  -- ')
            print(f'\r  flat {len(parts["flat"]):4d}   '
                  f'boulder {len(parts["boulder"]):4d}   '
                  f'crater {len(parts["crater"]):4d}  at y={crater_y} m   ',
                  end='', flush=True)
    except KeyboardInterrupt:
        print('\nstopped')


def record(args):
    """Save raw scans to JSON for working on away from the rover."""
    scans = collect(args.scans)
    payload = {
        'height': args.height, 'nominal_tilt': args.tilt,
        'yaw_offset_deg': args.yaw_offset,
        'scans': [{'ranges': [None if not math.isfinite(r) else float(r)
                              for r in ranges],
                   'angles': [float(a) for a in angles]}
                  for ranges, angles in scans],
    }
    with open(args.record, 'w') as handle:
        json.dump(payload, handle)
    print(f'wrote {len(scans)} scans to {args.record}')


def main():
    """Dispatch to calibrate, watch or record."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--height', type=float, default=0.15,
                        help='measured LiDAR height above the ground, metres')
    parser.add_argument('--tilt', type=float, default=10.0,
                        help='nominal nose-down tilt, degrees')
    parser.add_argument('--tolerance', type=float, default=0.15,
                        help='far_tolerance for --watch')
    parser.add_argument('--yaw-offset', type=float, default=180.0,
                        help='LiDAR mounting yaw, degrees (180 on this rover)')
    parser.add_argument('--scans', type=int, default=20)
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--record', metavar='FILE')
    args = parser.parse_args()

    if args.record:
        record(args)
    elif args.watch:
        watch(args)
    else:
        calibrate(args)


if __name__ == '__main__':
    main()

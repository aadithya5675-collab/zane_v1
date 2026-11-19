#!/usr/bin/env python3
"""Dead reckoning vs LiDAR odometry (scan_odometry.py) on a real drive's bag.

Both against the scan-to-map path of real_path.py (the best estimate there is).

    python3 odometry_check.py BAG_DIR [REAL_PATH.csv]     (needs ROS for rosbag2_py)

Dead reckoning is what the seek does without seek_lidar_odometry: the
commanded speed (/cmd_vel_safe) along the gyro heading (/imu/yaw).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src', 'rover_obstacle_avoidance'))
from real_path import drop_body, read_bag  # noqa: E402, I100

from rover_obstacle_avoidance.scan_odometry import ScanOdometry  # noqa: E402


def commands(path):
    """The commanded speeds in a bag: (t, linear m/s) rows."""
    import rosbag2_py
    from geometry_msgs.msg import Twist
    from rclpy.serialization import deserialize_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    out = []
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        if topic == '/cmd_vel_safe':
            out.append((stamp * 1e-9, deserialize_message(data, Twist).linear.x))
    return np.array(out).reshape(-1, 2)


def main():
    """Print both paths' error against the reference, if one is given."""
    bag = sys.argv[1]
    scans, yaws = read_bag(bag)
    cmd = commands(bag)
    gyro = lambda t: float(np.interp(t, yaws[:, 0], yaws[:, 1]))  # noqa: E731
    speed = lambda t: float(cmd[np.searchsorted(cmd[:, 0], t) - 1, 1]) \
        if len(cmd) and t >= cmd[0, 0] else 0.0  # noqa: E731
    t0, yaw0 = scans[0][0], gyro(scans[0][0])
    dr, lo = np.zeros(2), np.zeros(2)
    odo = ScanOdometry()
    rows, misses, last = [], 0, t0
    for t, pts in scans:
        dt, last = t - last, t
        yaw = gyro(t) - yaw0
        step = speed(t - dt) * dt * np.array([math.cos(yaw), math.sin(yaw)])
        dr = dr + step
        guess = lo + step
        m = odo.step(drop_body(pts), yaw, guess)
        misses += m is None
        lo = np.array(m) if m is not None else guess
        rows.append((t - t0, *dr, *lo))
    rows = np.array(rows)
    length = lambda xy: float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))  # noqa: E731
    print(f'{os.path.basename(bag.rstrip("/"))}: {rows[-1, 0]:.0f} s, {len(rows)} scans, '
          f'{misses} unmatched; path dead reckoning {length(rows[:, 1:3]):.2f} m, '
          f'LiDAR odometry {length(rows[:, 3:5]):.2f} m')
    if len(sys.argv) > 2:
        ref = np.genfromtxt(sys.argv[2], delimiter=',', names=True)
        rx = np.interp(rows[:, 0], ref['t'], ref['x'])
        ry = np.interp(rows[:, 0], ref['t'], ref['y'])
        for name, cols in (('dead reckoning', (1, 2)), ('LiDAR odometry', (3, 4))):
            err = np.hypot(rows[:, cols[0]] - rx, rows[:, cols[1]] - ry)
            print(f'  {name:15s} vs scan-to-map path ({length(np.column_stack((rx, ry))):.2f} m): '
                  f'error median {np.median(err):.2f} m, max {err.max():.2f} m, '
                  f'end {err[-1]:.2f} m')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Real turn rates from drive bags: every stretch of a constant pivot command
(no forward speed) lasting >= 1 s, and the gyro's rate over its second half.

    source /opt/ros/jazzy/setup.bash
    python3 bag_turns.py BAG_DIR [BAG_DIR ...]

The twin's tyres (esc_calibration.yaml mu_lateral / slip_longitudinal) are
fitted to these (calibrate.py --measure --turns-only --mu .. --slip ..).
"""
import sys
from collections import defaultdict

import numpy as np
import rosbag2_py
from geometry_msgs.msg import Twist
from rclpy.serialization import deserialize_message
from std_msgs.msg import Float32


def segments(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    cmds, yaws = [], []
    while r.has_next():
        topic, data, st = r.read_next()
        t = st * 1e-9
        if topic == '/cmd_vel_safe':
            m = deserialize_message(data, Twist)
            cmds.append((t, m.linear.x, m.angular.z))
        elif topic == '/imu/yaw':
            yaws.append((t, deserialize_message(data, Float32).data))
    if len(cmds) < 2 or len(yaws) < 2:
        return []
    c, y = np.array(cmds), np.array(yaws)
    y[:, 1] = np.unwrap(y[:, 1])
    out, s = [], 0
    for i in range(1, len(c) + 1):
        if i == len(c) or abs(c[i, 1] - c[s, 1]) > 1e-3 or abs(c[i, 2] - c[s, 2]) > 1e-3:
            t0, t1 = c[s, 0], c[i - 1, 0]
            if t1 - t0 >= 1.0 and abs(c[s, 2]) > 0.05 and abs(c[s, 1]) < 1e-3:
                a = (t0 + t1) / 2                           # skip the spin-up
                ya = np.interp([a, t1], y[:, 0], y[:, 1])
                out.append((abs(c[s, 2]), abs(ya[1] - ya[0]) / (t1 - a), t1 - t0))
            s = i
    return out


def main():
    table = defaultdict(list)
    for bag in sys.argv[1:]:
        for cmd, rate, dur in segments(bag):
            table[round(cmd, 2)].append((rate, dur))
    for cmd in sorted(table):
        rates = [r for r, _ in table[cmd]]
        print(f'cmd {cmd:.2f} rad/s: real {np.median(rates):.3f} rad/s median of {len(rates)} '
              f'(range {min(rates):.3f}-{max(rates):.3f})')


if __name__ == '__main__':
    main()

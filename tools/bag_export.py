#!/usr/bin/env python3
"""A drive's bag as a plain .npz for tools/replay_seek.py (no ROS needed to
replay): raw scans, gyro headings, camera hazards with their age, the
navigator's status and commands -- each with its receive time.

    python3 tools/bag_export.py ~/bags/NAME            -> ~/bags/NAME.npz
"""
import sys

import numpy as np
import rosbag2_py
from geometry_msgs.msg import PoseArray, Twist
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String


def main():
    bag = sys.argv[1].rstrip('/')
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    scans, yaws, hazards, nav, cmd = [], [], [], [], []
    while r.has_next():
        topic, data, stamp = r.read_next()
        t = stamp / 1e9
        if topic == '/scan':
            m = deserialize_message(data, LaserScan)
            scans.append((t, np.asarray(m.ranges, np.float32), m.angle_min,
                          m.angle_increment, m.range_min, m.range_max, m.scan_time))
        elif topic == '/imu/yaw':
            yaws.append((t, deserialize_message(data, Float32).data))
        elif topic == '/camera/hazards':
            m = deserialize_message(data, PoseArray)
            sent = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
            hazards.append((t, t - sent if sent > 0 else 0.0,
                            np.array([(p.position.x, p.position.y) for p in m.poses]).reshape(-1, 2),
                            np.array([int(round(p.position.z)) for p in m.poses]),
                            np.array([int(round(p.orientation.z)) for p in m.poses])))
        elif topic == '/nav_status':
            nav.append((t, deserialize_message(data, String).data))
        elif topic == '/cmd_vel_safe':
            m = deserialize_message(data, Twist)
            cmd.append((t, m.linear.x, m.angular.z))
    out = bag + '.npz'
    np.savez_compressed(out, scans=np.array(scans, dtype=object), yaws=np.array(yaws),
                        hazards=np.array(hazards, dtype=object),
                        nav=np.array(nav, dtype=object), cmd=np.array(cmd))
    print(f'{out}: {len(scans)} scans, {len(yaws)} headings, {len(hazards)} camera frames, '
          f'{len(nav)} statuses')


if __name__ == '__main__':
    main()

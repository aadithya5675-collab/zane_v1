#!/usr/bin/env python3
"""A drive's bag as a timeline: navigator decisions (when they change), the
camera's hazards (per detection: kind, x range, y range in the body frame),
and the LiDAR's nearest return in a +-20 deg cone ahead.

    python3 tools/bag_timeline.py ~/bags/NAME [--laser-yaw-deg 0]
"""
import argparse
import math

import numpy as np
import rosbag2_py
from geometry_msgs.msg import PoseArray
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String

KINDS = ('rock', 'crater', 'obstacle')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--laser-yaw-deg', type=float, default=0.0)
    a = ap.parse_args()
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id='mcap'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    t0, last, yaw, ahead = None, '', 0.0, float('nan')
    while r.has_next():
        topic, data, stamp = r.read_next()
        t0 = t0 or stamp
        s = (stamp - t0) / 1e9
        if topic == '/imu/yaw':
            yaw = math.degrees(deserialize_message(data, Float32).data)
        elif topic == '/scan':
            m = deserialize_message(data, LaserScan)
            rng = np.asarray(m.ranges)
            ang = m.angle_min + np.arange(len(rng)) * m.angle_increment + math.radians(a.laser_yaw_deg)
            ang = (ang + math.pi) % (2 * math.pi) - math.pi
            ok = np.isfinite(rng) & (rng > 0.2) & (np.abs(ang) < math.radians(20))
            ahead = float(rng[ok].min()) if ok.any() else float('nan')
        elif topic == '/camera/hazards':
            m = deserialize_message(data, PoseArray)
            groups = {}
            for p in m.poses:
                groups.setdefault(int(p.position.z), (int(p.orientation.z), []))[1].append(
                    (p.position.x, p.position.y))
            text = ' | '.join(f'{KINDS[k][0]} x{min(q[0] for q in v):.2f}-{max(q[0] for q in v):.2f} '
                              f'y{min(q[1] for q in v):+.2f}..{max(q[1] for q in v):+.2f}'
                              for k, v in groups.values())
            print(f'{s:6.1f} CAM  yaw{yaw:+5.0f} lidar-ahead {ahead:.2f}  {text}')
        elif topic == '/nav_status':
            msg = deserialize_message(data, String).data
            key = msg.split(' v=')[0] + msg.split('reason=')[-1][:40]
            if key != last:
                print(f'{s:6.1f} NAV  {msg.split(" v=")[0]} | {msg.split("reason=")[-1][:80]}')
                last = key


if __name__ == '__main__':
    main()

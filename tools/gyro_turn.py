#!/usr/bin/env python3
"""Turn on the spot by a gyro-measured angle (needs imu_node and the motor
driver running): left +, right -. Slows over the last 20 deg, stops within
``--tol``, gives up after ``--timeout`` s.

    python3 tools/gyro_turn.py 90
"""
import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('degrees', type=float)
    ap.add_argument('--rate', type=float, default=1.0, help='rad/s commanded')
    ap.add_argument('--tol', type=float, default=3.0)
    ap.add_argument('--timeout', type=float, default=20.0)
    a = ap.parse_args()
    rclpy.init()
    node = Node('gyro_turn')
    yaw = {'now': None}
    node.create_subscription(Float32, '/imu/yaw', lambda m: yaw.__setitem__('now', m.data),
                             qos_profile_sensor_data)
    pub = node.create_publisher(Twist, '/cmd_vel_safe', 10)
    t0 = time.monotonic()
    while yaw['now'] is None and time.monotonic() - t0 < 30:
        rclpy.spin_once(node, timeout_sec=0.1)
    if yaw['now'] is None:
        print('no /imu/yaw')
        return
    start, goal = yaw['now'], math.radians(a.degrees)
    t0 = time.monotonic()
    turned = 0.0
    while time.monotonic() - t0 < a.timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
        turned = math.atan2(math.sin(yaw['now'] - start), math.cos(yaw['now'] - start))
        if abs(goal) > math.pi * 0.9:              # past 162 deg: keep the sign of travel
            turned = turned if turned * goal >= 0 else turned + math.copysign(2 * math.pi, goal)
        left = goal - turned
        if abs(math.degrees(left)) <= a.tol:
            break
        scale = min(1.0, max(0.6, abs(math.degrees(left)) / 20.0))
        msg = Twist()
        msg.angular.z = math.copysign(a.rate * scale, left)
        pub.publish(msg)
    for _ in range(5):
        pub.publish(Twist())
        time.sleep(0.05)
    print(f'turned {math.degrees(turned):+.1f} deg (asked {a.degrees:+.0f}) in {time.monotonic() - t0:.1f} s')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

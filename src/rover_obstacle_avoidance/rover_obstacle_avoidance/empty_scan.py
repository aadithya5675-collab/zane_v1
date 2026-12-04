#!/usr/bin/env python3
"""Camera-only runs: an empty /scan at 10 Hz in place of the (covered) LiDAR.

The navigator's loop runs once per scan. With the LiDAR covered and not
started (seek.launch.py start_lidar:=false), this publishes scans with no
returns (every range +inf), so the loop runs and plans on the camera's
hazards alone. It is only a clock: nothing in it is an obstacle.

    ros2 run rover_obstacle_avoidance empty_scan   (or launch scan_clock:=true)
"""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def main():
    rclpy.init()
    node = Node('empty_scan')
    pub = node.create_publisher(LaserScan, '/scan', 10)
    n = 360

    def tick():
        msg = LaserScan()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = 'laser'
        msg.angle_min, msg.angle_max = -math.pi, math.pi
        msg.angle_increment = 2 * math.pi / n
        msg.scan_time, msg.range_min, msg.range_max = 0.1, 0.15, 16.0
        msg.ranges = [math.inf] * n
        pub.publish(msg)

    node.create_timer(0.1, tick)
    rclpy.spin(node)


if __name__ == '__main__':
    main()

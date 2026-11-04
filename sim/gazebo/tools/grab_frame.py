#!/usr/bin/env python3
"""Save one frame of the simulated webcam, annotated as marker_node sees it.

    source ~/zane_sim/tools/env.sh
    python3 ~/zane_sim/tools/grab_frame.py out.png
"""
import sys

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rover_obstacle_avoidance.aruco_target import MarkerLocator
from sensor_msgs.msg import Image


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'frame.png'
    rclpy.init()
    node = rclpy.create_node('grab_frame')
    got = []
    node.create_subscription(Image, '/sim/camera/image', got.append,
                             qos_profile_sensor_data)
    while not got and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=1.0)
    msg = got[0]
    frame = np.frombuffer(msg.data, np.uint8).reshape(
        msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    locator = MarkerLocator(fx=690.0, camera_yaw_deg=3.9)
    sighting = locator.locate(frame)
    cv2.imwrite(out, locator.draw(frame.copy(), sighting))
    print(f'{out}: {msg.width}x{msg.height}, {sighting}')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

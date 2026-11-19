#!/usr/bin/env python3
"""Save webcam frames together with the LiDAR scan taken at the same moment.

For the camera hazard detector's real training data (docs/CAMERA_HAZARDS.md):
the LiDAR knows exactly where every block is, so its returns, projected into
the frame, label the blocks the camera sees (tools/label_pairs.py).

Needs /scan (tools/lidar_up.sh) and the webcam free (marker_node stopped).

    python3 tools/capture_pairs.py --out ~/pairs/run1 --rate 2 --seconds 120
"""
import argparse
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from rover_obstacle_avoidance.scan_geometry import scan_to_points


class Pairs(Node):
    def __init__(self, args):
        super().__init__('capture_pairs')
        self.args = args
        self.scan = None
        self.lock = threading.Lock()
        self.create_subscription(LaserScan, '/scan', self._scan, 10)

    def _scan(self, msg):
        pts = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment,
                             msg.range_min, msg.range_max,
                             yaw_offset=np.radians(self.args.yaw_offset))
        with self.lock:
            self.scan = (time.time(), pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--rate', type=float, default=2.0)
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--yaw-offset', type=float, default=180.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rclpy.init()
    node = Pairs(args)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # numbering continues, so several captures (rover turned by hand) share one folder
    n = sum(f.endswith('.jpg') for f in os.listdir(args.out))
    start, last = time.time(), 0.0
    while time.time() - start < args.seconds:
        ok, frame = cap.read()            # read every frame: the newest wins
        if not ok:
            time.sleep(0.05)
            continue
        now = time.time()
        if now - last < 1.0 / args.rate:
            continue
        with node.lock:
            scan = node.scan
        if scan is None or now - scan[0] > 0.3:
            continue
        last = now
        name = os.path.join(args.out, f'{n:05d}')
        cv2.imwrite(name + '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        np.save(name + '.npy', scan[1].astype(np.float32))
        n += 1
        print(f'saved {n}', flush=True)
    cap.release()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

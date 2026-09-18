#!/usr/bin/env python3
"""Capture raw LaserScan frames to JSON for offline planner development."""
import json
import math
import sys

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class Capture(Node):
    def __init__(self, n, out):
        super().__init__("scan_capture")
        self.n = n
        self.out = out
        self.frames = []
        self.create_subscription(LaserScan, "/scan", self.cb, 10)

    def cb(self, msg):
        if len(self.frames) >= self.n:
            return
        self.frames.append({
            "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "frame_id": msg.header.frame_id,
            "angle_min": msg.angle_min,
            "angle_max": msg.angle_max,
            "angle_increment": msg.angle_increment,
            "time_increment": msg.time_increment,
            "scan_time": msg.scan_time,
            "range_min": msg.range_min,
            "range_max": msg.range_max,
            "ranges": [None if not math.isfinite(r) else round(float(r), 4)
                       for r in msg.ranges],
            "intensities": [round(float(i), 1) for i in msg.intensities][:0],
        })
        print(f"captured {len(self.frames)}/{self.n}", flush=True)
        if len(self.frames) >= self.n:
            with open(self.out, "w") as fh:
                json.dump(self.frames, fh)
            print("WROTE " + self.out, flush=True)
            raise SystemExit(0)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/scan_frames.json"
    rclpy.init()
    node = Capture(n, out)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()

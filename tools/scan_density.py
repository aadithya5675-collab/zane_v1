#!/usr/bin/env python3
"""Report how many beams per scan actually return a range."""
import math
import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def main():
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    rclpy.init()
    node = Node("scan_density")
    got = []

    def cb(msg):
        valid = [r for r in msg.ranges if math.isfinite(r)]
        got.append((len(msg.ranges), len(valid),
                    min(valid) if valid else -1,
                    max(valid) if valid else -1))

    node.create_subscription(LaserScan, "/scan", cb, 10)
    start = time.time()
    while time.time() - start < 8 and len(got) < want:
        rclpy.spin_once(node, timeout_sec=0.5)
    if got:
        print("bins=%d frames=%d valid_per_frame=%s" % (
            got[0][0], len(got), [g[1] for g in got]))
        print("range span: min=%.3f max=%.3f" % (
            min(g[2] for g in got if g[2] > 0),
            max(g[3] for g in got)))
    else:
        print("NO DATA")
    rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure the webcam's focal length with the printed marker.

Stand the marker square-on, straight ahead of the camera, at a distance you
have taped from the camera LENS to the marker face (2.00 m is good), then:

    python3 tools/marker_calibrate.py --distance 2.0 [--size 0.18]

It averages the marker's apparent height over ~3 s and prints the
``camera_fx`` to put in rover_params.yaml (marker_node section). Run it with
the navigation stack stopped: only one process can hold the webcam.
"""
import argparse
import math
import os
import statistics
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src',
                                'rover_obstacle_avoidance'))
from rover_obstacle_avoidance.aruco_target import MarkerLocator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--distance', type=float, required=True,
                    help='lens to marker face, metres')
    ap.add_argument('--size', type=float, default=0.18,
                    help='black square side as printed, metres')
    ap.add_argument('--id', type=int, default=0)
    ap.add_argument('--device', default='/dev/video0')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--seconds', type=float, default=3.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f'cannot open {args.device}')
    locator = MarkerLocator(marker_id=args.id, marker_size=args.size,
                            camera_x=0.0)
    edges, offsets = [], []
    width = None
    end = time.time() + args.seconds
    while time.time() < end:
        ok, frame = cap.read()
        if not ok:
            continue
        width = frame.shape[1]
        s = locator.locate(frame)
        if s is not None:
            edges.append(s.pixel_height)
            offsets.append(s.centre_px[0] - width / 2.0)
    cap.release()
    if len(edges) < 5:
        sys.exit(f'marker id {args.id} seen in only {len(edges)} frames; '
                 f'check lighting and that it is in view')
    edge = statistics.median(edges)
    off = statistics.median(offsets)
    fx = args.distance * edge / args.size
    hfov = math.degrees(2.0 * math.atan(width / 2.0 / fx))
    print(f'frames with marker: {len(edges)}')
    print(f'marker height: {edge:.1f} px, centre {off:+.0f} px from middle')
    print(f'camera_fx: {fx:.1f}    (horizontal FOV {hfov:.1f} deg at '
          f'{width} px wide)')
    if abs(off) > 0.1 * width:
        print('note: the marker was not near the middle of the image; for '
              'the best number put it straight ahead and run again')


if __name__ == '__main__':
    main()

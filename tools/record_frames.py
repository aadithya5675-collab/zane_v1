#!/usr/bin/env python3
"""Camera frames for training, motors untouched: ground-metered exposure
(exposure.py, as in a drive), ``--fps`` frames a second to DIR until Ctrl-C.

    python3 tools/record_frames.py ~/arena_frames --fps 3
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src',
                                'rover_obstacle_avoidance'))
from rover_obstacle_avoidance.exposure import next_exposure  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--fps', type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cap = cv2.VideoCapture('/dev/video0', cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    exposure = 60.0
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    n, last, k = len(os.listdir(a.out)), 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            k += 1
            if k % 10 == 0:
                gray = cv2.cvtColor(frame[int(0.6 * frame.shape[0]):, ::4], cv2.COLOR_BGR2GRAY)
                e = next_exposure(gray, exposure)
                if abs(e - exposure) >= 1:
                    exposure = e
                    cap.set(cv2.CAP_PROP_EXPOSURE, e)
            if time.monotonic() - last >= 1.0 / a.fps:
                last = time.monotonic()
                cv2.imwrite(os.path.join(a.out, f'{n:05d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                n += 1
                if n % 30 == 0:
                    print(f'{n} frames, exposure {exposure:.0f}', flush=True)
    except KeyboardInterrupt:
        pass
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
    cap.release()
    print(f'{n} frames in {a.out}')


if __name__ == '__main__':
    main()

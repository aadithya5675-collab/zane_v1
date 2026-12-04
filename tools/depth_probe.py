#!/usr/bin/env python3
"""Prototype: anything standing on the floor, from Depth Anything V2 Small.

The model gives relative inverse depth d for every pixel (scale and offset
unknown). On a flat floor the true inverse depth rises linearly with the
image row below the horizon, so d over the floor is a straight line in the
row: d ~ a * row + b. Fit that line on the bottom rows (taken to be floor),
then any pixel clearly NEARER than the floor at its own row stands up from
it: an obstacle, whatever it is. Per column the lowest such pixel is its foot.

    python tools/depth_probe.py MODEL.onnx FRAME.jpg [...] --out DIR
"""
import argparse
import os
import time

import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src',
                                'rover_obstacle_avoidance'))

from rover_obstacle_avoidance.depth_obstacles import depth, obstacles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('frames', nargs='+')
    ap.add_argument('--out', default='.')
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    import onnxruntime as ort
    opts = ort.SessionOptions()
    if a.threads:
        opts.intra_op_num_threads = a.threads
    s = ort.InferenceSession(a.model, opts, providers=['CPUExecutionProvider'])
    os.makedirs(a.out, exist_ok=True)
    for name in a.frames:
        f = cv2.imread(name)
        t = time.perf_counter()
        d = depth(s, f)
        ms = (time.perf_counter() - t) * 1000
        mask, feet, line = obstacles(d)
        h, w = d.shape
        view = cv2.resize(f, (w, h))
        view[mask] = (0.5 * view[mask] + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        for u, v in enumerate(feet):
            if v >= 0:
                cv2.circle(view, (u, int(v)), 1, (0, 255, 0), -1)
        dn = cv2.applyColorMap(cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                               cv2.COLORMAP_INFERNO)
        cv2.imwrite(os.path.join(a.out, os.path.basename(name)), np.hstack([view, dn]))
        print(f'{os.path.basename(name)}: {ms:.0f} ms, floor line a={line[0]:.3f} b={line[1]:.2f}, '
              f'{int((feet >= 0).sum())}/{w} columns with an obstacle')


if __name__ == '__main__':
    main()

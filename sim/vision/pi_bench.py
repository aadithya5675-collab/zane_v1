"""Time a hazard model through the rover's own HazardDetector and count what it
finds on held-out test images, the same way on the PC and on the Pi (no ROS).

    python3 sim/vision/pi_bench.py <model.onnx> [<testpack dir>] [--threads 2,4]

testpack: folders <set>/images + <set>/labels (YOLO txt, classes rock 0, crater 1,
obstacle 2, heap 3), e.g. copies of datasets/merged/test_<set>. Timing is the
whole detect() call (letterbox + blob + forward + decode) on a 1280 x 720 frame.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src', 'rover_obstacle_avoidance'))
from rover_obstacle_avoidance.hazard_detector import HazardDetector  # noqa: E402

NAMES = {'rock': 0, 'crater': 1, 'obstacle': 2}


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def score(net, folder, iou_min=0.3):
    """{class: [targets, found, false]} over one test set."""
    import cv2
    out = {c: [0, 0, 0] for c in (1, 2)}
    for img in sorted(glob.glob(os.path.join(folder, 'images', '*'))):
        im = cv2.imread(img)
        h, w = im.shape[:2]
        lab = os.path.join(folder, 'labels', os.path.splitext(os.path.basename(img))[0] + '.txt')
        gt = {1: [], 2: []}
        for line in open(lab).read().split('\n') if os.path.exists(lab) else []:
            v = line.split()
            if v and int(v[0]) in gt:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                gt[int(v[0])].append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        found = net.detect(im)
        for c in (1, 2):
            pred = [box for name, _, box in found if NAMES.get(name) == c]
            out[c][0] += len(gt[c])
            out[c][1] += sum(any(iou(g, p) >= iou_min for p in pred) for g in gt[c])
            out[c][2] += sum(not any(iou(g, p) >= iou_min for g in gt[c]) for p in pred)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('testpack', nargs='?')
    ap.add_argument('--threads', default='2,4')
    ap.add_argument('--conf', type=float, default=0.4)
    a = ap.parse_args()
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    for t in (int(x) for x in a.threads.split(',')):
        net = HazardDetector(a.model, size=416, height=256, conf=a.conf, threads=t)
        for _ in range(5):
            net.detect(frame)
        ms = []
        for _ in range(40):
            s = time.perf_counter()
            net.detect(frame)
            ms.append((time.perf_counter() - s) * 1000)
        print(f'{os.path.basename(a.model)} {net.backend} threads {t}: '
              f'median {np.median(ms):.1f} ms, p90 {np.percentile(ms, 90):.1f} ms', flush=True)
    if not a.testpack:
        return
    print('| set | craters found/targets | false craters | obstacles found/targets | false obstacles |')
    print('|---|---|---|---|---|')
    tot = {1: [0, 0, 0], 2: [0, 0, 0]}
    for folder in sorted(glob.glob(os.path.join(a.testpack, '*'))):
        r = score(net, folder)
        for c in (1, 2):
            tot[c] = [x + y for x, y in zip(tot[c], r[c])]
        print(f'| {os.path.basename(folder)} | {r[1][1]}/{r[1][0]} | {r[1][2]} | {r[2][1]}/{r[2][0]} | {r[2][2]} |',
              flush=True)
    print(f'| **all** | {tot[1][1]}/{tot[1][0]} | {tot[1][2]} | {tot[2][1]}/{tot[2][0]} | {tot[2][2]} |')


if __name__ == '__main__':
    main()

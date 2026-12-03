#!/usr/bin/env python3
"""YOLO labels for blocks at tape-measured spots (camera-only, no LiDAR).

Each block is a 0.20 m wide x 0.13 m deep x 0.20 m tall box whose near face's
bottom middle is at FWD,LEFT from the lens; with the fitted camera pose
(rover_params: camera_height / pitch / roll / yaw) its corners project to an
exact box in the frame. --back B: the rover was slid B m straight back since
the spots were measured.

    python tools/label_taped.py OUT_DIR FRAME.jpg --block 1.0,0 --block 1.5,0.4 [--back 0.5]
"""
import argparse
import math
import os
import shutil
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src', 'rover_obstacle_avoidance'))
from rover_obstacle_avoidance.camera_ground import CameraGround  # noqa: E402

OBSTACLE = 2


def box(cam, fwd, left, w=1280, h=720):
    pts = []
    for dx in (0.0, 0.13):
        for dy in (-0.10, 0.10):
            for z in (0.0, 0.20):
                p = cam.project((cam.x + fwd + dx, left + dy, z))
                if p is not None:
                    pts.append(p)
    if len(pts) < 8:
        return None
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    u0, u1 = max(0.0, min(us)), min(w - 1.0, max(us))
    v0, v1 = max(0.0, min(vs)), min(h - 1.0, max(vs))
    return (u0, v0, u1, v1) if u1 - u0 > 6 and v1 - v0 > 6 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('frames', nargs='+')
    ap.add_argument('--block', action='append', required=True, metavar='FWD,LEFT')
    ap.add_argument('--back', type=float, default=0.0)
    ap.add_argument('--height', type=float, default=0.125)
    ap.add_argument('--pitch', type=float, default=-17.1)
    ap.add_argument('--roll', type=float, default=4.2)
    ap.add_argument('--yaw', type=float, default=-2.1)
    ap.add_argument('--sheet', default='')
    a = ap.parse_args()
    cam = CameraGround(690, 690, 640, 360, a.height, pitch_up=math.radians(a.pitch),
                       x=0.285, yaw=math.radians(a.yaw), roll=math.radians(a.roll),
                       max_range=10.0)
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    for name in a.frames:
        img = cv2.imread(name)
        h, w = img.shape[:2]
        lines = []
        for b in a.block:
            f, l = (float(c) for c in b.split(','))
            bb = box(cam, f + a.back, l, w, h)
            if bb is None:
                continue
            u0, v0, u1, v1 = bb
            lines.append(f'{OBSTACLE} {(u0 + u1) / 2 / w:.6f} {(v0 + v1) / 2 / h:.6f} '
                         f'{(u1 - u0) / w:.6f} {(v1 - v0) / h:.6f}')
            cv2.rectangle(img, (int(u0), int(v0)), (int(u1), int(v1)), (0, 255, 0), 2)
        stem = f'taped_b{a.back:.2f}_' + os.path.splitext(os.path.basename(name))[0]
        shutil.copy(name, os.path.join(a.out, 'images', stem + '.jpg'))
        with open(os.path.join(a.out, 'labels', stem + '.txt'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        if a.sheet:
            cv2.imwrite(a.sheet, cv2.resize(img, (640, 360)))
        print(stem, len(lines), 'boxes')


if __name__ == '__main__':
    main()

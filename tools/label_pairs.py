#!/usr/bin/env python3
"""Label real webcam frames from the LiDAR (docs/CAMERA_HAZARDS.md).

Input: NNNNN.jpg + NNNNN.npy pairs (marker_node frame_dump_dir, or
tools/capture_pairs.py): a raw frame and the LiDAR's points (body frame,
metres) at the same moment. The LiDAR knows exactly where each block is;
its returns, projected through the measured camera (rover_params.yaml),
give the block's box in the frame:

* a cluster of returns 7-35 cm across, 0.25-1.8 m from the camera, with
  no other return within 30 cm of its middle (chair legs and clutter have
  neighbours), and dull grey-brown in the frame (a bag, a bucket, jeans
  are coloured or dark), is a block: its box spans the cluster's columns, from its foot on the floor
  (z = 0) to ``--height`` (paver blocks: 0.20 m) -> class ``obstacle``;
* a frame taken while the rover moved, or within 1.5 s after (the webcam's
  frame lags the scan: just after a turn it still shows the view before
  it), is skipped: the frame and the scan would not agree;
* everything else near the rover stays background -- which is what the
  floor needs to be: the simulated-only detector called bare concrete a rock;
* the frame above the floor 2 m ahead is greyed out (except the boxes):
  out there the LiDAR labels are not trusted (people's legs, bags, blocks
  out of range), and the rover acts on camera hazards within 1.5 m only.

Writes a YOLO dataset (images/, labels/) and a contact sheet to check by eye.

    python tools/label_pairs.py PAIRS_DIR OUT_DIR [--every 1] [--sheet sheet.jpg]
"""
import argparse
import math
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src', 'rover_obstacle_avoidance'))
from rover_obstacle_avoidance.camera_ground import CameraGround  # noqa: E402

OBSTACLE = 2            # hazard_detector.CLASSES index


def camera(args):
    return CameraGround(fx=args.fx, fy=args.fx, cx=args.width / 2, cy=args.height_px / 2,
                        height=args.cam_height, pitch_up=math.radians(args.pitch),
                        x=args.cam_x, y=0.0, yaw=math.radians(args.yaw), max_range=10.0)


def clusters(points, gap=0.08):
    """Returns ordered by bearing, split where neighbours are > gap apart."""
    if not len(points):
        return []
    order = np.argsort(np.arctan2(points[:, 1], points[:, 0]))
    pts = points[order]
    out, cur = [], [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - cur[-1])) <= gap:
            cur.append(p)
        else:
            out.append(np.array(cur))
            cur = [p]
    out.append(np.array(cur))
    return out


def moved(a, b, tol=0.03):
    """Did the scene move between two scans (median nearest distance)?"""
    if a is None or b is None or len(a) < 20 or len(b) < 20:
        return True
    a = a[np.hypot(a[:, 0], a[:, 1]) < 3.0]
    b = b[np.hypot(b[:, 0], b[:, 1]) < 3.0]
    if len(a) < 10 or len(b) < 10:
        return True
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)
    return float(np.median(d)) > tol


def looks_like_block(img, box, args):
    """Paver blocks are dull grey-brown concrete: a bag, a bucket, jeans or a
    chair seat is either strongly coloured or dark. The middle of the box,
    in HSV: median saturation and brightness."""
    u0, v0, u1, v1 = (int(round(c)) for c in box)
    du, dv = (u1 - u0) // 4, (v1 - v0) // 4
    patch = img[v0 + dv:v1 - dv, u0 + du:u1 - du]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    sat, val = np.median(hsv[..., 1]), np.median(hsv[..., 2])
    return sat <= args.max_sat and val >= args.min_val


def boxes(points, cam, args):
    """Obstacle boxes (u0, v0, u1, v1) for the block-sized clusters in view."""
    found = []
    for c in clusters(points):
        if len(c) < 3:
            continue
        # a block stands alone: furniture legs and clutter have neighbours
        centre = c.mean(0)
        near = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
        if np.sum(near < args.isolation) > len(c):
            continue
        width = float(np.hypot(*(c[0] - c[-1])))
        dist = float(np.min(np.hypot(c[:, 0] - args.cam_x, c[:, 1])))
        if not (args.min_width <= width <= args.max_width and 0.25 <= dist <= args.max_range):
            continue
        uv = []
        for x, y in c:
            for z in (0.0, args.block_height):
                p = cam.project((float(x), float(y), z))
                if p is not None:
                    uv.append(p)
        if len(uv) < 4:
            continue
        uv = np.array(uv)
        u0, v0 = uv.min(0)
        u1, v1 = uv.max(0)
        pad = 0.02 * args.fx / max(dist, 0.3)          # the faces the LiDAR missed
        u0, u1 = u0 - pad, u1 + pad
        if u1 < 0 or u0 > args.width or v1 < 0 or v0 > args.height_px:
            continue
        u0, u1 = max(0.0, u0), min(args.width - 1.0, u1)
        v0, v1 = max(0.0, v0), min(args.height_px - 1.0, v1)
        if u1 - u0 < 6 or v1 - v0 < 6:
            continue
        found.append((u0, v0, u1, v1))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs')
    ap.add_argument('out')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--sheet', default='')
    ap.add_argument('--prefix', default='real')
    # the camera, as in rover_params.yaml (measured 2026-11-06)
    ap.add_argument('--cam-height', type=float, default=0.134)
    ap.add_argument('--pitch', type=float, default=-11.0)
    ap.add_argument('--yaw', type=float, default=-1.0)
    ap.add_argument('--cam-x', type=float, default=0.30)
    ap.add_argument('--fx', type=float, default=690.0)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height-px', type=int, default=720)
    ap.add_argument('--block-height', type=float, default=0.20)
    ap.add_argument('--min-width', type=float, default=0.07)
    ap.add_argument('--max-width', type=float, default=0.35)
    ap.add_argument('--max-range', type=float, default=1.8)
    ap.add_argument('--mask-beyond', type=float, default=2.0,
                    help='grey out the frame above the floor row this far '
                         'ahead (m), except the labelled boxes; 0 = off')
    ap.add_argument('--isolation', type=float, default=0.30)
    ap.add_argument('--still', type=int, default=3,
                    help='scans back (2 Hz) that must match: the frame lags')
    ap.add_argument('--max-sat', type=float, default=120)
    ap.add_argument('--min-val', type=float, default=70)
    args = ap.parse_args()
    cam = camera(args)

    names = sorted(f[:-4] for f in os.listdir(args.pairs) if f.endswith('.npy'))
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    history, kept, objects, tiles = [], 0, 0, []
    for i, name in enumerate(names):
        pts = np.load(os.path.join(args.pairs, name + '.npy'))
        # still for --still scans back: the webcam's frame lags the scan, so
        # a frame taken just after a turn still shows the view before it
        still = len(history) >= args.still and not any(moved(h, pts) for h in history)
        history = (history + [pts])[-args.still:]
        if not still or i % args.every:
            continue
        img_path = os.path.join(args.pairs, name + '.jpg')
        img = cv2.imread(img_path)
        if img is None:
            continue
        found = [b for b in boxes(pts, cam, args) if looks_like_block(img, b, args)]
        stem = f'{args.prefix}_{name}'
        if args.mask_beyond > 0:
            # beyond mask_beyond the labels are not trusted (the far clutter,
            # blocks out of label range): grey it out, except the boxes,
            # so it is neither a block nor background to the network
            row = cam.project((args.cam_x + args.mask_beyond, 0.0, 0.0))
            cut = int(max(0, min(args.height_px, row[1]))) if row is not None else 0
            keep = img.copy()
            img[:cut] = 114
            for u0, v0, u1, v1 in found:
                img[int(v0):int(v1) + 1, int(u0):int(u1) + 1] =                     keep[int(v0):int(v1) + 1, int(u0):int(u1) + 1]
            cv2.imwrite(os.path.join(args.out, 'images', stem + '.jpg'), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            shutil.copy(img_path, os.path.join(args.out, 'images', stem + '.jpg'))
        with open(os.path.join(args.out, 'labels', stem + '.txt'), 'w') as fh:
            for u0, v0, u1, v1 in found:
                fh.write(f'{OBSTACLE} {(u0 + u1) / 2 / args.width:.6f} '
                         f'{(v0 + v1) / 2 / args.height_px:.6f} '
                         f'{(u1 - u0) / args.width:.6f} {(v1 - v0) / args.height_px:.6f}\n')
        kept += 1
        objects += len(found)
        if args.sheet and len(tiles) < 48:
            show = img.copy()
            for u0, v0, u1, v1 in found:
                cv2.rectangle(show, (int(u0), int(v0)), (int(u1), int(v1)), (0, 220, 0), 4)
            cv2.putText(show, name, (10, 40), 0, 1.3, (255, 255, 255), 3)
            tiles.append(cv2.resize(show, (320, 180)))
    print(f'{len(names)} pairs, {kept} still frames kept, {objects} blocks labelled')
    if args.sheet and tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)]
        cv2.imwrite(args.sheet, np.vstack(rows))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Replay a frame dump through the rover's own camera-hazard code and score
it against the LiDAR scan saved with each frame.

A frame dump is NNNNN.jpg + NNNNN.npy pairs (marker_node frame_dump, or
tools/capture_pairs.py), ~0.5 s apart. Each frame goes through HazardDetector
-> CameraGround -> hazard_groups, the same calls marker_node makes, so this is
what /camera/hazards would have held on that drive. Paver blocks are tall
enough for the LiDAR, so its block-sized clusters are the truth:

  matched  a camera obstacle within --match m of a LiDAR return; its range and
           bearing error say whether the camera height/tilt/turn are right
  gated    matched within 0.15 m: the navigator's LiDAR gate drops it (the
           LiDAR has it already). Matched but not gated = extra points beside
           a real block, where the camera thinks it is
  phantom  no LiDAR return near it: the rover would steer round nothing
  missed   an isolated LiDAR block in view, 0.7 m..--max-range, no camera box

Camera lag: during turns the camera's bearing error grows with the turn rate
(scan-to-scan rotation): error = rate x lag, lag = how much older the frame
is than the scan saved with it. On the 2026-11-06 drives it was within
-0.16..+0.05 s (never older): not a problem.

    python tools/replay_camera.py PAIRS --height 0.134 --pitch -11 --yaw -1
"""
import argparse
import glob
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from label_pairs import clusters  # noqa: E402
from rover_obstacle_avoidance.camera_ground import CameraGround  # noqa: E402
from rover_obstacle_avoidance.hazard_detector import (HazardDetector, hazard_groups,  # noqa: E402
                                                      input_height)

BODY = (-0.21, 0.30, 0.23)      # rover outline about the LiDAR: back, front, half width
GATE = 0.15                     # marker_seek hazard_lidar_gate


def lidar_points(path):
    pts = np.load(path).astype(float).reshape(-1, 2)
    inside = (pts[:, 0] > BODY[0]) & (pts[:, 0] < BODY[1]) & (np.abs(pts[:, 1]) < BODY[2])
    return pts[~inside & (np.hypot(pts[:, 0], pts[:, 1]) < 6.0)]


def rotation(a, b, res=0.5, span=40.0):
    """Turn (rad, CCW +) from scan ``a`` to scan ``b``: polar range profiles,
    best circular shift. In-place pivots only; driving straight reads ~0."""
    n = int(round(360 / res))

    def profile(p):
        r = np.full(n, np.inf)
        p = p[np.hypot(p[:, 0], p[:, 1]) < 4.0]
        i = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360 / res).astype(int) % n
        np.minimum.at(r, i, np.hypot(p[:, 0], p[:, 1]))
        return r
    ra, rb = profile(a), profile(b)
    best, best_k = np.inf, 0
    for k in range(-int(span / res), int(span / res) + 1):
        s = np.roll(rb, k)              # s[i] = rb[i - k]: b turned by k*res
        ok = np.isfinite(ra) & np.isfinite(s)
        if ok.sum() < 30:
            continue
        cost = np.median(np.abs(ra[ok] - s[ok]))
        if cost < best:
            best, best_k = cost, k
    return math.radians(best_k * res)


def blocks(pts, cam, args, w, h):
    """Isolated block-sized LiDAR clusters the camera should see."""
    out = []
    for c in clusters(pts):
        if len(c) < 3:
            continue
        centre = c.mean(0)
        if np.sum(np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1]) < 0.30) > len(c):
            continue
        if not 0.07 <= np.hypot(*(c[0] - c[-1])) <= 0.35:
            continue
        dist = float(np.min(np.hypot(c[:, 0] - cam.x, c[:, 1] - cam.y)))
        uv = cam.project((float(centre[0]), float(centre[1]), 0.0))
        if 0.7 <= dist <= args.max_range and uv is not None \
                and 0 <= uv[0] < w and 0 <= uv[1] < h:
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('pairs')
    ap.add_argument('--height', type=float, default=0.134)
    ap.add_argument('--pitch', type=float, default=-3.5)
    ap.add_argument('--yaw', type=float, default=0.5)
    ap.add_argument('--fx', type=float, default=690.0)
    ap.add_argument('--cam-x', type=float, default=0.30)
    ap.add_argument('--size', type=int, default=416, help='network input width, px')
    ap.add_argument('--square', action='store_true',
                    help='a SIZE x SIZE input (the rover: hazard_rect false)')
    ap.add_argument('--model', default='', help='ONNX (default: the one the rover picks)')
    ap.add_argument('--conf', default='0.25,0.3,0.4,0.5', help='comma list',
                    type=lambda s: [float(c) for c in s.split(',')])
    ap.add_argument('--max-range', type=float, default=1.5)
    ap.add_argument('--match', type=float, default=0.30)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--last', type=int, default=10 ** 9)
    ap.add_argument('--dt', type=float, default=0.5, help='s between pairs')
    ap.add_argument('--show', default='', help='dir: annotated frames with obstacles')
    ap.add_argument('--verbose', action='store_true', help='list each phantom (last --conf)')
    args = ap.parse_args()

    names = sorted(glob.glob(os.path.join(args.pairs, '*.jpg')))[args.first:args.last + 1]
    if not names:
        sys.exit(f'no NNNNN.jpg + .npy pairs in {args.pairs}')
    fh, fw = cv2.imread(names[0]).shape[:2]
    height = 0 if args.square else input_height(args.size, fw, fh)
    model = args.model or os.path.join(
        HERE, '..', 'src', 'rover_obstacle_avoidance', 'models',
        f'hazards_yolo11n_{args.size}x{height}.onnx' if height
        else f'hazards_yolo11n_{args.size}.onnx')
    net = HazardDetector(model, size=args.size, height=height, conf=min(args.conf))
    frames = []
    for name in names:
        img = cv2.imread(name)
        pts = lidar_points(name[:-4] + '.npy')
        frames.append((name, img, pts, net.detect(img)))
    h, w = frames[0][1].shape[:2]
    cam = CameraGround(args.fx, args.fx, w / 2, h / 2, args.height,
                       pitch_up=math.radians(args.pitch), x=args.cam_x, y=0.0,
                       yaw=math.radians(args.yaw), max_range=args.max_range)
    turns = [rotation(frames[i][2], frames[i + 1][2]) for i in range(len(frames) - 1)]
    rate = np.zeros(len(frames))
    for i in range(1, len(frames) - 1):
        a, b = turns[i - 1], turns[i]
        if a * b > 0 and abs(a - b) < 0.5 * max(abs(a), abs(b)):    # a steady pivot
            rate[i] = (a + b) / (2 * args.dt)

    print(f'{args.pairs}: {len(frames)} frames, pose {args.height:.3f} m '
          f'{args.pitch:+.1f} deg tilt {args.yaw:+.1f} deg turn, '
          f'{args.size} x {net.height} input, '
          f'{net.backend}; turning in {int(np.sum(rate != 0))} frames')
    for conf in args.conf:
        n_box = n_match = n_gated = n_phantom = n_blocks = n_missed = 0
        rng, brg, lag_x, lag_y, phantom_frames = [], [], [], [], []
        for k, (name, img, pts, seen) in enumerate(frames):
            found = [d for d in seen if d[1] >= conf and d[0] in ('rock', 'obstacle')]
            # one detection at a time: the same ground points marker_node sends
            groups = [(box, gg[0][1]) for box in found for gg in [hazard_groups([box], cam)] if gg]
            truth = blocks(pts, cam, args, w, h)
            n_blocks += len(truth)
            hit = np.zeros(len(truth), bool)
            for box, g in groups:
                n_box += 1
                d = np.hypot(g[:, None, 0] - pts[None, :, 0], g[:, None, 1] - pts[None, :, 1]) \
                    if len(pts) else np.full((len(g), 1), np.inf)
                near = d.min(1)
                if near.min() > args.match:
                    n_phantom += 1
                    phantom_frames.append(k)
                    if args.verbose and conf == args.conf[-1]:
                        print(f'    phantom {os.path.basename(name)} {box[0]} {box[1]:.2f} '
                              f'box {[int(c) for c in box[2]]} at ({g.mean(0)[0]:.2f}, '
                              f'{g.mean(0)[1]:+.2f}) m, LiDAR {near.min():.2f} m away')
                    continue
                n_match += 1
                n_gated += bool(near.min() < GATE)
                p = pts[int(np.argmin(d.min(0)))]
                gc = g.mean(0)
                rng.append(math.hypot(gc[0] - cam.x, gc[1]) - math.hypot(p[0] - cam.x, p[1]))
                e = math.atan2(gc[1], gc[0] - cam.x) - math.atan2(p[1], p[0] - cam.x)
                brg.append(e)
                if rate[k] != 0:
                    lag_x.append(rate[k])
                    lag_y.append(e)
                for j, c in enumerate(truth):
                    if np.min(np.hypot(g[:, None, 0] - c[None, :, 0],
                                       g[:, None, 1] - c[None, :, 1])) < args.match:
                        hit[j] = True
            n_missed += int(np.sum(~hit))
        line = (f'  conf {conf:.2f}: {n_box} camera obstacles, {n_match} on a LiDAR return '
                f'({n_gated} gated), {n_phantom} phantom in {len(set(phantom_frames))} frames; '
                f'LiDAR blocks in view {n_blocks}, missed {n_missed}')
        if rng:
            line += (f'\n             range error median {np.median(rng):+.3f} m '
                     f'(IQR {np.percentile(rng, 25):+.3f}..{np.percentile(rng, 75):+.3f}), '
                     f'bearing {math.degrees(np.median(brg)):+.1f} deg')
        if len(lag_x) >= 5:
            x, y = np.array(lag_x), np.array(lag_y)
            slope, icpt = np.polyfit(x, y, 1)
            line += (f'\n             lag {slope:.2f} s from {len(x)} sightings while turning '
                     f'({math.degrees(np.min(np.abs(x))):.0f}-'
                     f'{math.degrees(np.max(np.abs(x))):.0f} '
                     f'deg/s), still-bearing {math.degrees(icpt):+.1f} deg')
        print(line)
        if args.show and conf == args.conf[-1]:
            os.makedirs(args.show, exist_ok=True)
            for k in sorted(set(phantom_frames))[:12] + list(range(0, len(frames), 25)):
                name, img, pts, seen = frames[k]
                out = img.copy()
                for p in pts:
                    uv = cam.project((float(p[0]), float(p[1]), 0.0))
                    if uv is not None and 0 <= uv[0] < w and 0 <= uv[1] < h:
                        cv2.circle(out, (int(uv[0]), int(uv[1])), 3, (0, 255, 0), -1)
                for cls, score, (u0, v0, u1, v1) in seen:
                    if score >= conf:
                        cv2.rectangle(out, (int(u0), int(v0)), (int(u1), int(v1)), (0, 0, 255), 2)
                        cv2.putText(out, f'{cls[0]}{score:.2f}', (int(u0), int(v0) - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(out, f'{os.path.basename(name)} turn {math.degrees(rate[k]):.0f} deg/s',
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.imwrite(os.path.join(args.show, os.path.basename(name)),
                            cv2.resize(out, (w // 2, h // 2)))


def _self_check():
    a = np.array([[2.0 * math.cos(t), 2.0 * math.sin(t)] for t in np.linspace(-3, 3, 400)])
    a[:100] *= 0.5                              # something to lock on to
    turn = math.radians(6.0)                    # rover turned 6 deg left: the world turns right
    c, s = math.cos(-turn), math.sin(-turn)
    b = a @ np.array([[c, s], [-s, c]])
    assert abs(rotation(a, b) - turn) < math.radians(0.6), rotation(a, b)


if __name__ == '__main__':
    _self_check()
    main()

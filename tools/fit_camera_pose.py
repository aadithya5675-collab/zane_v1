#!/usr/bin/env python3
"""Fit the webcam's pose (height, tilt, turn) -- and lens distortion -- from
paver blocks the LiDAR sees.

1. list:  python tools/fit_camera_pose.py list FRAME.npy
   prints each block-sized LiDAR cluster ahead: its bearing from the camera.
2. Read each block's foot (middle column, bottom row) off FRAME.jpg.
3. fit:   python tools/fit_camera_pose.py fit OBS.json
   OBS.json: {"frames": {"path/to/00002.npy": {"bearing_deg": [u, v], ...}},
              "distortion": true}
   One pose per frame; with "distortion" one k1, k2 shared by all frames
   (the lens does not change, the mount may).

A fully automatic fit (floor-contact edges) was tried on 2026-11-18 and
locked onto furniture and tape in the cluttered lab; reading four feet by
eye takes a minute and is reliable to ~1 deg.
"""
import json
import math
import sys

import numpy as np

FX, CX, CY, CAM_X = 690.0, 640.0, 360.0, 0.30


def clusters(scan, gap=0.08):
    ahead = np.abs(np.arctan2(scan[:, 1], scan[:, 0] - CAM_X)) < math.radians(45)   # the camera's view
    pts = scan[(scan[:, 0] > 0.35) & ahead & (np.hypot(scan[:, 0] - CAM_X, scan[:, 1]) < 3.5)]
    pts = pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]   # scan order (LiDAR origin)
    out, cur = [], [pts[0]]
    for p in pts[1:]:
        (cur.append(p) if np.hypot(*(p - cur[-1])) <= gap else (out.append(np.array(cur)), cur := [p]))
    out.append(np.array(cur))
    return [c for c in out if len(c) >= 3 and np.hypot(*(c[0] - c[-1])) <= 0.4]


def bearing(c):
    return math.degrees(math.atan2(c[:, 1].mean(), c[:, 0].mean() - CAM_X))


def project(pts, h, pitch, yaw, k1=0.0, k2=0.0):
    """Body-frame floor points (N, 2) -> pixels (N, 2)."""
    dx, dy, dz = pts[:, 0] - CAM_X, pts[:, 1], -h
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx, dy = c * dx - s * dy, s * dx + c * dy
    c, s = math.cos(-pitch), math.sin(-pitch)
    dx, dz = c * dx - s * dz, s * dx + c * dz
    xn, yn = -dy / dx, -dz / dx
    f = 1 + k1 * (xn * xn + yn * yn) + k2 * (xn * xn + yn * yn) ** 2
    return np.column_stack((CX + FX * xn * f, CY + FX * yn * f))


def residuals(blocks, pose, k1, k2):
    """Per block: (median column - u, median foot row - v)."""
    out = []
    for c, (u, v) in blocks:
        uv = project(c, *pose, k1, k2)
        out.append((np.median(uv[:, 0]) - u, np.median(uv[:, 1]) - v))
    return np.array(out)


def cost(blocks, pose, k1=0.0, k2=0.0):
    r = residuals(blocks, pose, k1, k2)
    return float(np.sum((r[:, 0] / 2) ** 2 + r[:, 1] ** 2))   # columns are softer: blocks are wide


def fit_pose(blocks, k1=0.0, k2=0.0, prior=None):
    """Grid search; with a prior pose only +-2 deg / +-2 cm around it."""
    if prior is None:
        hs, ps, ys = np.arange(0.06, 0.22, 0.004), np.arange(-16, 4, 0.25), np.arange(-8, 8, 0.25)
    else:
        h0, p0, y0 = prior[0], math.degrees(prior[1]), math.degrees(prior[2])
        hs, ps, ys = np.arange(h0 - 0.02, h0 + 0.021, 0.004), np.arange(p0 - 2, p0 + 2.01, 0.25), np.arange(y0 - 2, y0 + 2.01, 0.25)
    best = min((cost(blocks, (h, math.radians(p), math.radians(y)), k1, k2), (h, math.radians(p), math.radians(y)))
               for h in hs for p in ps for y in ys)
    return best[1]


def load(obs):
    frames = []
    for path, feet in obs['frames'].items():
        cl = clusters(np.load(path))
        blocks = []
        for b, uv in feet.items():
            c = min(cl, key=lambda c: abs(bearing(c) - float(b)))
            assert abs(bearing(c) - float(b)) < 0.5, (path, b)
            blocks.append((c, uv))
        frames.append((path, blocks))
    return frames


def main():
    if sys.argv[1] == 'list':
        scan = np.load(sys.argv[2])
        for c in clusters(scan):
            print(f'bearing {bearing(c):+6.1f} deg  dist {np.hypot(c[:, 0].mean() - CAM_X, c[:, 1].mean()):.2f} m'
                  f'  width {np.hypot(*(c[0] - c[-1])):.2f} m')
        return
    obs = json.load(open(sys.argv[2]))
    frames = load(obs)
    k1 = k2 = 0.0
    poses = [fit_pose(b) for _, b in frames]
    if obs.get('distortion'):
        best = None
        for a in np.arange(-0.4, 0.21, 0.04):           # shared k1, k2; poses refit locally
            for b in (-0.1, 0.0, 0.1):
                ps = [fit_pose(bl, a, b, prior=p0) for (_, bl), p0 in zip(frames, poses)]
                c = sum(cost(bl, p, a, b) for (_, bl), p in zip(frames, ps))
                if best is None or c < best[0]:
                    best = (c, a, b, ps)
        _, k1, k2, poses = best
        print(f'k1 {k1:+.2f} k2 {k2:+.2f}')
    for (path, blocks), (h, p, y) in zip(frames, poses):
        r = residuals(blocks, (h, p, y), k1, k2)
        print(f'{path}: height {h:.3f} m, pitch {math.degrees(p):+.2f} deg, yaw {math.degrees(y):+.2f} deg;'
              f' worst {np.abs(r).max():.0f} px')


def _self_check():
    """A pose projected, then fitted back."""
    rng = np.random.default_rng(0)
    pose = (0.13, math.radians(-6), math.radians(2))
    blocks = []
    for x, y in ((1.2, 0.0), (1.8, 0.6), (1.4, -0.7), (2.4, -0.2)):
        c = np.column_stack((np.full(5, x), np.linspace(y - 0.08, y + 0.08, 5)))
        blocks.append((c, tuple(np.median(project(c, *pose), 0) + rng.normal(0, 1, 2))))
    h, p, yw = fit_pose(blocks)
    assert abs(h - 0.13) < 0.01 and abs(math.degrees(p) + 6) < 0.6 and abs(math.degrees(yw) - 2) < 0.6


if __name__ == '__main__':
    if len(sys.argv) < 3:
        _self_check()
        print('self-check ok; usage: list FRAME.npy | fit OBS.json')
    else:
        main()

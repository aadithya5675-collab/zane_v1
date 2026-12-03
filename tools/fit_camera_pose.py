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

auto:      python tools/fit_camera_pose.py auto PAIRS_DIR [--height 0.134]
   No reading by eye: the rover's own detector boxes the blocks, each box is
   paired with the one isolated LiDAR block in its columns (columns hardly
   depend on the tilt, so a wrong starting tilt still pairs right), and one
   pose is fitted to all the box bottoms. Any frame dump works: a few
   standing views (rover turned by hand between them), or a whole drive
   (marker_node frame_dump). With fewer than ~40 pairs, height and tilt trade
   off (a 20-frame window of layout 2 came out 7 cm high): measure the lens
   height with a tape and pass --height, so only tilt and turn are fitted.

An automatic fit from floor-contact edges was tried on 2026-11-18 and
locked onto furniture and tape in the cluttered lab; the detector boxes
only blocks, which is what makes ``auto`` work.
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


def fit_points(pts, uv, prior=None, clip=40.0, height=None):
    """One pose for floor points (N, 2) seen at pixels (N, 2): a coarse grid
    (or ``prior``), then +-1.5 deg / 2 cm around the best. Residuals are
    clipped at ``clip`` px so a wrong pairing cannot drag the fit. A known
    ``height`` (tape) is kept: with few blocks height and tilt trade off."""
    def cost(g):
        r = project(pts, g[0], math.radians(g[1]), math.radians(g[2])) - uv
        return float(np.sum(np.minimum((r[:, 0] / 2) ** 2 + r[:, 1] ** 2, clip * clip)))
    if prior is None:
        grid = [(h, p, y) for h in ([height] if height else np.arange(0.06, 0.221, 0.01))
                for p in np.arange(-18, 6.1, 1.0) for y in np.arange(-10, 10.1, 1.0)]
    else:
        grid = [(prior[0], math.degrees(prior[1]), math.degrees(prior[2]))]
    h0, p0, y0 = min(grid, key=cost)
    fine = [(h, p, y)
            for h in ([height] if height else np.arange(h0 - 0.02, h0 + 0.021, 0.002))
            for p in np.arange(p0 - 1.5, p0 + 1.51, 0.1)
            for y in np.arange(y0 - 1.5, y0 + 1.51, 0.1)]
    h, p, y = min(fine, key=cost)
    return h, math.radians(p), math.radians(y)


def pair_boxes(scan, boxes, pose, w=1280, h=720):
    """[(floor point, (u, v))]: each box whose columns hold exactly one
    isolated block-sized LiDAR cluster -> that cluster's middle and the box's
    bottom middle. Boxes cut by the frame edge are skipped (no true foot)."""
    cl = []
    for c in clusters(scan):
        m = c.mean(0)
        if 0.07 <= np.hypot(*(c[0] - c[-1])) <= 0.35 and \
                np.sum(np.hypot(scan[:, 0] - m[0], scan[:, 1] - m[1]) < 0.30) <= len(c):
            cl.append(m)                                  # a block standing alone
    if not cl:
        return []
    cl = np.array(cl)
    cols = project(cl, *pose)[:, 0]
    found = []
    for u0, v0, u1, v1 in boxes:
        if u0 < 3 or u1 > w - 3 or v1 > h - 3:
            continue
        inside = np.flatnonzero((cols >= u0) & (cols <= u1))
        if len(inside) == 1:
            found.append((cl[inside[0]], ((u0 + u1) / 2, v1)))
    return found


def auto(argv):
    import argparse
    import glob
    import os
    import cv2
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, '..', 'src', 'rover_obstacle_avoidance'))
    from rover_obstacle_avoidance.hazard_detector import HazardDetector, input_height
    ap = argparse.ArgumentParser(prog='fit_camera_pose.py auto')
    ap.add_argument('pairs')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--last', type=int, default=10 ** 9)
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--size', type=int, default=416)
    ap.add_argument('--start', type=float, nargs=3, default=(0.13, -8.0, 0.0),
                    metavar=('H', 'PITCH', 'YAW'), help='only the turn matters for pairing')
    ap.add_argument('--height', type=float, default=None,
                    help='camera lens height above the floor (m, tape): fit tilt and turn only')
    a = ap.parse_args(argv)
    names = sorted(glob.glob(os.path.join(a.pairs, '*.jpg')))[a.first:a.last + 1:a.every]
    if not names:
        print(f'no NNNNN.jpg + .npy pairs in {a.pairs}')
        return None
    fh, fw = cv2.imread(names[0]).shape[:2]
    net_rows = input_height(a.size, fw, fh)                # the rover's input (hazard_rect)
    net = HazardDetector(os.path.join(here, '..', 'src', 'rover_obstacle_avoidance', 'models',
                                      f'hazards_yolo11n_{a.size}x{net_rows}.onnx'),
                         size=a.size, height=net_rows, conf=a.conf)
    seen = []
    for name in names:
        img = cv2.imread(name)
        boxes = [b for cls, _, b in net.detect(img) if cls == 'obstacle']
        seen.append((np.load(name[:-4] + '.npy').astype(float), boxes, img.shape[1], img.shape[0]))
    pose = (a.height or a.start[0], math.radians(a.start[1]), math.radians(a.start[2]))
    prior = None
    for _ in range(3):                     # pair, fit, pair again with the better turn
        pairs = [p for scan, boxes, w, h in seen for p in pair_boxes(scan, boxes, pose, w, h)]
        if len(pairs) < 4:
            print(f'{a.pairs}: only {len(pairs)} box/LiDAR pairs in {len(seen)} frames -- '
                  f'need paver blocks 0.7-3 m ahead, standing apart')
            return None
        pts = np.array([p for p, _ in pairs])
        uv = np.array([q for _, q in pairs])
        pose = fit_points(pts, uv, prior, height=a.height)
        prior = pose
    if a.height is None and len(pts) < 40:
        print(f'  only {len(pts)} pairs: height and tilt trade off -- measure the lens height '
              f'and run again with --height')
    r = project(pts, *pose) - uv
    good = np.hypot(r[:, 0] / 2, r[:, 1]) < 40
    rng = np.hypot(pts[:, 0] - CAM_X, pts[:, 1])
    rows = float(np.median(np.abs(r[good, 1])))
    print(f'{a.pairs}: {len(pts)} box/LiDAR pairs from {len(seen)} frames ({good.sum()} agree), '
          f'blocks {rng.min():.1f}-{rng.max():.1f} m; foot rows off {rows:.1f} px median')
    print(f'    camera_height: {pose[0]:.3f}\n    camera_pitch_deg: {math.degrees(pose[1]):.1f}\n'
          f'    camera_yaw_deg: {math.degrees(pose[2]):.1f}')
    return pose


def taped(argv):
    """Camera-only pose: blocks at tape-measured spots, one frame, no LiDAR.
    --block FWD,LEFT per block: metres from the lens to the middle of the
    block's near face (forward, left +)."""
    import argparse
    import os
    import cv2
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, '..', 'src', 'rover_obstacle_avoidance'))
    from rover_obstacle_avoidance.hazard_detector import HazardDetector, input_height
    ap = argparse.ArgumentParser(prog='fit_camera_pose.py taped')
    ap.add_argument('frames', nargs='+')
    ap.add_argument('--block', action='append', required=True, metavar='FWD,LEFT')
    ap.add_argument('--height', type=float, required=True)
    ap.add_argument('--conf', type=float, default=0.4)
    ap.add_argument('--uv', action='append', default=[], metavar='U,V',
                    help='each block foot read off the frame (bottom middle), same order as --block')
    a = ap.parse_args(argv)
    spots = np.array([[CAM_X + float(f), float(l)] for f, l in
                      (b.split(',') for b in a.block)])
    img = cv2.imread(a.frames[0])
    rows = input_height(416, img.shape[1], img.shape[0])
    net = HazardDetector(os.path.join(here, '..', 'src', 'rover_obstacle_avoidance', 'models',
                                      f'hazards_yolo11n_416x{rows}.onnx'),
                         size=416, height=rows, conf=a.conf)
    pts, uv = [], []
    guess = (a.height, math.radians(-5.0), 0.0)
    if a.uv:                                           # feet read by eye: no detector
        pts = list(spots)
        uv = [tuple(float(c) for c in q.split(',')) for q in a.uv]
        a.frames = []
    for name in a.frames:
        boxes = [b for cls, _, b in net.detect(cv2.imread(name)) if cls == 'obstacle']
        if not boxes:
            continue
        cols = np.array([(b[0] + b[2]) / 2 for b in boxes])
        for spot, col in zip(spots, project(spots, *guess)[:, 0]):
            i = int(np.argmin(np.abs(cols - col)))       # columns hardly depend on tilt
            pts.append(spot)
            uv.append(((boxes[i][0] + boxes[i][2]) / 2, boxes[i][3]))
    if len(pts) < 2:
        print(f'only {len(pts)} blocks boxed: check the frame and the blocks')
        return None
    pts, uv = np.array(pts), np.array(uv)
    best = None
    for roll in np.arange(-8.0, 8.01, 0.2):        # undo a twist, then the usual fit
        cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        du, dv = uv[:, 0] - CX, uv[:, 1] - CY
        level = np.column_stack((CX + cr * du + sr * dv, CY - sr * du + cr * dv))
        h, p, y = fit_points(pts, level, height=a.height)
        r = project(pts, h, p, y) - level
        cost = float(np.sum(r ** 2))
        if best is None or cost < best[0]:
            best = (cost, roll, h, p, y, r)
    _, roll, h, p, y, r = best
    print(f'{len(pts)} blocks; foot rows off {np.median(np.abs(r[:, 1])):.1f} px median, '
          f'worst {np.abs(r[:, 1]).max():.0f} px')
    print(f'    camera_roll_deg: {roll:.1f}')
    print(f'    camera_height: {h:.3f}')
    print(f'    camera_pitch_deg: {math.degrees(p):.1f}')
    print(f'    camera_yaw_deg: {math.degrees(y):.1f}')
    return h, p, y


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
    if sys.argv[1] == 'auto':
        auto(sys.argv[2:])
        return
    if sys.argv[1] == 'taped':
        taped(sys.argv[2:])
        return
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
    pts = np.array([[x, y] for x in (1.0, 1.6, 2.3) for y in (-0.5, 0.0, 0.5)])
    uv = project(pts, *pose) + rng.normal(0, 2, (len(pts), 2))
    uv[0] += (0, 120)                                   # one wrong pairing
    h, p, yw = fit_points(pts, uv)
    assert abs(h - 0.13) < 0.01
    assert abs(math.degrees(p) + 6) < 0.5 and abs(math.degrees(yw) - 2) < 0.5


if __name__ == '__main__':
    if len(sys.argv) < 3:
        _self_check()
        print('self-check ok; usage: list FRAME.npy | fit OBS.json | auto PAIRS_DIR')
    else:
        main()

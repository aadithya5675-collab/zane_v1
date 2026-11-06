#!/usr/bin/env python3
"""Real drive vs its digital twin, on the same course (docs/DIGITAL_TWIN.md).

    python compare_twin.py COURSE.json REAL.csv SIM_PATH.csv OUT.png [--seconds 45]

REAL.csv from real_path.py (the bag), SIM_PATH.csv the run monitor's
path.csv. Both start at the course origin (the world was built from the real
first scan); they are aligned in time at the moment each started to move,
and compared over the same driving time: where each is at every 5 s, and the
gap between them.
"""
import argparse
import csv
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return np.array([[float(r['t']), float(r['x']), float(r['y']), float(r['yaw'])] for r in rows])


def from_motion(p, moved=0.03):
    d = np.hypot(p[:, 1] - p[0, 1], p[:, 2] - p[0, 2])
    yawd = np.abs(p[:, 3] - p[0, 3])
    k = int(np.argmax((d > moved) | (yawd > math.radians(5))))
    q = p[k:].copy()
    q[:, 0] -= q[0, 0]
    return q


def at(p, t):
    return np.array([np.interp(t, p[:, 0], p[:, i]) for i in (1, 2, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('course')
    ap.add_argument('real')
    ap.add_argument('sim')
    ap.add_argument('out')
    ap.add_argument('--seconds', type=float, default=0.0)
    args = ap.parse_args()
    course = json.load(open(args.course))
    real, sim = from_motion(load(args.real)), from_motion(load(args.sim))
    span = args.seconds or min(real[-1, 0], sim[-1, 0])
    real, sim = real[real[:, 0] <= span], sim[sim[:, 0] <= span]

    fig, ax = plt.subplots(figsize=(9, 7))
    for b in course['blocks']:
        c, s = math.cos(b['yaw']), math.sin(b['yaw'])
        hx, hy = b['length'] / 2, b['depth'] / 2
        pts = [(b['x'] + c * dx - s * dy, b['y'] + s * dx + c * dy)
               for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        ax.fill(*zip(*pts), color='#8a7a66' if b['kind'] == 'block' else '#bbb', lw=0)
    ax.plot(real[:, 1], real[:, 2], '-', color='#d62728', lw=2, label='real (bag: LiDAR + gyro)')
    ax.plot(sim[:, 1], sim[:, 2], '-', color='#1f77b4', lw=2, label='digital twin (Gazebo)')
    rows = []
    for t in np.arange(0, span + 1e-6, 5.0):
        r, s_ = at(real, t), at(sim, t)
        gap = math.hypot(r[0] - s_[0], r[1] - s_[1])
        rows.append((t, r, s_, gap))
        ax.plot(*r[:2], 'o', color='#d62728', ms=4)
        ax.plot(*s_[:2], 'o', color='#1f77b4', ms=4)
        ax.annotate(f'{t:.0f}', r[:2], fontsize=7, color='#d62728')
        ax.annotate(f'{t:.0f}', s_[:2], fontsize=7, color='#1f77b4')
    lr = np.sum(np.hypot(*np.diff(real[:, 1:3], axis=0).T))
    ls = np.sum(np.hypot(*np.diff(sim[:, 1:3], axis=0).T))
    ax.set_title(f'{span:.0f} s of driving: real {lr:.2f} m, twin {ls:.2f} m; '
                 f'final gap {rows[-1][3]:.2f} m')
    ax.set_aspect('equal')
    ax.set_xlim(-1.0, max(real[:, 1].max(), sim[:, 1].max()) + 1.0)
    ax.set_ylim(min(real[:, 2].min(), sim[:, 2].min()) - 1.2, max(real[:, 2].max(), sim[:, 2].max()) + 1.2)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left')
    fig.savefig(args.out, dpi=110, bbox_inches='tight')
    print(f'span {span:.1f} s; path real {lr:.2f} m, twin {ls:.2f} m')
    for t, r, s_, gap in rows:
        print(f'  t={t:4.0f}s real ({r[0]:+.2f},{r[1]:+.2f},{math.degrees(r[2]):+4.0f}deg)  '
              f'twin ({s_[0]:+.2f},{s_[1]:+.2f},{math.degrees(s_[2]):+4.0f}deg)  gap {gap:.2f} m')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Render binary STL meshes to PNG with numpy + matplotlib (no CAD needed).

    python cad/tools/render_stl.py out.png a.stl[:title] [b.stl[:title] ...]
        [--view side|iso|rear-iso] [--cols N]

Flat-shaded, back faces culled, painter's order: enough to see a mechanism's
poses side by side without opening Fusion.
"""
import argparse
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
import numpy as np  # noqa: E402

VIEWS = {   # (azimuth from +x towards +y, elevation), degrees
    'side': (180.0, 0.0),        # looking along +x: the rover's left side
    'iso': (215.0, 28.0),
    'rear-iso': (130.0, 25.0),
}


def load(path):
    with open(path, 'rb') as handle:
        handle.read(80)
        count = int(np.frombuffer(handle.read(4), dtype='<u4')[0])
        data = np.frombuffer(handle.read(count * 50), dtype=np.dtype([
            ('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return data['v'].astype(float)


def project(tris, view):
    az, el = (math.radians(a) for a in VIEWS[view])
    eye = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                    math.sin(el)])
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(normals, axis=1)
    keep = area > 1e-9
    tris, normals, area = tris[keep], normals[keep], area[keep]
    normals /= area[:, None]
    facing = normals @ eye > 0.0
    tris, normals = tris[facing], normals[facing]
    light = eye * 0.6 + up * 0.5 + right * 0.2
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(normals @ light, 0.0, 1.0)
    depth = (tris @ eye).mean(axis=1)
    order = np.argsort(depth)
    xy = np.stack([tris @ right, tris @ up], axis=-1)[order]
    return xy, shade[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('out')
    parser.add_argument('meshes', nargs='+')
    parser.add_argument('--view', choices=sorted(VIEWS), default='side')
    parser.add_argument('--cols', type=int, default=2)
    parser.add_argument('--ground', type=float, default=None,
                        help='draw the ground line at this z (mm)')
    args = parser.parse_args()
    items = [m.split(':', 1) if ':' in m[2:] else (m, '') for m in args.meshes]
    rows = math.ceil(len(items) / args.cols)
    fig, axes = plt.subplots(rows, min(args.cols, len(items)),
                             figsize=(6.5 * min(args.cols, len(items)), 4.2 * rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (path, title) in zip(axes.ravel(), items):
        tris = load(path)
        xy, shade = project(tris, args.view)
        colours = np.stack([shade * 0.78, shade * 0.80, shade * 0.84,
                            np.ones_like(shade)], axis=1)
        ax.add_collection(PolyCollection(xy, facecolors=colours,
                                         edgecolors='none', antialiased=False))
        ax.set_xlim(xy[..., 0].min() - 20, xy[..., 0].max() + 20)
        ax.set_ylim(xy[..., 1].min() - 20, xy[..., 1].max() + 20)
        ax.set_aspect('equal')
        if args.ground is not None and args.view == 'side':
            ax.axhline(args.ground, color='#a0522d', lw=1.2)
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print('wrote', args.out)


if __name__ == '__main__':
    main()

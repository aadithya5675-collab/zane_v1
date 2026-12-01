"""Synthetic arena frames with heaped sand, from the MuJoCo arena (sim/arena3d.py).

The Gazebo renders (sim/gazebo/tools/gen_dataset.py) have rocks, craters and
the column on flat sand; these add the excavation zone's dumped heaps on the
tilled bed, seen through the real webcam's geometry (Lenovo FHD, 95 deg
diagonal -> ~56 deg vertical at 16:9, 12.5 cm up, 17 deg down). The rover is
put down at random poses, mostly facing a heap or a rock; labels come from the
world as built (YOLO boxes, classes as merge.py: 0 rock, 3 heap).

    python sim/vision/gen_heaps.py --out C:/Users/Aadithya/zane_ml/datasets/synth_heaps --arenas 25 --views 40

shortcut: no occlusion test (a rock behind a heap is still labelled); add a
depth-buffer check if those boxes show up as false labels.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mujoco  # noqa: E402
import arena3d as A  # noqa: E402
import terrain as T  # noqa: E402
from arena import LENGTH, WIDTH  # noqa: E402

W, H = 640, 360
FOVY = 56.3                       # deg: 95 deg diagonal at 16:9
CAM_Z, CAM_PITCH = 0.125, math.radians(17.0)
MAX_RANGE = 4.5
ROCK, HEAP = 0, 3


def heap_cells(seed, arena):
    """World points on each heap, one array per heap (as arena3d built them)."""
    rng = np.random.default_rng(seed)
    T.tilled_bed(rng)
    add, _ = T.dumped_piles(rng, arena.layout.excavation)
    n, comp = cv2.connectedComponents((add > 0.01).astype(np.uint8))
    out = []
    for k in range(1, n):
        i, j = np.nonzero(comp == k)
        i, j = i[::5], j[::5]
        x, y = j * T.RES, i * T.RES
        z = np.array([arena.terrain.height_at(a, b) for a, b in zip(x, y)])
        out.append(np.column_stack((x, y, z)))
    return out


def rock_points(arena):
    out = []
    t = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    for r in arena.rocks:
        g = arena.terrain.height_at(r.x, r.y)
        ring = np.column_stack((r.x + r.radius * np.cos(t), r.y + r.radius * np.sin(t)))
        out.append(np.vstack((np.column_stack((ring, np.full(12, g))),
                              np.column_stack((ring, np.full(12, g + r.height))))))
    return out


def project(points, pos, mat):
    """Pixel box of world ``points`` seen from camera (pos, 3x3 mat), or None."""
    pc = (points - pos) @ mat                       # camera frame; it looks along -z
    front = pc[:, 2] < -0.05
    if front.sum() < 3 or np.min(np.hypot(*(points[front, :2] - pos[:2]).T)) > MAX_RANGE:
        return None
    f = (H / 2) / math.tan(math.radians(FOVY) / 2)
    u = W / 2 + f * pc[front, 0] / -pc[front, 2]
    v = H / 2 - f * pc[front, 1] / -pc[front, 2]
    x0, x1 = np.clip([u.min(), u.max()], 0, W)
    y0, y1 = np.clip([v.min(), v.max()], 0, H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def set_camera(m):
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'front')
    m.cam_fovy[cid] = FOVY
    m.cam_pos[cid][2] = CAM_Z
    s, c = math.sin(CAM_PITCH), math.cos(CAM_PITCH)
    mat = np.array([[0, s, -c], [-1, 0, 0], [0, c, s]], dtype=float)   # columns x, y, z
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.ravel())
    m.cam_quat[cid] = q
    return cid


def sample_pose(rng, arena, targets, heaps):
    for _ in range(200):
        kind = rng.random()
        if kind < 0.85:
            pool = targets[:len(heaps)] if kind < 0.55 else targets[len(heaps):]
            tx, ty = pool[int(rng.integers(len(pool)))]
            d, a = rng.uniform(0.8, 4.0), rng.uniform(-math.pi, math.pi)
            x, y = tx + d * math.cos(a), ty + d * math.sin(a)
            yaw = math.atan2(ty - y, tx - x) + rng.normal(0, 0.35)
        else:
            x, y, yaw = rng.uniform(0.4, LENGTH - 0.4), rng.uniform(0.4, WIDTH - 0.4), rng.uniform(-math.pi, math.pi)
        if not (0.35 < x < LENGTH - 0.35 and 0.35 < y < WIDTH - 0.35):
            continue
        if any(np.min(np.hypot(h[:, 0] - x, h[:, 1] - y)) < 0.45 for h in heaps):
            continue
        if any(math.hypot(r.x - x, r.y - y) < r.radius + 0.4 for r in arena.rocks):
            continue
        return x, y, yaw
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--arenas', type=int, default=25)
    ap.add_argument('--views', type=int, default=40)
    ap.add_argument('--seed0', type=int, default=5000)
    args = ap.parse_args()
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    n = 0
    for k in range(args.arenas):
        seed = args.seed0 + k
        arena = A.Arena3D(seed=seed, markings=False, quality='lite')
        m, d = arena.model, arena.data
        cid = set_camera(m)
        for g in range(m.ngeom):                 # hide the rover (its sim bucket is gone on the real one)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if arena._in_rover(m.geom_bodyid[g]) or name.startswith("aruco"):  # no markers allowed
                m.geom_matid[g] = -1
                m.geom_rgba[g, 3] = 0.0
        heaps, rocks = heap_cells(seed, arena), rock_points(arena)
        targets = [tuple(h[:, :2].mean(0)) for h in heaps] + [(r.x, r.y) for r in arena.rocks]
        rng = np.random.default_rng(seed)
        ren = arena.renderer(W, H)
        adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'rover')]
        for v in range(args.views):
            pose = sample_pose(rng, arena, targets, heaps)
            if pose is None:
                continue
            x, y, yaw = pose
            d.qpos[adr:adr + 7] = [x, y, arena.terrain.height_at(x, y) + 0.004,
                                   math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            m.light_diffuse[:] = rng.uniform(0.5, 1.0)          # random light strength
            img = ren.frame('front')[..., ::-1]
            pos, mat = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3)
            lines = []
            for cls, objs in ((ROCK, rocks), (HEAP, heaps)):
                for pts in objs:
                    box = project(pts, pos, mat)
                    if box:
                        x0, y0, x1, y1 = box
                        lines.append(f'{cls} {(x0 + x1) / 2 / W:.5f} {(y0 + y1) / 2 / H:.5f} '
                                     f'{(x1 - x0) / W:.5f} {(y1 - y0) / H:.5f}')
            name = f'mj{seed}_{v:03d}'
            cv2.imwrite(os.path.join(args.out, 'images', name + '.jpg'), img,
                        [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])
            with open(os.path.join(args.out, 'labels', name + '.txt'), 'w') as f:
                f.write('\n'.join(lines))
            n += 1
        ren.close()
        print(f'arena {seed}: {n} frames so far', flush=True)


if __name__ == '__main__':
    main()

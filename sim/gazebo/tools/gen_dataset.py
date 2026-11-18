#!/usr/bin/env python3
"""The camera detector's training set, from the simulated webcam.

    source ~/zane_sim/tools/env.sh
    python3 ~/zane_sim/tools/gen_dataset.py --out ~/zane_sim/dataset --arenas 40 --views 60

docs/CAMERA_HAZARDS.md, stage 2. Gazebo's server renders the rover's own
webcam (the same sensor the simulation drives with); the rover is put down at
random places -- mostly facing a hazard -- in random 2026 arenas under random
light, and on the floor course of drives 11-13. Every frame is labelled from
the world as built, by projecting each object through the same pinhole the
camera has (YOLO format, three classes):

  0 rock      the arena's boulders (their mesh)
  1 crater    a crater's rim, out to its raised edge (1.15 x radius)
  2 obstacle  anything else that stands up and must be driven round: the
              arena's column, the floor course's blocks

The marker's board and the walls are not labelled: the board is where the
rover is going, and the walls are left to the LiDAR.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser('~/zane_sim/ws')
SHARE = os.path.join(WS, 'install', 'zane_gazebo', 'share', 'zane_gazebo')
sys.path.insert(0, os.path.join(WS, 'src', 'zane_gazebo'))
from zane_gazebo import arena  # noqa: E402

from gz.msgs10.image_pb2 import Image  # noqa: E402
from gz.msgs10.pose_pb2 import Pose  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from gz.transport13 import Node  # noqa: E402

CLASSES = ['rock', 'crater', 'obstacle']
MAX_RANGE = 4.5             # m: farther objects are not labelled


# ------------------------------------------------------------ the camera
def camera_spec():
    with open(os.path.join(SHARE, 'worlds', 'marker_course.json')) as f:
        return json.load(f)['camera']


def quat_to_matrix(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def world_to_pixels(points, rover, cam):
    """Pixels (u, v) and depth for world points; rover = (pos(3), R(3x3))."""
    pos, rot = rover
    # camera in the body: x ahead, z up, pitched up, turned by yaw
    p, yw = cam['pitch_up'], cam['yaw']
    ry = np.array([[math.cos(-p), 0, math.sin(-p)], [0, 1, 0],
                   [-math.sin(-p), 0, math.cos(-p)]])
    rz = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0],
                   [0, 0, 1]])
    r_cam = rot @ rz @ ry
    c_pos = pos + rot @ np.array([cam['x'], cam.get('y', 0.0), cam['z']])
    local = (np.asarray(points) - c_pos) @ r_cam          # camera frame: x fwd, y left, z up
    w, h = cam['width'], cam['height']
    fx = cam['fx']
    depth = local[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = w / 2 - fx * local[:, 1] / depth
        v = h / 2 - fx * local[:, 2] / depth
    return u, v, depth


def box_of(points, rover, cam):
    """Clipped image box (u0, v0, u1, v1) of a 3D object, or None."""
    u, v, d = world_to_pixels(points, rover, cam)
    front = d > 0.05
    if front.sum() < 3 or d[front].min() > MAX_RANGE:
        return None
    u, v = u[front], v[front]
    w, h = cam['width'], cam['height']
    u0, u1 = max(0.0, u.min()), min(w - 1.0, u.max())
    v0, v1 = max(0.0, v.min()), min(h - 1.0, v.max())
    if u1 - u0 < 6 or v1 - v0 < 6:
        return None
    return u0, v0, u1, v1


# ------------------------------------------------------------- the worlds
def box_corners(x, y, yaw, length, depth, height, z0=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for dx in (-length / 2, length / 2):
        for dy in (-depth / 2, depth / 2):
            for z in (z0, z0 + height):
                out.append((x + c * dx - s * dy, y + s * dx + c * dy, z))
    return np.array(out)


def read_obj_vertices(path):
    with open(path) as f:
        return np.array([[float(t) for t in line.split()[1:4]]
                         for line in f if line.startswith('v ')])


def arena_objects(run_dir, layout):
    objs = []
    meshes = os.path.join(run_dir, 'models', 'cac2026_terrain', 'meshes')
    for r in layout['rocks']:
        local = read_obj_vertices(os.path.join(meshes, r['mesh']))
        c, s = math.cos(r['yaw']), math.sin(r['yaw'])
        world = np.column_stack((r['x'] + c * local[:, 0] - s * local[:, 1],
                                 r['y'] + s * local[:, 0] + c * local[:, 1],
                                 local[:, 2]))
        objs.append((0, world, (r['x'], r['y'], r['d'] / 2)))
    for cr in layout['craters']:
        rad = cr['d'] / 2 * 1.15
        t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        ring = np.column_stack((cr['x'] + rad * np.cos(t), cr['y'] + rad * np.sin(t),
                                np.zeros_like(t)))
        objs.append((1, ring, (cr['x'], cr['y'], rad)))
    col = layout['column']
    objs.append((2, box_corners(col['x'], col['y'], 0.0, col['size'], col['size'],
                                col['height']), (col['x'], col['y'], 0.25)))
    return objs


def course_objects():
    with open(os.path.join(SHARE, 'worlds', 'marker_course.json')) as f:
        course = json.load(f)
    surfaces = {}
    for b in course['blocks']:
        corners = box_corners(b['x'], b['y'], b['yaw'], b['length'], b['depth'],
                              b['height'])
        surfaces.setdefault(b.get('surface', id(b)), []).append(corners)
    objs = []
    for corners in surfaces.values():
        pts = np.vstack(corners)
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        r = float(np.max(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)))
        objs.append((2, pts, (cx, cy, r)))
    return course, objs


# ------------------------------------------------------------ the server
class Sim:
    def __init__(self, world_file, world_name, resource_dirs, partition, log=None):
        env = dict(os.environ)
        env['GZ_PARTITION'] = partition
        env['GZ_SIM_RESOURCE_PATH'] = ':'.join(
            resource_dirs + [env.get('GZ_SIM_RESOURCE_PATH', '')])
        os.environ['GZ_PARTITION'] = partition
        self.env = env
        self.log = open(log or os.devnull, 'w')
        self.proc = subprocess.Popen(['gz', 'sim', '-s', '-r', '-v', '2', world_file],
                                     env=env, stdout=self.log, stderr=subprocess.STDOUT)
        self.world = world_name
        self.node = Node()
        self.images = []
        self.pose = None
        self.node.subscribe(Image, '/zane/camera/image', self._image)
        self.node.subscribe(Pose_V, f'/world/{world_name}/pose/info', self._poses)
        start = time.time()
        while not self.images and time.time() - start < 90:
            time.sleep(0.5)
        if not self.images:
            self.close()
            raise RuntimeError(f'no camera frames from Gazebo (log: {log})')

    def _image(self, msg):
        self.images.append(msg)
        del self.images[:-3]

    def _poses(self, msg):
        for p in msg.pose:
            if p.name == 'zane_rover':
                self.pose = p

    def put(self, x, y, yaw):
        """Move the rover with the gz command-line client: one short process
        per move with a hard timeout. Requests from Python stopped being
        answered after a few moves and then hung (2026-11-06)."""
        req = (f'name: "zane_rover" position: {{x: {x:.4f} y: {y:.4f} z: 0.02}} '
               f'orientation: {{w: {math.cos(yaw / 2):.6f} z: {math.sin(yaw / 2):.6f}}}')
        try:
            done = subprocess.run(
                ['gz', 'service', '-s', f'/world/{self.world}/set_pose',
                 '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                 '--timeout', '3000', '--req', req],
                env=self.env, capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False
        return 'true' in done.stdout

    def frame(self, settle=0.6):
        time.sleep(settle)
        self.images.clear()
        start = time.time()
        while len(self.images) < 2 and time.time() - start < 10:
            time.sleep(0.05)
        if len(self.images) < 2 or self.pose is None:
            return None, None
        msg = self.images[-1]
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        p = self.pose
        rover = (np.array([p.position.x, p.position.y, p.position.z]),
                 quat_to_matrix(p.orientation.w, p.orientation.x, p.orientation.y,
                                p.orientation.z))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), rover

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ------------------------------------------------------------- the views
def sample_pose(rng, objs, bounds, keep_out, walls=True):
    """Somewhere free, mostly facing a hazard 0.8-3.5 m off."""
    x0, x1, y0, y1 = bounds
    for _ in range(500):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if any(math.hypot(x - ox, y - oy) < r + 0.45 for ox, oy, r in keep_out):
            continue
        if rng.random() < 0.75 and objs:
            _, _, (ox, oy, _) = objs[rng.integers(len(objs))]
            dist = math.hypot(ox - x, oy - y)
            if not 0.8 < dist < 3.5:
                continue
            yaw = math.atan2(oy - y, ox - x) + rng.normal(0, 0.35)
        else:
            yaw = rng.uniform(-math.pi, math.pi)
        # not staring into a wall from close up
        ahead_x, ahead_y = x + 1.0 * math.cos(yaw), y + 1.0 * math.sin(yaw)
        if walls and not (x0 - 0.3 < ahead_x < x1 + 0.3 and y0 - 0.3 < ahead_y < y1 + 0.3):
            continue
        return x, y, yaw
    return None


MASK_SCALE = 0.125          # occlusion is worked out on a 160 x 90 grid
MIN_VISIBLE = 0.35          # less of an object in sight than this: no label


def label_lines(objs, rover, cam):
    """YOLO lines for what the camera really sees: nearest first, each
    object's silhouette (its projected hull) less what nearer rocks and
    obstacles already cover; craters lie flat and hide nothing."""
    w, h = cam['width'], cam['height']
    gw, gh = int(w * MASK_SCALE), int(h * MASK_SCALE)
    seen = []
    for cls, pts, _ in objs:
        box = box_of(pts, rover, cam)
        if box is None:
            continue
        u, v, d = world_to_pixels(pts, rover, cam)
        front = d > 0.05
        hull = cv2.convexHull(np.column_stack((u[front], v[front])).astype(np.float32)
                              * MASK_SCALE).astype(np.int32)
        seen.append((float(d[front].min()), cls, box, hull))
    seen.sort(key=lambda s: s[0])
    covered = np.zeros((gh, gw), np.uint8)
    lines = []
    for _, cls, (u0, v0, u1, v1), hull in seen:
        mask = np.zeros_like(covered)
        cv2.fillConvexPoly(mask, hull, 1)
        area = int(mask.sum())
        if area == 0:
            continue
        visible = int((mask & (1 - covered)).sum()) / area
        if cls != 1:
            covered |= mask
        if cls < 0 or visible < MIN_VISIBLE:      # cls -1: hides others, never labelled
            continue
        lines.append(f'{cls} {(u0 + u1) / 2 / w:.6f} {(v0 + v1) / 2 / h:.6f} '
                     f'{(u1 - u0) / w:.6f} {(v1 - v0) / h:.6f}')
    return lines


def save(out, split, name, img, lines):
    cv2.imwrite(os.path.join(out, 'images', split, name + '.jpg'), img,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(out, 'labels', split, name + '.txt'), 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=os.path.expanduser('~/zane_sim/dataset'))
    ap.add_argument('--arenas', type=int, default=40)
    ap.add_argument('--views', type=int, default=60)
    ap.add_argument('--course-views', type=int, default=400)
    ap.add_argument('--val', type=float, default=0.15)
    ap.add_argument('--first-seed', type=int, default=5000)
    args = ap.parse_args()
    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)
    cam = camera_spec()
    rng = np.random.default_rng(args.first_seed)
    models = os.path.join(SHARE, 'models')
    count = 0

    # the 2026 arenas, each under its own light
    n_val = max(1, int(round(args.arenas * args.val)))
    for k in range(args.arenas):
        seed = args.first_seed + k
        split = 'val' if k >= args.arenas - n_val else 'train'
        run_dir = os.path.join(args.out, 'worlds', f'arena{seed}')
        os.environ['ZANE_ARENA_LIGHT'] = str(seed)
        os.environ['ZANE_ARENA_SHADOWS'] = '1'
        world, layout = arena.build(run_dir, seed, os.path.join(
            models, 'cac2026_sand', 'sand_albedo.jpg'))
        objs = arena_objects(run_dir, layout)
        keep_out = [(o[2][0], o[2][1], o[2][2]) for o in objs if o[0] != 1]
        sim = Sim(world, 'cac2026_arena', [os.path.join(run_dir, 'models'), models],
                  f'zane_dataset_{os.getpid()}_{k}', os.path.join(run_dir, 'gz.log'))
        try:
            done = 0
            for _ in range(args.views * 2):
                if done >= args.views:
                    break
                pose = sample_pose(rng, objs, (0.4, 8.6, 0.4, 4.6), keep_out)
                if pose is None:
                    continue
                if not sim.put(*pose):
                    print(f'  arena {seed}: move refused or hung', flush=True)
                    continue
                img, rover = sim.frame()
                if img is None:
                    print(f'  arena {seed}: no frame after a move', flush=True)
                    continue
                save(args.out, split, f'arena{seed}_{done:03d}', img,
                     label_lines(objs, rover, cam))
                done += 1
                count += 1
        finally:
            sim.close()
        print(f'arena {seed} ({split}): {done} views, {count} in all', flush=True)

    # the floor course of drives 11-13 (val: its last 15 %)
    course, objs = course_objects()
    keep_out = [o[2] for o in objs] + [(course['board']['x'], course['board']['y'], 0.25)]
    sim = Sim(os.path.join(SHARE, 'worlds', 'marker_course.sdf'), 'marker_course',
              [models], f'zane_dataset_{os.getpid()}_course',
              os.path.join(args.out, 'worlds', 'course_gz.log'))
    try:
        xs = [o[2][0] for o in objs]
        ys = [o[2][1] for o in objs]
        bounds = (min(xs) - 1.5, max(xs) + 0.5, min(ys) - 1.5, max(ys) + 1.5)
        done = 0
        for _ in range(args.course_views * 2):
            if done >= args.course_views:
                break
            pose = sample_pose(rng, objs, bounds, keep_out, walls=False)
            if pose is None or not sim.put(*pose):
                continue
            img, rover = sim.frame()
            if img is None:
                continue
            split = 'val' if done >= args.course_views * (1 - args.val) else 'train'
            save(args.out, split, f'course_{done:04d}', img, label_lines(objs, rover, cam))
            done += 1
            count += 1
    finally:
        sim.close()
    with open(os.path.join(args.out, 'dataset.yaml'), 'w') as f:
        f.write(f'path: {args.out}\ntrain: images/train\nval: images/val\n'
                f'names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    print(f'DONE {count} images in {args.out}', flush=True)


if __name__ == '__main__':
    main()

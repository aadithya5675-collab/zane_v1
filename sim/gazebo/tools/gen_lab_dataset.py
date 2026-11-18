#!/usr/bin/env python3
"""Synthetic training images of the lab block course (paver blocks on concrete).

    source ~/zane_sim/tools/env.sh
    python3 ~/zane_sim/tools/gen_lab_dataset.py --out ~/zane_sim/dataset_lab --worlds 24 --views 60

Real frames alone (two drives, a handful of blocks) taught the detector those
views only (docs/CAMERA_HAZARDS.md, 2026-11-06). Here every world is a fresh
random layout: dog-bone paver blocks standing, lying, turned, in pairs;
concrete with stains and yellow tape; walls, legs, buckets and discs as
unlabelled clutter; random light. The camera is a free-standing webcam put
down at a RANDOM MOUNT (10-16 cm up, 0-13 deg down, +-7 deg turn) so the
network does not learn one mount -- the real one moved between runs.
Labels: blocks only (class 2, obstacle), from the world as built, with
gen_dataset's occlusion rule.

NOT YET RUN (2026-11-18): the WSL Ubuntu disk went missing before the first
test -- run a 1-world smoke test (--worlds 1 --views 6) and look at the
frames and labels before a full run.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_dataset import CLASSES, SHARE, Sim, label_lines, quat_to_matrix, save  # noqa: E402

W, H, FX = 1280, 720, 690.0
HFOV = 2 * math.atan(W / 2 / FX)
CAM = dict(x=0.0, y=0.0, z=0.0, pitch_up=0.0, yaw=0.0, fx=FX, width=W, height=H)


# -------------------------------------------------------------- textures
def concrete(path, rng, size=1024, tape=True):
    base = rng.uniform(120, 175)
    tint = rng.uniform(-12, 12, 3)
    img = np.full((size, size, 3), base, np.float32) + tint
    for s in (4, 16, 64, 256):                                 # multi-scale noise
        n = cv2.resize(rng.normal(0, 1, (size // s, size // s)).astype(np.float32), (size, size))
        img += n[..., None] * rng.uniform(2, 9)
    for _ in range(rng.integers(0, 6)):                        # dark stains
        mask = np.zeros((size, size), np.float32)
        cv2.ellipse(mask, (int(rng.uniform(0, size)), int(rng.uniform(0, size))),
                    (int(rng.uniform(20, 120)), int(rng.uniform(10, 60))), rng.uniform(0, 180), 0, 360, 1, -1)
        img -= cv2.GaussianBlur(mask, (0, 0), 15)[..., None] * rng.uniform(15, 45)
    if tape and rng.random() < 0.7:                            # yellow floor marking
        y = int(rng.uniform(0.2, 0.8) * size)
        cv2.line(img, (0, y), (size, int(y + rng.uniform(-200, 200))), (40, 170, 225), int(rng.uniform(25, 50)))
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8))


def block_texture(path, rng):
    """Paver concrete: grey to orange-brown, pitted."""
    base = np.array([rng.uniform(95, 165)] * 3) + np.array([rng.uniform(-25, 5), rng.uniform(-10, 10), rng.uniform(0, 35)])
    img = np.full((256, 256, 3), base, np.float32)
    img += rng.normal(0, rng.uniform(6, 16), (256, 256, 1))
    pits = rng.random((256, 256)) < 0.02
    img[pits] *= 0.6
    cv2.imwrite(path, np.clip(cv2.GaussianBlur(img, (3, 3), 0), 0, 255).astype(np.uint8))


# ----------------------------------------------------------------- meshes
def dogbone(path, tex):
    """Dog-bone paver: I-shaped face 0.20 x 0.13 m (waist 0.09), 0.08 thick.
    Local frame: x across the face, y the thickness, z up from the floor."""
    prof = [(-0.065, 0), (0.065, 0), (0.065, 0.045), (0.045, 0.065), (0.045, 0.135), (0.065, 0.155),
            (0.065, 0.20), (-0.065, 0.20), (-0.065, 0.155), (-0.045, 0.135), (-0.045, 0.065), (-0.065, 0.045)]
    n = len(prof)
    v, f = [], []
    for y in (-0.04, 0.04):
        v += [(x, y, z) for x, z in prof]
    for i in range(n):                                          # sides
        j = (i + 1) % n
        f.append((i, j, n + j, n + i))
    v += [(0.0, -0.04, 0.10), (0.0, 0.04, 0.10)]
    for i in range(n):
        j = (i + 1) % n
        f.append((2 * n, j, i))
        f.append((2 * n + 1, n + i, n + j))
    with open(path, 'w') as o:
        o.write(f'mtllib {os.path.basename(path)[:-4]}.mtl\nusemtl m\n')
        for x, y, z in v:
            o.write(f'v {x:.4f} {y:.4f} {z:.4f}\n')
        for x, y, z in v:                                       # planar-ish UVs
            o.write(f'vt {(x + y) * 4 + 0.5:.4f} {z * 4:.4f}\n')
        for face in f:
            o.write('f ' + ' '.join(f'{k + 1}/{k + 1}' for k in face) + '\n')
    with open(path[:-4] + '.mtl', 'w') as o:
        o.write(f'newmtl m\nKa 1 1 1\nKd 1 1 1\nmap_Kd {os.path.basename(tex)}\n')
    return np.array(v)


# ------------------------------------------------------------------ world
def layout(rng):
    """Blocks in a 6 x 6 m room centred on the origin, plus clutter."""
    blocks, clutter = [], []
    n = rng.integers(10, 22)
    while len(blocks) < n:
        x, y = rng.uniform(-2.6, 2.6, 2)
        if any(math.hypot(x - b['x'], y - b['y']) < 0.2 for b in blocks):
            continue
        lying = rng.random() < 0.25
        blocks.append(dict(x=x, y=y, yaw=rng.uniform(-math.pi, math.pi), lying=bool(lying),
                           tex=int(rng.integers(0, 4))))
        if rng.random() < 0.3:                                  # a neighbour: pairs, rows
            a = blocks[-1]['yaw']
            blocks.append(dict(x=x + 0.15 * math.cos(a), y=y + 0.15 * math.sin(a), yaw=a,
                               lying=False, tex=int(rng.integers(0, 4))))
    for _ in range(rng.integers(3, 10)):
        kind = rng.choice(['leg', 'bucket', 'disc', 'box'])
        clutter.append(dict(kind=str(kind), x=rng.uniform(-2.8, 2.8), y=rng.uniform(-2.8, 2.8),
                            c=[float(c) for c in rng.uniform(0.1, 0.95, 3)]))
    return blocks, clutter


def world_sdf(name, blocks, clutter, rng, floor_tex):
    sun = rng.uniform(0.5, 1.0)
    amb = rng.uniform(0.35, 0.7)
    d = rng.normal(0, 0.4, 2)
    out = [f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="{name}">
  <physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <gravity>0 0 0</gravity>
  <scene><ambient>{amb:.2f} {amb:.2f} {amb:.2f} 1</ambient><background>0.85 0.87 0.9 1</background><shadows>true</shadows><grid>false</grid></scene>
  <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 5 0 0 0</pose>
    <diffuse>{sun:.2f} {sun * rng.uniform(0.9, 1):.2f} {sun * rng.uniform(0.8, 1):.2f} 1</diffuse><specular>0.1 0.1 0.1 1</specular>
    <direction>{d[0]:.2f} {d[1]:.2f} -1</direction></light>
  <model name="floor"><static>true</static><link name="l"><visual name="v">
    <geometry><mesh><uri>model://lab_floor/floor.obj</uri></mesh></geometry></visual></link></model>"""]
    for k, (x0, y0, x1, y1) in enumerate([(-3, -3, 3, -3), (3, -3, 3, 3), (3, 3, -3, 3), (-3, 3, -3, -3)]):
        c = rng.uniform(0.75, 0.95)
        out.append(f"""  <model name="wall{k}"><static>true</static><pose>{(x0 + x1) / 2} {(y0 + y1) / 2} 0.6 0 0 {math.atan2(y1 - y0, x1 - x0):.4f}</pose>
    <link name="l"><visual name="v"><geometry><box><size>6 0.05 1.2</size></box></geometry>
    <material><diffuse>{c:.2f} {c:.2f} {c * 0.97:.2f} 1</diffuse><ambient>{c:.2f} {c:.2f} {c:.2f} 1</ambient></material></visual></link></model>""")
    for k, b in enumerate(blocks):
        roll = math.pi / 2 if b['lying'] else 0.0
        z = 0.04 if b['lying'] else 0.0
        out.append(f"""  <model name="block{k}"><static>true</static><pose>{b['x']:.3f} {b['y']:.3f} {z} {roll} 0 {b['yaw']:.3f}</pose>
    <link name="l"><visual name="v"><geometry><mesh><uri>model://lab_floor/block{b['tex']}.obj</uri></mesh></geometry></visual></link></model>""")
    for k, c in enumerate(clutter):
        col = ' '.join(f'{v:.2f}' for v in c['c'])
        geom, z = {'leg': ('<cylinder><radius>0.015</radius><length>0.7</length></cylinder>', 0.35),
                   'bucket': ('<cylinder><radius>0.15</radius><length>0.3</length></cylinder>', 0.15),
                   'disc': ('<cylinder><radius>0.18</radius><length>0.03</length></cylinder>', 0.015),
                   'box': ('<box><size>0.5 0.4 0.6</size></box>', 0.3)}[c['kind']]
        out.append(f"""  <model name="clutter{k}"><static>true</static><pose>{c['x']:.3f} {c['y']:.3f} {z} 0 0 0</pose>
    <link name="l"><visual name="v"><geometry>{geom}</geometry><material><diffuse>{col} 1</diffuse><ambient>{col} 1</ambient></material></visual></link></model>""")
    out.append(f"""  <model name="webcam"><static>true</static><pose>0 0 0.13 0 0 0</pose>
    <link name="l"><sensor name="cam" type="camera"><always_on>1</always_on><update_rate>10</update_rate><topic>/zane/camera/image</topic>
      <camera><horizontal_fov>{HFOV:.5f}</horizontal_fov><image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>
      <clip><near>0.05</near><far>20</far></clip></camera></sensor></link></model>
</world></sdf>""")
    return '\n'.join(out)


def floor_obj(path):
    with open(path, 'w') as o:
        o.write('mtllib floor.mtl\nusemtl m\nv -3 -3 0\nv 3 -3 0\nv 3 3 0\nv -3 3 0\n'
                'vt 0 0\nvt 4 0\nvt 4 4\nvt 0 4\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n')
    with open(path[:-4] + '.mtl', 'w') as o:
        o.write('newmtl m\nKa 1 1 1\nKd 1 1 1\nmap_Kd floor.png\n')


def block_points(b, local):
    """World vertices of a placed block."""
    p = local.copy()
    if b['lying']:                                  # roll 90 deg about x, lifted 4 cm
        p = np.column_stack((p[:, 0], -p[:, 2], p[:, 1] + 0.04))
    c, s = math.cos(b['yaw']), math.sin(b['yaw'])
    return np.column_stack((b['x'] + c * p[:, 0] - s * p[:, 1], b['y'] + s * p[:, 0] + c * p[:, 1], p[:, 2]))


# ------------------------------------------------------------------ views
class FreeCam(Sim):
    def put_cam(self, x, y, z, pitch_up, yaw):
        """The webcam's pose; Gazebo pitch is positive DOWN about +y."""
        import subprocess
        q = _quat(0.0, -pitch_up, yaw)
        req = (f'name: "webcam" position: {{x: {x:.4f} y: {y:.4f} z: {z:.4f}}} '
               f'orientation: {{w: {q[0]:.6f} x: {q[1]:.6f} y: {q[2]:.6f} z: {q[3]:.6f}}}')
        try:
            done = subprocess.run(['gz', 'service', '-s', f'/world/{self.world}/set_pose',
                                   '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                                   '--timeout', '3000', '--req', req],
                                  env=self.env, capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False
        return 'true' in done.stdout

    def _poses(self, msg):
        for p in msg.pose:
            if p.name == 'webcam':
                self.pose = p


def _quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2),
                              math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=os.path.expanduser('~/zane_sim/dataset_lab'))
    ap.add_argument('--worlds', type=int, default=24)
    ap.add_argument('--views', type=int, default=60)
    ap.add_argument('--val', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=9000)
    args = ap.parse_args()
    for split in ('train', 'val'):
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(args.out, sub, split), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    count = 0
    n_val = max(1, int(round(args.worlds * args.val)))
    for k in range(args.worlds):
        split = 'val' if k >= args.worlds - n_val else 'train'
        wdir = os.path.join(args.out, 'worlds', f'lab{k}')
        mdir = os.path.join(wdir, 'models', 'lab_floor')
        os.makedirs(mdir, exist_ok=True)
        concrete(os.path.join(mdir, 'floor.png'), rng)
        floor_obj(os.path.join(mdir, 'floor.obj'))
        local = None
        for t in range(4):
            block_texture(os.path.join(mdir, f'tex{t}.png'), rng)
            local = dogbone(os.path.join(mdir, f'block{t}.obj'), os.path.join(mdir, f'tex{t}.png'))
        with open(os.path.join(mdir, 'model.config'), 'w') as o:
            o.write('<?xml version="1.0"?><model><name>lab_floor</name><sdf version="1.9">model.sdf</sdf></model>')
        with open(os.path.join(mdir, 'model.sdf'), 'w') as o:
            o.write('<?xml version="1.0"?><sdf version="1.9"><model name="lab_floor"><static>true</static><link name="l"/></model></sdf>')
        blocks, clutter = layout(rng)
        world = os.path.join(wdir, 'lab.sdf')
        with open(world, 'w') as o:
            o.write(world_sdf('lab', blocks, clutter, rng, 'floor.png'))
        objs = [(2, block_points(b, local), (b['x'], b['y'], 0.12)) for b in blocks]
        sim = FreeCam(world, 'lab', [os.path.join(wdir, 'models'), os.path.join(SHARE, 'models')],
                      f'zane_lab_{os.getpid()}_{k}', os.path.join(wdir, 'gz.log'))
        done = 0
        try:
            for _ in range(args.views * 3):
                if done >= args.views:
                    break
                # aim at a block 0.4-2.5 m off most of the time
                b = blocks[rng.integers(len(blocks))]
                dist, side = rng.uniform(0.4, 2.5), rng.uniform(-math.pi, math.pi)
                x, y = b['x'] - dist * math.cos(side), b['y'] - dist * math.sin(side)
                if abs(x) > 2.7 or abs(y) > 2.7 or any(math.hypot(x - o['x'], y - o['y']) < 0.3 for o in blocks):
                    continue
                yaw = side + rng.normal(0, 0.35) if rng.random() < 0.8 else rng.uniform(-math.pi, math.pi)
                z, pitch = rng.uniform(0.10, 0.16), math.radians(rng.uniform(-13, 0))
                if not sim.put_cam(x, y, z, pitch, yaw):
                    continue
                img, pose = sim.frame(settle=0.4)
                if img is None:
                    continue
                save(args.out, split, f'lab{k}_{done:03d}', img, label_lines(objs, pose, CAM))
                done += 1
                count += 1
        finally:
            sim.close()
        print(f'world {k} ({split}): {len(blocks)} blocks, {done} views, {count} in all', flush=True)
    with open(os.path.join(args.out, 'dataset.yaml'), 'w') as f:
        f.write(f'path: {args.out}\ntrain: images/train\nval: images/val\n'
                f'names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    print(f'DONE {count} images in {args.out}', flush=True)


if __name__ == '__main__':
    main()

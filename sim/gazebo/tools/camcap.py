#!/usr/bin/env python3
"""Screenshots without the Gazebo window: spawn camera sensors into the
running arena (the server renders them), follow the rover with one, and save
frames every 10 s until the run writes report.json.

    source ~/zane_sim/tools/env.sh
    python3 ~/zane_sim/tools/camcap.py <out_dir>
"""
import glob, math, os, sys, time
import cv2, numpy as np
from gz.transport13 import Node
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V

W = 'cac2026_arena'
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
RUN = sorted(glob.glob(os.path.expanduser('~/zane_sim/runs/*/')))[-1]
node = Node()
latest, rover = {}, {}


def cam(name, pose, hfov, w, h):
    return f"""<sdf version="1.9"><model name="{name}"><static>true</static><pose>{pose}</pose>
<link name="l"><sensor name="c" type="camera"><topic>/shots/{name}</topic><update_rate>2</update_rate>
<camera><horizontal_fov>{hfov}</horizontal_fov><image><width>{w}</width><height>{h}</height><format>R8G8B8</format></image>
<clip><near>0.05</near><far>40</far></clip></camera><always_on>1</always_on></sensor></link></model></sdf>"""


def spawn(name, sdf):
    req = EntityFactory(); req.sdf = sdf; req.name = name
    ok, rep = node.request(f'/world/{W}/create', req, EntityFactory, Boolean, 5000)
    print('spawn', name, ok and rep.data, flush=True)


def on_image(name):
    def cb(msg):
        latest[name] = msg
    return cb


def on_pose(msg):
    for p in msg.pose:
        if p.name.startswith('zane'):
            q = p.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            rover.update(x=p.position.x, y=p.position.y, yaw=yaw)


spawn('shot_overview', cam('shot_overview', '-1.3 -2.0 5.2 0 0.62 0.62', 1.2, 1600, 900))
spawn('shot_top', cam('shot_top', '4.5 2.5 9.6 0 1.5707 1.5708', 1.0, 1600, 900))
spawn('shot_chase', cam('shot_chase', '0 0 1 0 0.5 0', 1.3, 1280, 720))
for n in ('shot_overview', 'shot_top', 'shot_chase'):
    node.subscribe(Image, f'/shots/{n}', on_image(n))
node.subscribe(Pose_V, f'/world/{W}/pose/info', on_pose)


def save(name, tag):
    msg = latest.get(name)
    if msg is None:
        return False
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
    cv2.imwrite(os.path.join(OUT, f'{tag}_{name[5:]}.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return True


start, k = time.time(), 0
while time.time() - start < 900:
    time.sleep(1.0)
    if rover:
        y = rover['yaw']
        p = Pose(); p.name = 'shot_chase'
        p.position.x = rover['x'] - 1.4 * math.cos(y); p.position.y = rover['y'] - 1.4 * math.sin(y)
        p.position.z = 1.1
        cy, sy, cp, sp = math.cos(y / 2), math.sin(y / 2), math.cos(0.3), math.sin(0.3)  # pitch 0.6
        p.orientation.w = cp * cy; p.orientation.x = -sp * sy; p.orientation.y = sp * cy; p.orientation.z = cp * sy
        node.request(f'/world/{W}/set_pose', p, Pose, Boolean, 2000)
    done = os.path.exists(os.path.join(RUN, 'report.json'))
    if int(time.time() - start) // 10 >= k or done:
        time.sleep(1.5)                     # let the chase camera render at its new pose
        tag = f'{k:02d}_t{int(time.time() - start)}s'
        got = [n for n in ('shot_overview', 'shot_top', 'shot_chase') if save(n, tag)]
        print(tag, 'saved', got, 'rover', {a: round(b, 2) for a, b in rover.items()}, flush=True)
        k += 1
    if done:
        print('DONE', RUN, flush=True)
        break

"""Checks on what the simulator hands to Unreal: every part lands where
MuJoCo has it once Unreal composes the transforms its way, faces keep their
outward winding, and the shared-memory block carries the live state.

    python -m pytest sim/test_unreal_link.py -q
"""
import json
import os
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import terrain as T  # noqa: E402
import unreal_link as U  # noqa: E402
from arena3d import Arena3D  # noqa: E402


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    a = Arena3D(seed=11)
    a.set_throttle(0.12, 0.05)
    a.set_bucket(0.4)
    a.advance(0.6)                       # the rover is turning, the bucket curled
    folder = str(tmp_path_factory.mktemp('scene'))
    U.export_scene(a, folder)
    with open(os.path.join(folder, 'scene.json')) as f:
        scene = json.load(f)
    return a, folder, scene


def _ue_world(scene, link_bodies, obj, points):
    """What the C++ side computes: body pose (from the link) * the object's
    pose (from scene.json) * the mesh's vertices."""
    q, p = np.array(obj['quat']), np.array(obj['pos'])
    local = np.array([U.quat_rotate_ue(q, v) for v in points]) + p
    if obj['body'] < 0:
        return local
    b = link_bodies[obj['body']]
    return np.array([U.quat_rotate_ue(b[3:], v) for v in local]) + b[:3]


def test_every_part_lands_where_mujoco_has_it(exported):
    a, folder, scene = exported
    m, d = a.model, a.data
    link = U.Link(name='ZaneArenaLinkTest1')
    link.publish_scene(a, folder)
    bodies = link.bodies.copy()
    checked = set()
    for obj in scene['objects']:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, obj['name'])
        if g < 0:
            continue                                  # unnamed geoms
        pos, _, _, _ = U.read_zmesh(os.path.join(folder, obj['mesh']))
        sample = pos[:: max(1, len(pos) // 40)].astype(float)
        ue = _ue_world(scene, bodies, obj, sample)
        local_m = sample / U._MIRROR                  # back to MuJoCo metres
        world_m = d.geom_xpos[g] + local_m @ d.geom_xmat[g].reshape(3, 3).T
        np.testing.assert_allclose(ue, U.to_ue(world_m), atol=0.02)   # 0.2 mm
        checked.add(obj['name'])
    link.close()
    for name in ('vis_frame', 'vis_bucket', 'vis_mast', 'rock0', 'post0', 'hall_floor'):
        assert name in checked


def test_faces_keep_their_outward_winding(exported):
    _, folder, scene = exported
    for fname in ('bucket.zmesh', 'chassis_frame.zmesh', 'wheel_fl.zmesh', 'rock0.zmesh',
                  scene['grains']['variants'][0]):
        pos, nrm, _, faces = U.read_zmesh(os.path.join(folder, fname))
        p = pos[faces].astype(float)
        # Unreal's front-face normal: (P1 - P2) x (P0 - P2)
        n = np.cross(p[:, 1] - p[:, 2], p[:, 0] - p[:, 2])
        area = np.linalg.norm(n, axis=1)
        agree = np.einsum('ij,ij->i', n, nrm[faces].mean(axis=1)) > 0
        assert (area * agree).sum() / area.sum() > 0.995, fname


def test_the_scene_describes_bed_grains_and_bodies(exported):
    a, folder, scene = exported
    t = scene['terrain']
    assert (t['ncol'], t['nrow']) == (T.NCOL, T.NROW)
    assert os.path.exists(os.path.join(folder, t['albedo']))
    assert os.path.exists(os.path.join(folder, t['detail_normal']))
    assert os.path.exists(os.path.join(folder, t['detail_albedo']))
    assert len(t['detail_mean']) == 3
    g = scene['grains']
    assert len(g['colors']) == a.sand.capacity
    assert all(os.path.exists(os.path.join(folder, v)) for v in g['variants'])
    assert os.path.exists(os.path.join(folder, g['palette']))
    # each particle is drawn as a clump of M-sand grains about its own size
    pos, _, uv, faces = U.read_zmesh(os.path.join(folder, g['variants'][0]))
    extent = (pos.max(axis=0) - pos.min(axis=0)) / 100.0      # cm -> m
    assert extent.max() < 2.6 * a.sand.radius and len(faces) > 200 and uv is not None
    assert scene['soil']['rock'] == 'granite' and scene['soil']['grains_per_particle'] > 1000
    assert scene['bodies'][0] == 'rover'
    assert {'wheel_fl', 'wheel_rr', 'bucket'} <= set(scene['bodies'])
    rocks = [o for o in scene['objects'] if o['name'].startswith('rock')]
    assert len(rocks) == len(a.rocks)
    assert all(o['material']['texture'] for o in rocks)
    glass = [o for o in scene['objects'] if o['material']['kind'] == 'glass']
    assert len(glass) == 4 and not any(o['shadow'] for o in glass)


def test_the_link_carries_the_live_state(exported):
    a, folder, _ = exported
    link = U.Link(name='ZaneArenaLinkTest2')
    first = link.get('scene_id')
    link.publish_scene(a, folder)
    assert link.get('magic') == U.MAGIC
    assert link.get('seq') % 2 == 0
    assert link.get('scene_id') != first
    offs, size = U.layout_offsets()
    assert link.get('total_bytes') == size and link.get('off_heights') == offs['off_heights']
    np.testing.assert_allclose(link.heights, a.terrain.h * 100, atol=1e-3)
    x, y, _ = a.pose()
    np.testing.assert_allclose(link.bodies[0, :2], [x * 100, -y * 100], atol=1.0)
    # particles
    a.sand.spawn(50, *a._bucket_frame(), np.zeros(3), a.terrain.h, T.RES)
    link.write(a, 'seed\t11')
    n = link.get('grain_count')
    assert n == a.sand.count
    np.testing.assert_allclose(link.grain_pos[:n], U.to_ue(a.sand.pos[link.grain_idx[:n]]),
                               atol=1e-3)
    # the webcam looks forward and a little down, from over the bucket
    fwd = np.array(link.get('cam_forward'))
    assert fwd[2] < 0 and abs(np.linalg.norm(fwd) - 1) < 1e-5
    # keys queued by Unreal come back in order, once
    off = link.offsets['off_keys']
    for k, code in enumerate((265, 265, 78)):
        link.keys[k] = code
    U.struct.pack_into('<I', link.mm, U.FIELDS['key_head'][0], 3)
    assert link.pressed() == [265, 265, 78] and link.pressed() == []
    assert off == U.layout_offsets()[0]['off_keys']
    link.close()

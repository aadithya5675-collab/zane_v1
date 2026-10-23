"""Turn the rover's STEP assembly into the meshes and numbers the 3D arena uses.

The STEP is preferred over the STL export of the same model: it keeps every
part's name (Bucket, 60 Kg Servo, tyre, rim, motor ...), so the bucket and the
wheels come apart cleanly and can move, and it carries exact geometry rather
than one welded triangle soup.

What comes out, in sim/assets/rover_v2/:

  chassis_*.stl   everything bolted to the deck, one mesh per material
  wheel_<n>.stl   the tyre, centred on its own axle (fl fr rl rr)
  hub_<n>.stl     its rim and 6 mm coupling, same frame
  bucket.stl      the scoop, in a frame whose origin is the servo shaft
  plate_<s>.stl   the bucket's two end plates as convex prisms (collision)
  rover.json      every number measured off the model

CAD frame: metres, bucket toward -y, +x to the right (looking from the bucket
end, -x), z up. Body frame (REP-103): +x forward, +y left, z up, origin on the
ground under the deck centre. body = (-cad_y, cad_x, cad_z - ground_z).

FORWARD IS THE BUCKET END, and the camera faces the same way. The bucket is a
drum of radius 43.5-45.9 mm centred on the servo shaft, open forward and up,
with a flared lip that reaches the ground ahead of the front wheels: the rover
drives into the sand to fill it. Positive joint angle curls it (lip up, sand
held); negative tips the opening toward the ground to pour out in front.
(The CAD has a "USB CAM" label plate at the other end; the camera is mounted
over the bucket instead, so it looks where the rover digs and drives.)

    python sim/prepare_rover.py "C:/path/to/Rover Test'27.step"
"""
import argparse
import json
import math
import os

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'assets', 'rover_v2')

#: How finely the wheels' exact surfaces are turned into triangles (file
#: units, mm; radians). The default tessellation (0.01 mm) makes 200k faces
#: per tyre; decimating that afterwards tears the tread apart, because a STEP
#: tessellation is a patchwork of separate faces, not one closed mesh.
#: Tessellating the wheels coarser from the exact geometry instead gives
#: clean lugs and lettering at ~33k faces per tyre. Everything else keeps the
#: fine default: the bucket's drum and the LiDAR are measured off their mesh.
WHEEL_TOL_LINEAR = 0.12
WHEEL_TOL_ANGULAR = 0.35
WHEEL_PARTS = ('tire', 'rim', '6mm_adaptor')


def to_body(v, ground_z):
    """CAD metres to body metres (+x forward = bucket end, REP-103)."""
    v = np.asarray(v, dtype=float)
    return np.column_stack((-v[:, 1], v[:, 0], v[:, 2] - ground_z))


def load_parts(path):
    """{node name: mesh in CAD metres} for every solid in the assembly, the
    wheels from a coarser tessellation (see WHEEL_TOL_LINEAR)."""
    fine = trimesh.load(path)
    coarse = trimesh.load(path, tol_linear=WHEEL_TOL_LINEAR, tol_angular=WHEEL_TOL_ANGULAR)
    parts = {}
    for scene, wheels in ((fine, False), (coarse, True)):
        for node in scene.graph.nodes_geometry:
            if (node.split(':')[0] in WHEEL_PARTS) != wheels:
                continue
            transform, name = scene.graph[node]
            mesh = scene.geometry[name].copy()
            mesh.apply_transform(transform)
            parts[node] = mesh
    return parts


def classify(parts):
    """Group the STEP nodes into what the simulator animates."""
    groups = {'frame': [], 'motor': [], 'mount': [], 'servo': [], 'lidar': [],
              'bucket': [], 'wheel': {}}
    for name, mesh in parts.items():
        if name.startswith('Bucket'):
            groups['bucket'].append(mesh)
        elif 'Servo' in name:
            groups['servo'].append(mesh)
        elif name.startswith('Lidar'):
            groups['lidar'].append(mesh)
        elif 'Motor' in name:
            groups['motor'].append(mesh)
        elif name.split(':')[0] in ('tire', 'rim', '6mm_adaptor'):
            kind = name.split(':')[0]
            key = name.split(':', 1)[1]            # '1', '1_1', ...
            groups['wheel'].setdefault(key, {})[kind] = mesh
        elif name.startswith('=>') and mesh.extents[0] > 0.2:
            groups['frame'].append(mesh)           # the deck and brackets
        else:
            groups['mount'].append(mesh)           # motor mounts
    if len(groups['wheel']) != 4 or not groups['bucket']:
        raise SystemExit(f'unexpected assembly: wheels {len(groups["wheel"])}, '
                         f'bucket parts {len(groups["bucket"])}')
    return groups


def servo_shaft(servo, bucket_x_max):
    """Centre of the servo's output spline -- the bucket's hinge -- in CAD.

    The spline is the only part of the servo that reaches the bucket's end
    plate; its cross-section there is a small disc on the shaft axis (x).
    """
    v = servo.vertices
    near = v[np.abs(v[:, 0] - (bucket_x_max + 1.2e-3)) < 1.5e-3]
    if len(near) < 10:
        raise SystemExit('could not find the servo spline next to the bucket')
    y = 0.5 * (near[:, 1].min() + near[:, 1].max())
    z = 0.5 * (near[:, 2].min() + near[:, 2].max())
    return y, z


def section_xz(mesh, y):
    """Points (x, z) where the body-frame plane y = ``y`` cuts ``mesh``."""
    sec = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    if sec is None:
        raise SystemExit(f'no bucket section at y = {y:.4f}')
    return np.vstack([sec.vertices[e.points][:, [0, 2]] for e in sec.entities])


def bucket_profile(bucket):
    """Measure the scoop in its own frame (body axes, origin on the shaft).

    Angles are measured in the x-z plane from +x (forward) toward +z (up).
    Returns the shell's inner/outer radius, the angle of its lip end and of
    its top edge (unwrapped so that going from one to the other runs along
    the shell, not across the mouth), the flared lip's outer skin, and the end
    plate outline (its convex hull).
    """
    y_mid = 0.5 * (bucket.bounds[0, 1] + bucket.bounds[1, 1])
    shell = section_xz(bucket, y_mid)
    r = np.hypot(shell[:, 0], shell[:, 1])
    ang = np.degrees(np.arctan2(shell[:, 1], shell[:, 0]))
    drum = r < 0.0475
    inner = float(np.percentile(r[drum], 2))
    outer = float(np.percentile(r[drum], 98))
    # The mouth is the widest angular gap in the drum; the shell is the rest.
    a = np.sort(ang[drum])
    gaps = np.diff(np.concatenate((a, [a[0] + 360.0])))
    k = int(np.argmax(gaps))
    first, last = float(a[(k + 1) % len(a)]), float(a[k])
    if last < first:
        last += 360.0
    # The flare leaves the drum at its bottom end; that end is the lip end.
    flare = shell[~drum]
    flare = flare[np.argsort(np.hypot(flare[:, 0], flare[:, 1]))]
    root = math.degrees(math.atan2(flare[0, 1], flare[0, 0]))

    def near(x, y):
        return min(abs((x - y + 180.0) % 360.0 - 180.0), 360.0)
    lip_end, top_end = (first, last) if near(first, root) < near(last, root) else (last, first)
    # The drum proper ends where the flare's outer skin leaves it.
    lip_end = root + 360.0 * round((lip_end - root) / 360.0)
    tip = flare[np.argmax(np.hypot(flare[:, 0], flare[:, 1]))]
    xs = np.linspace(flare[0, 0], tip[0], 4)
    skin = []
    for x in xs:
        close = flare[np.abs(flare[:, 0] - x) < 0.004]
        skin.append((float(x), float(close[:, 1].min()) if len(close) else float(tip[1])))
    # End plate: the cut 1.5 mm inside one plate's outer face.
    plate = section_xz(bucket, bucket.bounds[0, 1] + 0.0015)
    outline = plate[ConvexHull(plate).vertices]
    return {
        'shell_inner': inner, 'shell_outer': outer,
        'shell_from_deg': lip_end, 'shell_to_deg': top_end,
        'lip_skin': skin, 'lip_tip': [float(tip[0]), float(tip[1])],
        'plate_outline': [[float(a), float(b)] for a, b in outline],
    }


def prism(outline_xz, y0, y1):
    """A convex prism: ``outline_xz`` (x, z) extruded between y0 and y1."""
    pts = np.array(outline_xz)
    v = np.vstack([np.column_stack((pts[:, 0], np.full(len(pts), y), pts[:, 1]))
                   for y in (y0, y1)])
    return trimesh.convex.convex_hull(v)


def box_of(meshes, ground_z):
    """Axis-aligned body-frame box (centre, half sizes) around ``meshes``."""
    v = to_body(np.vstack([m.vertices for m in meshes]), ground_z)
    lo, hi = v.min(axis=0), v.max(axis=0)
    return [float(c) for c in (lo + hi) / 2], [float(h) for h in (hi - lo) / 2]


def main():
    """Split, measure and write the assets."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step')
    args = parser.parse_args()

    parts = load_parts(args.step)
    g = classify(parts)
    tyres = [w['tire'] for w in g['wheel'].values()]
    ground_z = float(min(t.bounds[0, 2] for t in tyres))
    os.makedirs(OUT, exist_ok=True)

    def export(meshes, name, origin=(0.0, 0.0, 0.0)):
        merged = trimesh.util.concatenate(meshes)
        verts = to_body(merged.vertices, ground_z) - np.asarray(origin)
        # The axis swap is a proper rotation, so face winding is preserved.
        mesh = trimesh.Trimesh(verts, merged.faces, process=False)
        mesh.export(os.path.join(OUT, name))
        return mesh

    for key in ('frame', 'motor', 'mount', 'servo', 'lidar'):
        export(g[key], f'chassis_{key}.stl')

    wheels = {}
    for w in g['wheel'].values():
        centre = to_body([w['tire'].bounds.mean(axis=0)], ground_z)[0]
        name = ('f' if centre[0] > 0 else 'r') + ('l' if centre[1] > 0 else 'r')
        # tyre and hub apart, so each can be drawn in its own material (the
        # wheel is Robocraze's 125 mm black tyre on a blue rim)
        export([w['tire']], f'wheel_{name}.stl', origin=centre)
        export([p for k, p in w.items() if k != 'tire'], f'hub_{name}.stl', origin=centre)
        wheels[name] = [float(c) for c in centre]
    radius = float(np.mean([t.extents[1] / 2 for t in tyres]))
    width = float(np.mean([t.extents[0] for t in tyres]))

    bucket = trimesh.util.concatenate(g['bucket'])
    servo = trimesh.util.concatenate(g['servo'])
    sy, sz = servo_shaft(servo, bucket.bounds[1, 0])
    pivot = to_body([[0.5 * (bucket.bounds[0, 0] + bucket.bounds[1, 0]), sy, sz]],
                    ground_z)[0]
    local = export(g['bucket'], 'bucket.stl', origin=pivot)
    profile = bucket_profile(local)
    y_lo, y_hi = float(local.bounds[0, 1]), float(local.bounds[1, 1])
    plate_t = 0.003
    prism(profile['plate_outline'], y_lo, y_lo + plate_t).export(
        os.path.join(OUT, 'plate_r.stl'))
    prism(profile['plate_outline'], y_hi - plate_t, y_hi).export(
        os.path.join(OUT, 'plate_l.stl'))

    lidar = g['lidar'][0]
    lidar_body = to_body(lidar.vertices, ground_z)
    whole = to_body(np.vstack([m.vertices for m in parts.values()]), ground_z)

    # The deck plate is the frame's widest, thinnest component.
    frame_parts = trimesh.util.concatenate(g['frame']).split(only_watertight=False)
    deck = max(frame_parts, key=lambda p: p.extents[0] * p.extents[1]
               / max(p.extents[2], 1e-4))
    # the bucket's side brackets, reaching out past the deck toward the bucket
    rear = [p for p in frame_parts if p.bounds[0, 1] < -0.23 and p.extents[1] > 0.1]

    geometry = {
        'source': os.path.basename(args.step),
        'overall_length': float(np.ptp(whole[:, 0])),
        'overall_width': float(np.ptp(whole[:, 1])),
        'overall_height': float(np.ptp(whole[:, 2])),
        'x_min': float(whole[:, 0].min()), 'x_max': float(whole[:, 0].max()),
        'y_min': float(whole[:, 1].min()), 'y_max': float(whole[:, 1].max()),
        'wheel_radius': radius, 'wheel_width': width, 'wheel_centres': wheels,
        'lidar_centre': [float(c) for c in lidar_body.mean(axis=0)],
        'lidar_top': float(lidar_body[:, 2].max()),
        'lidar_bottom': float(lidar_body[:, 2].min()),
        'lidar_radius': float(np.ptp(lidar_body[:, 0]) / 2),
        'deck': box_of([deck], ground_z),
        'motors': [box_of([m], ground_z) for m in g['motor']],
        'mounts': [box_of([m], ground_z) for m in g['mount']],
        'servo': box_of(g['servo'], ground_z),
        'brackets': [box_of([p], ground_z) for p in rear],
    'forward': 'bucket end (CAD -y)',
        'bucket_pivot': [float(c) for c in pivot],
        'bucket_y_range': [float(y_lo), float(y_hi)],
        'bucket_plate_thickness': plate_t,
        **{f'bucket_{k}': v for k, v in profile.items()},
    }
    with open(os.path.join(OUT, 'rover.json'), 'w') as handle:
        json.dump(geometry, handle, indent=2)
    summary = {k: v for k, v in geometry.items()
               if not isinstance(v, list) or len(v) <= 3}
    print(json.dumps(summary, indent=2))
    print('rear brackets:', len(rear), ' motors:', len(g['motor']),
          ' mounts:', len(g['mount']))


if __name__ == '__main__':
    main()

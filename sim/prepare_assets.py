"""Split the rover CAD export into the pieces the simulator animates.

The STL from the CAD tool is one soup of 45 disconnected shells: four tyres,
four hubs, four motors, the deck, the LiDAR, the camera plate and a handful of
fasteners. The simulator needs three things out of it:

  chassis.stl  everything bolted to the deck, which moves as one rigid body
  lidar.stl    the scanner, coloured separately so it is easy to find
  wheel.stl    ONE wheel (tyre + hub + coupler), centred on its own axle, so
               it can be reused four times and actually spin

and a geometry.json of the numbers measured off the model -- wheel radius,
wheel positions, where the LiDAR and camera sit -- so nothing about the body
is typed in by hand.

The CAD frame is millimetres with +y forward, +x to the right and z up (the
camera plate is at +y). The simulator uses REP-103: metres, +x forward, +y
left, z up, origin on the ground under the deck centre. The conversion is

    body_x = cad_y,   body_y = -cad_x,   body_z = cad_z - ground_z

Run once after the CAD changes:

    python sim/prepare_assets.py "C:/path/to/Rover Test'27.stl"
"""
import argparse
import json
import os

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, 'assets')


def to_body(vertices, ground_z):
    """CAD millimetres (+y forward) to body metres (+x forward, REP-103)."""
    v = np.asarray(vertices, dtype=float)
    return np.column_stack((v[:, 1], -v[:, 0], v[:, 2] - ground_z)) / 1000.0


def classify(parts):
    """Sort shells into wheels, the LiDAR, and everything else."""
    tyres = [p for p in parts
             if p.extents[1] > 120 and p.extents[2] > 120 and p.extents[0] < 70]
    if len(tyres) != 4:
        raise SystemExit(f'expected 4 tyres, found {len(tyres)}; '
                         'the classification rules need revisiting')
    wheel_centres = [p.bounds.mean(axis=0) for p in tyres]
    radius = float(np.mean([p.extents[1] / 2.0 for p in tyres]))

    wheels = {i: [] for i in range(4)}
    lidar, chassis = [], []
    for part in parts:
        centre = part.bounds.mean(axis=0)
        # A part belongs to a wheel if it sits inside that tyre's envelope.
        # Motors reach into the envelope from inboard, so the lateral test
        # is on the part's whole extent, not just its centre.
        owner = None
        for i, wc in enumerate(wheel_centres):
            inside_lat = (part.bounds[0, 0] >= wc[0] - 35.0
                          and part.bounds[1, 0] <= wc[0] + 35.0)
            near = np.hypot(centre[1] - wc[1], centre[2] - wc[2]) < radius
            if inside_lat and near:
                owner = i
                break
        if owner is not None:
            wheels[owner].append(part)
        elif (abs(centre[0]) < 60 and abs(centre[1]) < 60
              and part.bounds[1, 2] > 150):
            lidar.append(part)
        else:
            chassis.append(part)
    return wheels, wheel_centres, radius, lidar, chassis


def main():
    """Split, measure and write the assets."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stl')
    args = parser.parse_args()

    whole = trimesh.load(args.stl, force='mesh')
    ground_z = float(whole.bounds[0, 2])
    parts = whole.split(only_watertight=False)
    wheels, centres, radius, lidar, chassis = classify(parts)
    os.makedirs(ASSETS, exist_ok=True)

    def write(meshes, name, origin_body=(0.0, 0.0, 0.0)):
        merged = trimesh.util.concatenate(meshes)
        verts = to_body(merged.vertices, ground_z) - np.asarray(origin_body)
        # The axis swap is a proper rotation, so face winding is preserved.
        out = trimesh.Trimesh(verts, merged.faces, process=False)
        out.export(os.path.join(ASSETS, name))
        return out

    write(chassis, 'chassis.stl')
    lidar_mesh = write(lidar, 'lidar.stl')

    # Front-left wheel is the template; all four are the same part.
    body_centres = to_body(np.array(centres), ground_z)
    front_left = int(np.argmax(body_centres[:, 0] + body_centres[:, 1]))
    template = write(wheels[front_left], 'wheel.stl',
                     origin_body=body_centres[front_left])

    lidar_bounds = lidar_mesh.bounds
    body = to_body(whole.vertices, ground_z)
    geometry = {
        'source': os.path.basename(args.stl),
        'overall_length': float(np.ptp(body[:, 0])),
        'overall_width': float(np.ptp(body[:, 1])),
        'overall_height': float(np.ptp(body[:, 2])),
        'x_min': float(body[:, 0].min()), 'x_max': float(body[:, 0].max()),
        'y_min': float(body[:, 1].min()), 'y_max': float(body[:, 1].max()),
        'wheel_radius': radius / 1000.0,
        'wheel_width': float(np.ptp(template.vertices[:, 1])),
        'wheel_centres': [[float(v) for v in c] for c in body_centres],
        'lidar_centre': [float(v) for v in lidar_bounds.mean(axis=0)],
        'lidar_top': float(lidar_bounds[1, 2]),
        'lidar_radius': float(max(np.ptp(lidar_bounds[:, 0]),
                                  np.ptp(lidar_bounds[:, 1])) / 2.0),
    }
    with open(os.path.join(ASSETS, 'geometry.json'), 'w') as handle:
        json.dump(geometry, handle, indent=2)
    print(json.dumps(geometry, indent=2))
    print(f'wheel parts: {[len(w) for w in wheels.values()]}, '
          f'lidar parts: {len(lidar)}, chassis parts: {len(chassis)}')


if __name__ == '__main__':
    main()

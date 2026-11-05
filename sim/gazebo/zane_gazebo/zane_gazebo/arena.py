"""The 2026 Caterpillar Autonomy Challenge arena, from the rulebook. No ROS.

    python3 -m zane_gazebo.arena --seed 7 --out <dir>      # world + layout

Coordinates follow the rulebook's arena schematic (p. 9): origin at the
starting zone's outer corner, x along the 9 m length towards the excavation
zone, y along the 5 m width, z up from the sand surface.

WHAT THE RULES FIX (rulebook 2026, pp. 3, 8-9, 12-15)
  arena            ~9 x ~5 m, ~30 cm of tilled, dry sand
  starting zone    x 0-2, y 0-2; no rocks or craters; start pose and
                   heading drawn at random before each attempt
  obstacle zone    x 0-5 (outside the starting zone): at least 3 boulders,
                   30-40 cm across, random heights; at least 3 craters,
                   no wider or deeper than 40-50 cm; random placement
  excavation zone  x 5-9 (outside the construction zone); may hold
                   boulders no bigger than the obstacle zone's
  construction     x 6.4-9, y 3-5 (2.6 x 2.0 m), with the berm target
  berm target      1.5 x 0.9 m (rule text; berm 1.3 x 0.7). The schematic's
                   own labels say 1.9 x 1.03 and 1.7 x 0.83 -- choose with
                   ``target='schematic'``
  support column   "central"; an obstacle to avoid
  markers          at most 4 (or 2 beacons + 3 markers), all within 60 cm of
                   height, never in the obstacle zone, on the floor, ceiling
                   or walls, or in the construction zone -- except one on
                   the wall attached to the starting zone

WHAT IS ASSUMED (the rules do not say; each is one constant here)
  wall height 0.6 m above the sand; the column 0.3 m square at the arena
  centre; crater depth 0.10-0.25 m (the bed is only 0.3 m deep) with a
  4 cm rim of thrown sand; boulder heights 0.15-0.40 m; at least 0.75 m
  between obstacles so a slalom exists; the team's markers (see
  default_markers).
"""
import argparse
import json
import math
import os
import shutil

import numpy as np

LENGTH, WIDTH = 9.0, 5.0
SAND_DEPTH = 0.30
WALL_HEIGHT = 0.60
WALL_THICKNESS = 0.05
GRID = 0.05                       # terrain mesh spacing, m
PASS_GAP = 0.75                   # m kept clear between obstacles


class Zone:
    """An axis-aligned rectangle of the arena."""

    def __init__(self, name, x0, x1, y0, y1):
        self.name, self.x0, self.x1, self.y0, self.y1 = name, x0, x1, y0, y1

    def contains(self, x, y, margin=0.0):
        return (self.x0 + margin <= x <= self.x1 - margin
                and self.y0 + margin <= y <= self.y1 - margin)

    def as_dict(self):
        return {'x0': self.x0, 'x1': self.x1, 'y0': self.y0, 'y1': self.y1}


START = Zone('start', 0.0, 2.0, 0.0, 2.0)
OBSTACLE = Zone('obstacle', 0.0, 5.0, 0.0, WIDTH)
EXCAVATION = Zone('excavation', 5.0, LENGTH, 0.0, WIDTH)
CONSTRUCTION = Zone('construction', 6.4, LENGTH, 3.0, WIDTH)
TARGET_CENTRE = (7.75, 4.25)      # read off the schematic
TARGETS = {'rules': {'target': (1.5, 0.9), 'berm': (1.3, 0.7)},
           'schematic': {'target': (1.9, 1.03), 'berm': (1.7, 0.83)}}
COLUMN = {'x': LENGTH / 2, 'y': WIDTH / 2, 'size': 0.30, 'height': 2.0}


def zone_at(x, y):
    """The zone a point is in, as the rules define them."""
    if not (0.0 <= x <= LENGTH and 0.0 <= y <= WIDTH):
        return 'outside'
    if CONSTRUCTION.contains(x, y):
        return 'construction'
    if START.contains(x, y):
        return 'start'
    return 'excavation' if x >= EXCAVATION.x0 else 'obstacle'


def default_markers():
    """The team's markers: a choice, not a rule. Two, both legal.

    0  a board in the excavation zone, 0.9 m past the obstacle zone, facing
       back towards the start: what the seek drives to (travel automation
       ends when any part of the rover crosses x = 5).
    1  on the wall attached to the starting zone (the one wall marker the
       rules allow), facing into the arena: a fix for localisation.
    """
    return [
        {'id': 0, 'kind': 'board', 'x': 5.9, 'y': 1.1, 'yaw': 0.0, 'z': 0.30},
        {'id': 1, 'kind': 'wall', 'x': 0.0, 'y': 1.0, 'yaw': math.pi,
         'z': 0.30},
    ]


def _clear(x, y, r, things, gap):
    return all(math.hypot(x - t['x'], y - t['y']) >= r + t['d'] / 2 + gap
               for t in things)


def generate(seed, rocks=None, craters=None, excavation_rocks=None,
             target='rules', markers=None):
    """A random arena as the judges would set it: the layout as a dict."""
    rng = np.random.default_rng(seed)
    rocks = int(rocks if rocks is not None else rng.integers(3, 6))
    craters = int(craters if craters is not None else rng.integers(3, 5))
    excavation_rocks = int(excavation_rocks if excavation_rocks is not None
                           else rng.integers(0, 3))
    markers = markers if markers is not None else default_markers()
    column = dict(COLUMN, d=COLUMN['size'] * math.sqrt(2))
    keep_out = [column] + [dict(m, d=0.6) for m in markers
                           if m['kind'] == 'board']
    placed = []

    def place(n, zone_ok, d_range, extra):
        out = []
        for _ in range(4000):
            if len(out) == n:
                break
            # rounded first, so the layout file is exactly what was checked
            d = round(float(rng.uniform(*d_range)), 3)
            x = round(float(rng.uniform(0.3 + d / 2, LENGTH - 0.3 - d / 2)), 3)
            y = round(float(rng.uniform(0.3 + d / 2, WIDTH - 0.3 - d / 2)), 3)
            if not zone_ok(x, y, d) or not _clear(x, y, d / 2,
                                                  placed + keep_out, PASS_GAP):
                continue
            item = dict(x=x, y=y, d=d, **extra(rng))
            out.append(item)
            placed.append(item)
        return out

    def in_obstacle_zone(x, y, d):
        return (x + d / 2 <= OBSTACLE.x1 - 0.05
                and not (x - d / 2 < START.x1 + 0.35
                         and y - d / 2 < START.y1 + 0.35))

    def in_excavation_zone(x, y, d):
        return (x - d / 2 >= EXCAVATION.x0 + 0.05
                and not (x + d / 2 > CONSTRUCTION.x0 - 0.3
                         and y + d / 2 > CONSTRUCTION.y0 - 0.3))

    layout = {'seed': seed, 'length': LENGTH, 'width': WIDTH}
    # A crowded field can leave no room for the last crater; draw again until
    # every count is met (the rules' minimum is three of each).
    for _ in range(100):
        placed.clear()
        layout['rocks'] = place(
            rocks, in_obstacle_zone, (0.30, 0.40),
            lambda g: {'h': round(float(g.uniform(0.15, 0.40)), 3),
                       'zone': 'obstacle'})
        layout['craters'] = place(
            craters, in_obstacle_zone, (0.35, 0.50),
            lambda g: {'depth': round(float(g.uniform(0.10, 0.25)), 3)})
        if len(layout['rocks']) == rocks and len(layout['craters']) == craters:
            break
    else:
        raise RuntimeError(f'seed {seed}: no room for {rocks} rocks and '
                           f'{craters} craters')
    layout['rocks'] += place(
        excavation_rocks, in_excavation_zone, (0.20, 0.40),
        lambda g: {'h': round(float(g.uniform(0.10, 0.30)), 3),
                   'zone': 'excavation'})
    margin = 0.45                 # the rover's half-length fits inside
    layout['start'] = {
        'x': round(float(rng.uniform(START.x0 + margin, START.x1 - margin)), 3),
        'y': round(float(rng.uniform(START.y0 + margin, START.y1 - margin)), 3),
        'yaw': round(float(rng.uniform(-math.pi, math.pi)), 4)}
    sizes = TARGETS[target]
    layout['target'] = {'x': TARGET_CENTRE[0], 'y': TARGET_CENTRE[1],
                        'length': sizes['target'][0],
                        'width': sizes['target'][1],
                        'berm': list(sizes['berm']), 'source': target}
    layout['zones'] = {z.name: z.as_dict()
                       for z in (START, OBSTACLE, EXCAVATION, CONSTRUCTION)}
    layout['column'] = dict(COLUMN)
    layout['markers'] = markers
    return layout


# ------------------------------------------------------------------ meshes
def terrain(layout, grid=GRID):
    """The sand surface: flat, with every crater dug in and its rim thrown up.

    Returns (vertices, uvs, normals, faces) for an OBJ.
    """
    nx = int(round(LENGTH / grid)) + 1
    ny = int(round(WIDTH / grid)) + 1
    xs = np.linspace(0.0, LENGTH, nx)
    ys = np.linspace(0.0, WIDTH, ny)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    z = np.zeros_like(gx)
    for c in layout['craters']:
        radius = c['d'] / 2
        r = np.hypot(gx - c['x'], gy - c['y'])
        bowl = -c['depth'] * np.clip(1.0 - (r / radius) ** 2, 0.0, None)
        rim = 0.04 * np.exp(-((r - radius * 1.1) / (0.25 * radius)) ** 2)
        z += bowl + np.where(r > radius * 0.8, rim, 0.0)
    vertices = np.stack([gx, gy, z], axis=-1).reshape(-1, 3)
    uvs = np.stack([gx / 0.5, gy / 0.5], axis=-1).reshape(-1, 2)
    dzdx = np.gradient(z, grid, axis=0)
    dzdy = np.gradient(z, grid, axis=1)
    normals = np.stack([-dzdx, -dzdy, np.ones_like(z)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')
    a = (i * ny + j).ravel()
    b = ((i + 1) * ny + j).ravel()
    c = ((i + 1) * ny + j + 1).ravel()
    d = (i * ny + j + 1).ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return vertices, uvs, normals, faces


def write_obj(path, vertices, uvs, normals, faces, material, texture):
    base = os.path.splitext(os.path.basename(path))[0]
    with open(path, 'w') as out:
        out.write(f'# generated by zane_gazebo.arena\nmtllib {base}.mtl\n')
        out.write(''.join(f'v {x:.4f} {y:.4f} {z:.4f}\n' for x, y, z in vertices))
        out.write(''.join(f'vt {u:.4f} {v:.4f}\n' for u, v in uvs))
        out.write(''.join(f'vn {x:.4f} {y:.4f} {z:.4f}\n' for x, y, z in normals))
        out.write(f'usemtl {material}\n')
        f = faces + 1
        out.write(''.join(f'f {p}/{p}/{p} {q}/{q}/{q} {r}/{r}/{r}\n'
                          for p, q, r in f))
    with open(os.path.join(os.path.dirname(path), f'{base}.mtl'), 'w') as out:
        out.write(f'newmtl {material}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\n'
                  f'map_Kd {texture}\n')


# ------------------------------------------------------------------- world
def _fmt(*values):
    return ' '.join(f'{v:.6g}' for v in values)


def _box(name, pose, size, colour, collide=True, flags=None):
    vis_flags = (f'<visibility_flags>{flags}</visibility_flags>'
                 if flags is not None else '')
    collision = (f'<collision name="{name}"><pose>{_fmt(*pose)}</pose>'
                 f'<geometry><box><size>{_fmt(*size)}</size></box></geometry>'
                 f'</collision>' if collide else '')
    return (f'{collision}<visual name="{name}"><pose>{_fmt(*pose)}</pose>'
            f'<geometry><box><size>{_fmt(*size)}</size></box></geometry>'
            f'<material><diffuse>{colour}</diffuse><ambient>{colour}</ambient>'
            f'</material>{vis_flags}</visual>')


def _strip(name, x0, y0, x1, y1, colour, width=0.03):
    """A painted line on the sand, for the eye only (no collision, unseen
    by the rover's sensors -- the real arena has no lines either)."""
    length = math.hypot(x1 - x0, y1 - y0)
    yaw = math.atan2(y1 - y0, x1 - x0)
    pose = ((x0 + x1) / 2, (y0 + y1) / 2, 0.003, 0, 0, yaw)
    return _box(name, pose, (length, width, 0.002), colour, collide=False,
                flags=4)


def _outline(name, x0, x1, y0, y1, colour):
    return ''.join([
        _strip(f'{name}_s', x0, y0, x1, y0, colour),
        _strip(f'{name}_n', x0, y1, x1, y1, colour),
        _strip(f'{name}_w', x0, y0, x0, y1, colour),
        _strip(f'{name}_e', x1, y0, x1, y1, colour)])


def world_sdf(layout, terrain_uri, board_models, glass_walls=False,
              ground_mu=0.9):
    """The arena world, with the rover at the drawn start pose."""
    wall_flags = 4 if glass_walls else None
    walls = []
    h = WALL_HEIGHT + SAND_DEPTH
    zc = (WALL_HEIGHT - SAND_DEPTH) / 2
    t = WALL_THICKNESS
    for name, pose, size in (
            ('wall_south', (LENGTH / 2, -t / 2, zc), (LENGTH + 2 * t, t, h)),
            ('wall_north', (LENGTH / 2, WIDTH + t / 2, zc), (LENGTH + 2 * t, t, h)),
            ('wall_west', (-t / 2, WIDTH / 2, zc), (t, WIDTH, h)),
            ('wall_east', (LENGTH + t / 2, WIDTH / 2, zc), (t, WIDTH, h))):
        walls.append(_box(name, pose + (0, 0, 0), size, '0.55 0.57 0.6 1',
                          flags=wall_flags))
    col = layout['column']
    column = _box('column', (col['x'], col['y'], col['height'] / 2, 0, 0, 0),
                  (col['size'], col['size'], col['height']), '0.35 0.36 0.4 1')
    rocks = []
    for k, r in enumerate(layout['rocks']):
        radii = _fmt(r['d'] / 2, r['d'] / 2 * 0.85, r['h'] / 2 + 0.03)
        pose = _fmt(r['x'], r['y'], r['h'] / 2 - 0.03, 0, 0, 0.7 * k)
        rocks.append(
            f'<collision name="rock_{k}"><pose>{pose}</pose><geometry><ellipsoid>'
            f'<radii>{radii}</radii></ellipsoid></geometry></collision>'
            f'<visual name="rock_{k}"><pose>{pose}</pose><geometry><ellipsoid>'
            f'<radii>{radii}</radii></ellipsoid></geometry><material>'
            f'<diffuse>0.42 0.4 0.37 1</diffuse><ambient>0.42 0.4 0.37 1</ambient>'
            f'</material></visual>')
    z = layout['zones']
    tg = layout['target']
    lines = ''.join([
        _outline('start', **{k: z['start'][k] for k in ('x0', 'x1', 'y0', 'y1')},
                 colour='0.2 0.8 0.2 1'),
        _strip('excavation_line', 5.0, 0.0, 5.0, WIDTH, '0.15 0.15 0.15 1'),
        _outline('construction', **{k: z['construction'][k]
                                    for k in ('x0', 'x1', 'y0', 'y1')},
                 colour='0.15 0.15 0.15 1'),
        _outline('target', tg['x'] - tg['length'] / 2, tg['x'] + tg['length'] / 2,
                 tg['y'] - tg['width'] / 2, tg['y'] + tg['width'] / 2,
                 colour='0.9 0.2 0.2 1')])
    markers = []
    for m in layout['markers']:
        markers.append(f"""
    <include>
      <uri>model://{board_models[m['id']]}{'_page' if m['kind'] == 'wall' else ''}</uri>
      <name>marker_{m['id']}</name>
      <pose>{_fmt(m['x'], m['y'], 0, 0, 0, m['yaw'])}</pose>
    </include>""")
    s = layout['start']
    return f"""<?xml version="1.0"?>
<!-- Generated by zane_gazebo.arena (seed {layout['seed']}): the 2026 Caterpillar
     Autonomy Challenge arena. Layout in the matching .json. -->
<sdf version="1.9">
  <world name="cac2026_arena">
    <physics name="1ms" type="dart">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <gravity>0 0 -9.81</gravity>
    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.7 0.75 0.8 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>
    <light type="directional" name="hall">
      <cast_shadows>false</cast_shadows>
      <pose>4.5 2.5 8 0 0 0</pose>
      <diffuse>0.85 0.85 0.82 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>-0.2 0.25 -0.95</direction>
    </light>
    <model name="sand">
      <static>true</static>
      <link name="sand">
        <collision name="surface">
          <geometry><mesh><uri>{terrain_uri}</uri></mesh></geometry>
          <surface><friction><ode><mu>{ground_mu}</mu><mu2>{ground_mu}</mu2></ode></friction></surface>
        </collision>
        <visual name="surface">
          <geometry><mesh><uri>{terrain_uri}</uri></mesh></geometry>
        </visual>
        <!-- the bin under the sand, so nothing falls forever off the edge -->
        <collision name="bin_floor"><pose>{_fmt(LENGTH / 2, WIDTH / 2, -SAND_DEPTH - 0.025)} 0 0 0</pose>
          <geometry><box><size>{_fmt(LENGTH, WIDTH, 0.05)}</size></box></geometry></collision>
      </link>
    </model>
    <model name="arena">
      <static>true</static>
      <link name="frame">{''.join(walls)}{column}{''.join(rocks)}{lines}
      </link>
    </model>{''.join(markers)}
    <include>
      <uri>model://zane_rover</uri>
      <name>zane_rover</name>
      <pose>{_fmt(s['x'], s['y'], 0.01, 0, 0, s['yaw'])}</pose>
    </include>
  </world>
</sdf>
"""


def marker_models(models_dir, ids, png_writer, page_obj_writer, board_sdf):
    """A board model and a bare page model for each marker id."""
    names = {}
    for marker_id in ids:
        name = f'aruco_board_id{marker_id}'
        for suffix, with_board in (('', True), ('_page', False)):
            folder = os.path.join(models_dir, name + suffix, 'meshes')
            os.makedirs(folder, exist_ok=True)
            # Every file name carries the model's name: Gazebo caches
            # textures and meshes by name, so when every model used
            # 'marker.png' the first pattern loaded was drawn on all of them
            # (the start-wall marker, id 1, rendered as id 0 and the seek
            # drove to it; arena seed 57039).
            texture = f'marker_{name + suffix}.png'
            mesh = f'page_{name + suffix}.obj'
            png_writer(os.path.join(folder, texture), marker_id)
            page_obj_writer(os.path.join(folder, mesh), texture)
            with open(os.path.join(models_dir, name + suffix, 'model.sdf'),
                      'w') as out:
                out.write(board_sdf(name + suffix, with_board, mesh=mesh,
                                    texture=texture))
            with open(os.path.join(models_dir, name + suffix, 'model.config'),
                      'w') as out:
                out.write(f'<?xml version="1.0"?><model><name>{name + suffix}'
                          f'</name><version>1.0</version><sdf version="1.9">'
                          f'model.sdf</sdf></model>\n')
        names[marker_id] = name
    return names


def _marker_png(path, marker_id, px_per_mm=5, page=(0.210, 0.297), side=0.180):
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    s = int(side * 1000 * px_per_mm)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, s)
    else:
        marker = cv2.aruco.drawMarker(dictionary, marker_id, s)
    w, h = int(page[0] * 1000 * px_per_mm), int(page[1] * 1000 * px_per_mm)
    sheet = np.full((h, w), 255, dtype=np.uint8)
    sheet[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s] = marker
    cv2.imwrite(path, sheet)


def _page_obj(path, texture, page=(0.210, 0.297)):
    w, h = page[0] / 2, page[1] / 2
    stem = os.path.splitext(os.path.basename(path))[0]     # unique per model
    with open(path, 'w') as out:
        out.write(f'mtllib {stem}.mtl\n'
                  f'v 0 {w} {-h}\nv 0 {-w} {-h}\nv 0 {-w} {h}\nv 0 {w} {h}\n'
                  'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn -1 0 0\n'
                  f'usemtl {stem}\nf 1/1/1 2/2/1 3/3/1 4/4/1\n')
    with open(os.path.join(os.path.dirname(path), stem + '.mtl'), 'w') as out:
        out.write(f'newmtl {stem}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {texture}\n')


def _board_sdf(name, with_board, width=0.31, height=0.45, thickness=0.03,
               marker_z=0.30, mesh='page.obj', texture='marker.png'):
    """Origin on the floor at the middle of the face; the face looks along
    -x. A bare page (no board) is taped to a wall: its origin is the wall."""
    board = ''
    if with_board:
        pose = _fmt(thickness / 2, 0, height / 2, 0, 0, 0)
        size = _fmt(thickness, width, height)
        board = (f'<collision name="board"><pose>{pose}</pose><geometry><box>'
                 f'<size>{size}</size></box></geometry></collision>'
                 f'<visual name="board"><pose>{pose}</pose><geometry><box>'
                 f'<size>{size}</size></box></geometry><material>'
                 f'<diffuse>0.62 0.5 0.36 1</diffuse><ambient>0.62 0.5 0.36 1'
                 f'</ambient></material></visual>')
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="board">{board}
      <visual name="marker_page">
        <pose>{_fmt(-0.0008, 0, marker_z, 0, 0, 0)}</pose>
        <geometry><mesh><uri>model://{name}/meshes/{mesh}</uri></mesh></geometry>
        <material>
          <diffuse>1 1 1 1</diffuse><ambient>1 1 1 1</ambient><specular>0 0 0 1</specular>
          <pbr><metal><albedo_map>model://{name}/meshes/{texture}</albedo_map>
            <metalness>0</metalness><roughness>1</roughness></metal></pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def build(out_dir, seed, sand_texture, glass_walls=False, target='rules',
          rocks=None, craters=None):
    """Write the arena (world, layout, terrain and marker models) to out_dir.

    Returns (world_path, layout).
    """
    layout = generate(seed, rocks=rocks, craters=craters, target=target)
    models = os.path.join(out_dir, 'models')
    terrain_dir = os.path.join(models, 'cac2026_terrain', 'meshes')
    os.makedirs(terrain_dir, exist_ok=True)
    shutil.copyfile(sand_texture, os.path.join(terrain_dir, 'sand.jpg'))
    write_obj(os.path.join(terrain_dir, 'sand.obj'), *terrain(layout),
              material='sand', texture='sand.jpg')
    with open(os.path.join(models, 'cac2026_terrain', 'model.config'), 'w') as out:
        out.write('<?xml version="1.0"?><model><name>cac2026_terrain</name>'
                  '<version>1.0</version></model>\n')
    boards = marker_models(models, sorted({m['id'] for m in layout['markers']}),
                           _marker_png, _page_obj, _board_sdf)
    world = os.path.join(out_dir, 'cac2026_arena.sdf')
    with open(world, 'w') as out:
        out.write(world_sdf(layout, 'model://cac2026_terrain/meshes/sand.obj',
                            boards, glass_walls=glass_walls))
    with open(os.path.join(out_dir, 'cac2026_arena.json'), 'w') as out:
        json.dump(layout, out, indent=1)
    return world, layout


def course_json(layout, body):
    """The layout in the run monitor's course format (marker_course.json)."""
    board = next(m for m in layout['markers'] if m['id'] == 0)
    blocks = []
    for r in layout['rocks']:
        blocks.append({'kind': 'rock', 'x': r['x'], 'y': r['y'], 'yaw': 0.0,
                       'length': r['d'], 'depth': r['d'] * 0.85,
                       'height': r['h'], 'zone': r['zone']})
    col = layout['column']
    blocks.append({'kind': 'column', 'x': col['x'], 'y': col['y'], 'yaw': 0.0,
                   'length': col['size'], 'depth': col['size'],
                   'height': col['height']})
    return {'board': {'x': board['x'], 'y': board['y'], 'yaw': board['yaw'],
                      'width': 0.31, 'height': 0.45,
                      'marker': [board['x'], board['y']],
                      'marker_z': board['z']},
            'body': body, 'blocks': blocks, 'arena': layout}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--out', required=True)
    parser.add_argument('--texture', required=True)
    parser.add_argument('--glass-walls', action='store_true')
    parser.add_argument('--target', choices=sorted(TARGETS), default='rules')
    args = parser.parse_args(argv)
    world, layout = build(args.out, args.seed, args.texture,
                          glass_walls=args.glass_walls, target=args.target)
    print(f'{world}: {len(layout["rocks"])} rocks, {len(layout["craters"])} '
          f'craters, start {layout["start"]}')


if __name__ == '__main__':
    main()

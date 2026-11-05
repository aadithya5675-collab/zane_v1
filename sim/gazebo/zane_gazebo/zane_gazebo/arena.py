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
        # Dry sand holds no wall steeper than its angle of repose (~33 deg),
        # so a dug bowl is at most ~0.4 of its radius deep: 4-10 cm here.
        # (Until 2026-11-05: 10-25 cm, walls up to 63 deg and a 35 deg rim
        # the rover stalled against.) The same draw, so layouts are unchanged.
        layout['craters'] = place(
            craters, in_obstacle_zone, (0.35, 0.50),
            lambda g: {'depth_ratio': float(g.uniform(0.0, 1.0))})
        for c in layout['craters']:
            c['depth'] = round(c['d'] / 2 * (0.25 + 0.15 * c.pop('depth_ratio')), 3)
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
def terrain(layout, grid=GRID, relief=None):
    """The sand surface: tilled, with every crater dug in and its rim thrown up.

    Tilled sand is not flat: a few gentle swells (wavelength 0.4-1.5 m, about
    +-1 cm in all), drawn from the seed. Craters are smooth bowls with a low,
    wide rim. Returns (vertices, uvs, normals, faces) for an OBJ.
    """
    nx = int(round(LENGTH / grid)) + 1
    ny = int(round(WIDTH / grid)) + 1
    xs = np.linspace(0.0, LENGTH, nx)
    ys = np.linspace(0.0, WIDTH, ny)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    z = np.zeros_like(gx)
    if relief is None:
        # Off by default (ZANE_ARENA_RELIEF=1 to try it): with +-1 cm of tilled
        # relief the simulated rover could not pivot at all (seed 7: 4 cm in
        # 240 s; flat: arrived in 63 s) -- Gazebo's tyre cylinders against
        # uneven mesh facets, not what a real rover does on gentle swells.
        relief = os.environ.get('ZANE_ARENA_RELIEF', '0') == '1'
    if relief:
        rng = np.random.default_rng([int(layout.get('seed', 0)), 911])
        for _ in range(4):
            wave = rng.uniform(0.4, 1.5)
            heading = rng.uniform(0.0, math.pi)
            z += rng.uniform(0.002, 0.004) * np.sin(
                2 * math.pi / wave * (gx * math.cos(heading) + gy * math.sin(heading))
                + rng.uniform(0.0, 2 * math.pi))
    for c in layout['craters']:
        radius = c['d'] / 2
        r = np.hypot(gx - c['x'], gy - c['y'])
        # a cosine bowl (no kink at the edge) and a 1.5 cm rim, 0.35 R wide
        bowl = -c['depth'] * 0.5 * (1.0 + np.cos(math.pi * np.clip(r / radius, 0.0, 1.0)))
        rim = 0.015 * np.exp(-((r - radius * 1.15) / (0.35 * radius)) ** 2)
        z += bowl + rim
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



# ------------------------------------------------------------------- rocks
def _icosphere(subdivisions=3):
    """Unit icosphere: (vertices, faces)."""
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9),
             (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
             (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
             (8, 6, 7), (9, 8, 1)]
    verts = [np.array(v, float) / np.linalg.norm(v) for v in verts]
    for _ in range(subdivisions):
        cache, out = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = out
    return np.array(verts), np.array(faces)


def rock_mesh(rng, d, h, bury=0.03):
    """An irregular boulder d across and h above the sand, ``bury`` below.

    A noise-displaced icosphere, scaled so its widest extents are exactly
    the drawn size (d along x, 0.85 d along y) and its top exactly h up;
    flattened where it sits in the sand. Local frame: centre on the sand.
    Returns (vertices, uvs, normals, faces).
    """
    v, faces = _icosphere(3)
    radius = np.ones(len(v))
    for _ in range(7):                     # broad lumps
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        radius += rng.uniform(0.03, 0.09) * np.sin(
            rng.uniform(1.5, 3.5) * (v @ axis) * math.pi + rng.uniform(0, 2 * math.pi))
    for _ in range(12):                    # facets and chips
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        radius -= rng.uniform(0.0, 0.05) * np.clip(v @ axis - 0.75, 0.0, None) / 0.25
    v = v * radius[:, None]
    v[:, 2] = np.maximum(v[:, 2], -0.55 + 0.05 * v[:, 2])     # a flat-ish bottom
    lo, hi = v.min(axis=0), v.max(axis=0)
    centre = (lo + hi) / 2
    v = v - centre
    span = hi - lo
    v[:, 0] *= d / span[0]
    v[:, 1] *= 0.85 * d / span[1]
    v[:, 2] *= (h + bury) / span[2]
    v[:, 2] += h - v[:, 2].max()           # top exactly h above the sand
    n = np.zeros_like(v)
    tri = v[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(n, faces[:, k], face_n)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    uvs = np.column_stack((0.5 + np.arctan2(unit[:, 1], unit[:, 0]) / (2 * math.pi),
                           0.5 + np.arcsin(np.clip(unit[:, 2], -1, 1)) / math.pi))
    return v, uvs, n, faces


def rock_outline(vertices, x, y, yaw, band=(0.0, 0.13)):
    """The rock's footprint where a rover can meet it: the convex hull of the
    mesh between the sand and the deck's height, in the world frame."""
    keep = vertices[(vertices[:, 2] >= band[0]) & (vertices[:, 2] <= band[1])]
    c, s = math.cos(yaw), math.sin(yaw)
    pts = sorted({(round(x + c * px - s * py, 4), round(y + s * px + c * py, 4))
                  for px, py, _ in keep})

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return [list(p) for p in lower[:-1] + upper[:-1]]


def rock_texture(path, seed=0, size=512):
    """Granite-like albedo: value noise in a few octaves, grey with warm and
    dark grains."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size))
    for octave, weight in ((8, 0.5), (32, 0.25), (128, 0.15), (size, 0.10)):
        grid = rng.random((octave, octave))
        img += weight * cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (img.max() - img.min())
    grains = rng.random((size, size))
    base = 0.38 + 0.22 * img
    rgb = np.stack([base * 1.05, base * 1.0, base * 0.92], axis=-1)
    rgb[grains > 0.985] *= 0.45                            # dark grains
    rgb[grains < 0.012] = np.minimum(1.0, rgb[grains < 0.012] * 1.6)  # quartz
    cv2.imwrite(path, (np.clip(rgb[..., ::-1], 0, 1) * 255).astype(np.uint8))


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


def _collider():
    """DART's contact engine, from ZANE_ARENA_COLLIDER (bullet, ode, fcl,
    dart); unset: Gazebo's default."""
    name = os.environ.get('ZANE_ARENA_COLLIDER', '').strip()
    if not name:
        return ''
    return ('\n      <dart><collision_detector>' + name
            + '</collision_detector></dart>')


def _light():
    """The sun and the ambient light. Fixed, unless ZANE_ARENA_LIGHT=<int>:
    then drawn from that seed (dataset variety for the camera detector --
    docs/CAMERA_HAZARDS.md): sun 20-75 deg up from any side, dim to bright,
    warm to cool."""
    seed = os.environ.get('ZANE_ARENA_LIGHT', '').strip()
    if not seed:
        return {'ambient': '0.42 0.42 0.44 1', 'sun': '0.95 0.9 0.82 1',
                'direction': '-0.45 0.35 -0.82'}
    rng = np.random.default_rng(int(seed))
    up = math.radians(rng.uniform(20, 75))
    side = rng.uniform(-math.pi, math.pi)
    power = rng.uniform(0.55, 1.15)
    warm = rng.uniform(-0.08, 0.08)
    amb = rng.uniform(0.25, 0.55)
    return {'ambient': _fmt(amb, amb, min(1.0, amb * rng.uniform(0.95, 1.08)), 1),
            'sun': _fmt(min(1.0, power * (1 + warm)), min(1.0, power),
                        min(1.0, power * (1 - warm)), 1),
            'direction': _fmt(math.cos(up) * math.cos(side),
                              math.cos(up) * math.sin(side), -math.sin(up))}


def _shadows():
    """Sun shadows: on, unless ZANE_ARENA_SHADOWS=0. Off for headless
    batches (arena_batch.sh): the NVIDIA driver reset three times on
    2026-11-05 during shadowed runs through WSL's D3D12 layer, and after a
    reset WSL loses the GPU until Windows restarts. The LiDAR does not care."""
    return 'false' if os.environ.get('ZANE_ARENA_SHADOWS', '1') == '0' else 'true'


def _ground_geometry(terrain_uri):
    """The sand's collision: by default a flat plane under the visual mesh
    -- the floor calibration's own contact. On the terrain mesh
    (ZANE_ARENA_GROUND=mesh) Gazebo froze the rover mid-drive on flat sand,
    with any tyre shape or contact engine (seed 101: frozen 174 s; on the
    plane: arrived in 68 s). So craters look real and the judge counts
    crossing one, but they do not physically hold a wheel."""
    if os.environ.get('ZANE_ARENA_GROUND', 'plane') == 'plane':
        return (f'<plane><normal>0 0 1</normal>'
                f'<size>{_fmt(LENGTH, WIDTH)}</size></plane>')
    return f'<mesh><uri>{terrain_uri}</uri></mesh>'


def world_sdf(layout, terrain_uri, board_models, glass_walls=False,
              ground_mu=0.9):
    # ground_mu stays at the floor calibration's 0.9: 0.75 (a guess for sand)
    # stopped the rover pivoting at all. Sand needs its own fit from the sand
    # runs (docs/DIGITAL_TWIN.md, Phase 2b), not a guess.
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
        walls.append(_box(name, pose + (0, 0, 0), size, '0.74 0.62 0.47 1',
                          flags=wall_flags))          # plywood
    col = layout['column']
    column = _box('column', (col['x'], col['y'], col['height'] / 2, 0, 0, 0),
                  (col['size'], col['size'], col['height']), '0.6 0.6 0.58 1')
    rocks = []
    mesh_dir = terrain_uri.rsplit('/', 1)[0]
    for k, r in enumerate(layout['rocks']):
        pose = _fmt(r['x'], r['y'], 0, 0, 0, r.get('yaw', 0.7 * k))
        if 'mesh' in r:
            geometry = f'<mesh><uri>{mesh_dir}/{r["mesh"]}</uri></mesh>'
        else:                       # no mesh written (tests): the old shape
            radii = _fmt(r['d'] / 2, r['d'] / 2 * 0.85, r['h'] / 2 + 0.03)
            pose = _fmt(r['x'], r['y'], r['h'] / 2 - 0.03, 0, 0, 0.7 * k)
            geometry = f'<ellipsoid><radii>{radii}</radii></ellipsoid>'
        rocks.append(
            f'<collision name="rock_{k}"><pose>{pose}</pose><geometry>{geometry}'
            f'</geometry></collision>'
            f'<visual name="rock_{k}"><pose>{pose}</pose><geometry>{geometry}'
            f'</geometry>{"" if "mesh" in r else "<material><diffuse>0.42 0.4 0.37 1</diffuse></material>"}</visual>')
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
      <real_time_factor>1.0</real_time_factor>{_collider()}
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
      <ambient>{_light()['ambient']}</ambient>
      <background>0.62 0.72 0.85 1</background>
      <shadows>{_shadows()}</shadows>
      <grid>false</grid>
      <sky></sky>
    </scene>
    <!-- the sun, low enough for rocks and the rover to throw real shadows
         across the sand (and across the marker, as on a real field) -->
    <light type="directional" name="sun">
      <cast_shadows>{_shadows()}</cast_shadows>
      <pose>4.5 2.5 10 0 0 0</pose>
      <diffuse>{_light()['sun']}</diffuse>
      <specular>0.25 0.25 0.22 1</specular>
      <direction>{_light()['direction']}</direction>
    </light>
    <light type="directional" name="sky_fill">
      <cast_shadows>false</cast_shadows>
      <pose>4.5 2.5 10 0 0 0</pose>
      <diffuse>0.18 0.2 0.24 1</diffuse>
      <specular>0 0 0 1</specular>
      <direction>0.3 -0.5 -0.8</direction>
    </light>
    <model name="sand">
      <static>true</static>
      <link name="sand">
        <collision name="surface">
          <geometry>{_ground_geometry(terrain_uri)}</geometry>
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
    rock_texture(os.path.join(terrain_dir, 'rock.png'), seed)
    for k, r in enumerate(layout['rocks']):
        rng = np.random.default_rng([int(seed), 77, k])
        verts, uvs, normals, faces = rock_mesh(rng, r['d'], r['h'])
        r['yaw'] = round(float(rng.uniform(-math.pi, math.pi)), 4)
        r['mesh'] = f'rock_{k}.obj'
        write_obj(os.path.join(terrain_dir, r['mesh']), verts, uvs, normals, faces,
                  f'rock_{k}', 'rock.png')
        r['outline'] = rock_outline(verts, r['x'], r['y'], r['yaw'])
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
        block = {'kind': 'rock', 'x': r['x'], 'y': r['y'], 'yaw': 0.0,
                 'length': r['d'], 'depth': r['d'] * 0.85,
                 'height': r['h'], 'zone': r['zone']}
        if 'outline' in r:          # the true footprint, for the judge
            block['outline'] = r['outline']
        blocks.append(block)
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

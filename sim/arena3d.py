"""The 3D arena: the competition sandbox, the rover with its bucket, and sand
that can be dug, carried and dumped.

This is the second-generation world. The first (world.py) remains the one the
stage-1 autonomy stack and its tests are built on; this one is built for the
full excavate-carry-dump cycle and for looking like the real thing.

WHAT IS IN IT

  Arena      9 x 5 m of tilled sand 30 cm deep, zones exactly as the rules'
             diagram: start 2 x 2 m top-left, construction 2 x 1.5 m
             bottom-left with the 1.25 x 0.9 m berm target, obstacle zone
             5.5 m, excavation zone 1.5 m. Glass walls on an aluminium frame
             (solid to the rover, invisible to the LiDAR), in a concrete hall.
  Sand       a deformable heightfield (terrain.py): tyres leave ruts, the
             bucket cuts it, slopes avalanche to the angle of repose. Loose
             sand is dumped in heaps across the excavation zone.
  Rocks      procedural boulders (rocks.py), 30-40 cm across and of varying
             height in the obstacle zone, smaller ones in the excavation
             zone. A NEW RANDOM FIELD EVERY TIME unless a seed is given.
  Rover      the prototype from its STEP (prepare_rover.py): chassis, four
             driven wheels (two ESC channels, each driving one side), and the
             bucket on its 60 kg-cm servo. FORWARD IS THE BUCKET END; the
             webcam sits over the bucket and faces the same way.
  Grains     sand the bucket has cut becomes real rigid grains in the bucket;
             grains that land are merged back into the heightfield. Volume is
             conserved through the whole cycle, so a berm can be measured.

GEOM GROUPS (what each sensor can see)
  0 sand   1 glass walls and frame   2 rocks   3 rover   4 grains, markers
  5 bucket collision (invisible; ray queries for digging)
The LiDAR sees 0 and 2; cameras see everything that is drawn.

COLLISION BITS
  sand 1   rover 1   bucket 2   grains 3   rocks, glass 3
so the bucket does not collide with the sand (it cuts it instead -- see
``_dig``), and everything else collides with everything.
"""
import json
import math
import os
import time

import cv2
import mujoco
import numpy as np

import terrain as T
from arena import LENGTH, WIDTH, Layout, default_markers
from rocks import KINDS, rock_mesh, rock_obj, rock_texture
from world import _aruco_png, _fmt, _marker_quad

HERE = os.path.dirname(os.path.abspath(__file__))
ROVER_DIR = os.path.join(HERE, 'assets', 'rover_v2')
TEX_DIR = os.path.join(HERE, 'assets', 'textures')

WALL_TOP = 0.60                 # glass height above the mean sand surface
#: Grains are 20 mm across: coarse for sand, but the finest that keeps a full
#: bucket in real time. At 7 mm a full bucket is ~300 grains and runs at 1/3
#: real time even with the CG solver (1/50 with Newton); at 10 mm it is ~100.
GRAIN_RADIUS = 0.010
GRAIN_POOL = 200
PACKING = 0.60                  # random loose packing of the grains
QUARTZ = 2650.0                 # kg/m^3, so a packed grain bed is ~1600
SERVO_TORQUE = 5.88             # N m, 60 kg-cm
SERVO_SPEED = 5.5               # rad/s, ~0.19 s per 60 deg under load
MOTOR_TORQUE = 1.5              # N m per wheel (a guess until measured)
TOP_SPEED = 0.35                # m/s ground speed the ESC can ask for
TRACK = 0.415
SAND_EVERY = 5                  # physics steps per sand update (100 Hz)
CUT_RESISTANCE = 3000.0         # Pa: loose dry sand against a thin blade

#: Mass budget (kg). The CAD carries no masses; these are estimates for a Pi
#: 5, a 6S pack, four OG555 gearmotors, the deck and the bucket servo.
MASS = dict(chassis=4.9, wheel=0.18, bucket=0.22)


def load_rover():
    """Everything prepare_rover.py measured off the STEP."""
    with open(os.path.join(ROVER_DIR, 'rover.json')) as handle:
        return json.load(handle)


# ============================================================== textures
def _noise(rng, h, w, cells, octaves=4, persistence=0.55):
    """Fractal value noise, zero mean, roughly unit amplitude."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        gh = max(2, int(h / cells) + 2)
        gw = max(2, int(w / cells) + 2)
        lattice = rng.standard_normal((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(lattice, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= persistence
        cells = max(1.0, cells / 2.2)
    return out / total


def sand_texture(layout, markings=True, px_per_m=512):
    """The arena floor's albedo, RGB uint8, rows from +y (north) to -y.

    Dry quartz sand at the scale a camera 13 cm off the ground sees it: tone
    drifting over metres, blotches over decimetres, per-pixel grain, dark
    lithic grains and the odd pebble. With ``markings`` the zone boundaries,
    the berm target and the corner reference are sprayed on, broken up by
    the sand the way paint on sand is. Cached on disk: it takes a few seconds
    to make and never changes.
    """
    os.makedirs(TEX_DIR, exist_ok=True)
    path = os.path.join(TEX_DIR, f'sand_v2_{"marked" if markings else "plain"}'
                                 f'_{layout.berm.x_min:.3f}_{layout.berm.y_min:.3f}.npy')
    if os.path.exists(path):
        return np.load(path)
    rng = np.random.default_rng(20260924)
    w, h = int(LENGTH * px_per_m), int(WIDTH * px_per_m)
    base = np.array([0.79, 0.69, 0.52], np.float32)
    tone = (0.055 * _noise(rng, h, w, 900, 3) + 0.035 * _noise(rng, h, w, 120, 3))
    hue = 0.03 * _noise(rng, h, w, 700, 2)
    img = np.empty((h, w, 3), np.float32)
    img[..., 0] = base[0] * (1 + tone + hue)
    img[..., 1] = base[1] * (1 + tone)
    img[..., 2] = base[2] * (1 + tone - hue)
    grain = rng.standard_normal((h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.7) * 0.10
    img *= (1 + grain)[..., None]
    speck = rng.random((h, w), dtype=np.float32)
    img[speck < 0.012] *= np.array([0.55, 0.52, 0.50], np.float32)
    img[speck > 0.994] *= np.array([1.18, 1.16, 1.12], np.float32)
    # pebbles: a few thousand grey-brown blobs, 2-8 mm
    for _ in range(4000):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(1, 4))
        g = float(rng.uniform(0.45, 0.8))
        col = (float(base[0] * g), float(base[1] * g * 0.98), float(base[2] * g * 0.95))
        cv2.circle(img, (x, y), r, col, -1, cv2.LINE_AA)
    if markings:
        _spray_markings(img, layout, px_per_m, rng)
    img = np.clip(img, 0.0, 1.0)
    out = (img * 255 + 0.5).astype(np.uint8)
    np.save(path, out)
    return out


def _spray_markings(img, layout, ppm, rng):
    """Zone lines as on the rules' diagram, sprayed on the sand."""
    h, w = img.shape[:2]
    overlay = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    lw = max(2, int(0.022 * ppm))

    def px(x, y):
        return int(round(x * ppm)), int(round((WIDTH - y) * ppm))

    def line(p, q, colour, dashed=False):
        (x0, y0), (x1, y1) = p, q
        length = math.hypot(x1 - x0, y1 - y0)
        pieces = [(0.0, 1.0)]
        if dashed:
            dash, gap = 0.16, 0.10
            pieces, s = [], 0.0
            while s < length:
                pieces.append((s / length, min(s + dash, length) / length))
                s += dash + gap
        for a, b in pieces:
            pa = px(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a)
            pb = px(x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)
            cv2.line(overlay, pa, pb, colour, lw, cv2.LINE_AA)
            cv2.line(alpha, pa, pb, 1.0, lw, cv2.LINE_AA)

    dark = (0.30, 0.28, 0.26)
    s, c, e = layout.start, layout.construction, layout.excavation
    line((s.x_max, s.y_min), (s.x_max, s.y_max), dark, dashed=True)
    line((s.x_min, s.y_min), (s.x_max, s.y_min), dark, dashed=True)
    line((c.x_min, c.y_max), (c.x_max, c.y_max), dark, dashed=True)
    line((c.x_max, c.y_min), (c.x_max, c.y_max), dark, dashed=True)
    line((e.x_min, 0.0), (e.x_min, WIDTH), dark, dashed=True)
    # berm target (red) and the berm itself (green stadium) with its centre
    b = layout.berm
    red, green = (0.72, 0.10, 0.08), (0.12, 0.50, 0.18)
    for p, q in (((b.x_min, b.y_min), (b.x_max, b.y_min)),
                 ((b.x_max, b.y_min), (b.x_max, b.y_max)),
                 ((b.x_max, b.y_max), (b.x_min, b.y_max)),
                 ((b.x_min, b.y_max), (b.x_min, b.y_min))):
        line(p, q, red)
    bx, by = b.centre
    half_l, half_w = 0.46, 0.30
    straight = half_l - half_w
    for sgn in (-1, 1):
        line((bx - straight, by + sgn * half_w), (bx + straight, by + sgn * half_w), green)
    for cx0, a0 in ((bx + straight, -90), (bx - straight, 90)):
        cv2.ellipse(overlay, px(cx0, by), (int(half_w * ppm),) * 2, 0, a0, a0 + 180,
                    green, lw, cv2.LINE_AA)
        cv2.ellipse(alpha, px(cx0, by), (int(half_w * ppm),) * 2, 0, a0, a0 + 180,
                    1.0, lw, cv2.LINE_AA)
    k = 0.05
    cv2.circle(overlay, px(bx, by), int(k * ppm), green, lw // 2, cv2.LINE_AA)
    cv2.circle(alpha, px(bx, by), int(k * ppm), 1.0, lw // 2, cv2.LINE_AA)
    for dx, dy in ((1, 1), (1, -1)):
        line((bx - dx * k * 0.7, by - dy * k * 0.7), (bx + dx * k * 0.7, by + dy * k * 0.7), green)
    # reference mark in the starting zone's corner (the origin of X and Y)
    rx, ry, rr = 0.10, WIDTH - 0.10, 0.07
    cv2.circle(overlay, px(rx, ry), int(rr * ppm), green, lw, cv2.LINE_AA)
    cv2.circle(alpha, px(rx, ry), int(rr * ppm), 1.0, lw, cv2.LINE_AA)
    line((rx - rr * 0.6, ry - rr * 0.6), (rx + rr * 0.6, ry + rr * 0.6), green)
    line((rx - rr * 0.6, ry + rr * 0.6), (rx + rr * 0.6, ry - rr * 0.6), green)
    # paint on sand is patchy
    patchy = np.clip(0.62 + 0.25 * _noise(rng, h, w, 6, 3), 0.25, 0.85)
    a = (alpha * patchy)[..., None]
    img[:] = img * (1 - a) + overlay * a


def _tileable(rng, size, cells_list, amps):
    """Seamless noise tile (for the hall floor and the timber)."""
    out = np.zeros((size, size), np.float32)
    for cells, amp in zip(cells_list, amps):
        lattice = rng.standard_normal((cells, cells)).astype(np.float32)
        big = cv2.resize(np.tile(lattice, (3, 3)), (3 * size, 3 * size),
                         interpolation=cv2.INTER_CUBIC)
        out += amp * big[size:2 * size, size:2 * size]
    return out


def _png(rgb01):
    rgb = (np.clip(rgb01, 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def concrete_png(size=1024):
    """Polished hall concrete, one 4 m tile with a saw-cut joint on two edges."""
    rng = np.random.default_rng(11)
    n = _tileable(rng, size, (4, 16, 64, 256), (0.05, 0.035, 0.025, 0.02))
    img = np.empty((size, size, 3), np.float32)
    img[..., 0] = 0.56 * (1 + n)
    img[..., 1] = 0.56 * (1 + n)
    img[..., 2] = 0.54 * (1 + n)
    specks = rng.random((size, size)) < 0.004
    img[specks] *= 0.75
    img[:3, :] *= 0.6
    img[:, :3] *= 0.6
    return _png(img)


def timber_png(width=1024, height=128):
    """Planed pine for the sandbox's skirting boards."""
    rng = np.random.default_rng(12)
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]
    wobble = _noise(rng, height, width, 40, 2) * 0.02
    rings = np.sin((y + wobble + 0.02 * np.sin(x * 9)) * 70) * 0.5 + 0.5
    img = np.empty((height, width, 3), np.float32)
    shade = 0.9 + 0.1 * rings + 0.04 * _noise(rng, height, width, 8, 3)
    img[..., 0] = 0.74 * shade
    img[..., 1] = 0.56 * shade
    img[..., 2] = 0.36 * shade
    return _png(img)


# ============================================================== rocks
class Rock:
    """One boulder: where it is, how big, and the mesh that shapes it."""

    def __init__(self, x, y, diameter, height, bury, kind, zone, mesh):
        """Record a placed boulder."""
        self.x, self.y = float(x), float(y)
        self.diameter, self.height, self.bury = float(diameter), float(height), float(bury)
        self.kind, self.zone, self.mesh = kind, zone, mesh

    @property
    def radius(self):
        """Footprint radius."""
        return self.diameter / 2.0

    def __repr__(self):
        return (f'Rock({self.zone} ({self.x:.2f}, {self.y:.2f}) d={self.diameter:.2f} '
                f'h={self.height:.2f} {self.kind})')


def scatter_rocks(rng, layout, piles=(), keep_clear=()):
    """A rules-conformant random rock field.

    Obstacle zone: 4-8 boulders 30-40 cm across ("at least 3", and judges
    use more), standing 12-32 cm proud -- some below the LiDAR's 15 cm scan
    plane, because the rules say "varying heights". Excavation zone: 2-3
    smaller rocks. The unzoned strip between the start and construction
    zones gets one half the time, as in the diagram. None in the starting or
    construction zones.
    """
    rocks = []
    keep = list(keep_clear) + [(px, py, pr * 0.55) for px, py, pr, _ in piles]

    def fits(x, y, r, gap):
        if any(math.hypot(k.x - x, k.y - y) < k.radius + r + gap for k in rocks):
            return False
        return all(math.hypot(cx - x, cy - y) > cr + r for cx, cy, cr in keep)

    def place(zone_name, x_range, y_range, d_range, h_range, gap):
        for _ in range(2000):
            d = float(rng.uniform(*d_range))
            x = float(rng.uniform(x_range[0] + d / 2, x_range[1] - d / 2))
            y = float(rng.uniform(y_range[0] + d / 2, y_range[1] - d / 2))
            if fits(x, y, d / 2, gap):
                height = float(rng.uniform(*h_range))
                bury = float(rng.uniform(0.04, 0.07))
                kind = str(rng.choice(list(KINDS), p=[0.5, 0.3, 0.2]))
                mesh = rock_mesh(rng, d, height, bury)
                rocks.append(Rock(x, y, d, height, bury, kind, zone_name, mesh))
                return True
        return False

    o, e = layout.obstacle, layout.excavation
    for _ in range(int(rng.integers(4, 9))):
        place('obstacle', (o.x_min + 0.05, o.x_max - 0.05), (0.08, WIDTH - 0.08),
              (0.30, 0.40), (0.12, 0.32), 0.35)
    for _ in range(int(rng.integers(2, 4))):
        place('excavation', (e.x_min + 0.1, e.x_max - 0.08), (0.1, WIDTH - 0.1),
              (0.20, 0.32), (0.10, 0.22), 0.25)
    if rng.random() < 0.5:
        place('unzoned', (0.15, 1.85), (layout.construction.y_max + 0.1,
                                         layout.start.y_min - 0.1),
              (0.28, 0.36), (0.12, 0.25), 0.3)
    return rocks


# ============================================================== MJCF
def _box(name, centre, half, group, rgba='0 0 0 0', extra=''):
    colour = f' rgba="{rgba}"' if rgba else ''
    half = [max(float(v), 0.0015) for v in half]   # CAD sheets have no thickness
    return (f'<geom name="{name}" type="box" pos="{_fmt(centre)}" size="{_fmt(half)}" '
            f'group="{group}"{colour} {extra}/>')


def bucket_collision(r):
    """Boxes and prisms that stand in for the scoop, in the bucket frame."""
    y_lo, y_hi = r['bucket_y_range']
    half_y = (y_hi - y_lo) / 2
    yc = (y_hi + y_lo) / 2
    r_in, r_out = r['bucket_shell_inner'], r['bucket_shell_outer']
    r_mid = (r_in + r_out) / 2
    half_t = max((r_out - r_in) / 2, 0.0016)
    a0, a1 = math.radians(r['bucket_shell_from_deg']), math.radians(r['bucket_shell_to_deg'])
    n = 18
    step = (a1 - a0) / n                 # signed: the shell may run either way
    geoms = []
    common = 'group="5" rgba="0 0 0 0" contype="2" conaffinity="2" friction="0.6 0.005 0.0001"'
    for k in range(n):
        a = a0 + (k + 0.5) * step
        centre = (r_mid * math.cos(a), yc, r_mid * math.sin(a))
        half = (r_mid * math.sin(abs(step) / 2) * 1.18, half_y, half_t)
        beta = -(a + math.pi / 2)
        geoms.append(f'<geom name="bk_shell{k}" type="box" pos="{_fmt(centre)}" '
                     f'size="{_fmt(half)}" euler="0 {beta:.5f} 0" {common}/>')
    skin = r['bucket_lip_skin'] + [r['bucket_lip_tip']]
    # start the flare where the drum ends so there is no gap between them
    start = (r_mid * math.cos(a0), r_mid * math.sin(a0))
    pts = [start] + [tuple(p) for p in skin[1:]]
    for k, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        dx, dz = q[0] - p[0], q[1] - p[1]
        length = math.hypot(dx, dz)
        if length < 1e-3:
            continue
        alpha = math.atan2(dz, dx)
        nx, nz = -math.sin(alpha), math.cos(alpha)
        if nz < 0:
            nx, nz = -nx, -nz
        centre = ((p[0] + q[0]) / 2 + nx * 0.0015, yc, (p[1] + q[1]) / 2 + nz * 0.0015)
        geoms.append(f'<geom name="bk_lip{k}" type="box" pos="{_fmt(centre)}" '
                     f'size="{length / 2 + 0.001:.5f} {half_y:.5f} 0.0015" '
                     f'euler="0 {-alpha:.5f} 0" {common}/>')
    for side in ('l', 'r'):
        geoms.append(f'<geom name="bk_plate_{side}" type="mesh" mesh="plate_{side}" {common}/>')
    return ''.join(geoms)


def rover_xml(r, start, sand_z):
    """The rover's body tree, placed at ``start`` = (x, y, yaw)."""
    sx, sy, syaw = start
    wheels = []
    for name, (cx, cy, cz) in sorted(r['wheel_centres'].items()):
        wheels.append(
            f'<body name="wheel_{name}" pos="{cx:.5f} {cy:.5f} {cz:.5f}">'
            f'<inertial pos="0 0 0" mass="{MASS["wheel"]}" diaginertia="3.2e-4 4.6e-4 3.2e-4"/>'
            # armature: the gearmotor's rotor inertia seen through its gearbox.
            # Without it a stiff speed loop on a light wheel chatters against
            # the sand (see world.py and the README's physics-bug notes).
            f'<joint name="{name}" type="hinge" axis="0 1 0" damping="0.01" armature="0.01"/>'
            f'<geom name="tyre_{name}" type="cylinder" zaxis="0 1 0" '
            f'size="{r["wheel_radius"]:.5f} {r["wheel_width"] / 2:.5f}" group="3" '
            f'rgba="0 0 0 0" condim="6" friction="0.55 0.02 0.0098" '
            f'solref="0.03 1" solimp="0.9 0.95 0.004"/>'
            f'<geom type="mesh" mesh="wheel_{name}" material="tyre" group="3" '
            f'contype="0" conaffinity="0"/>'
            f'</body>')

    col = []
    dc, dh = r['deck']
    dh = [dh[0], dh[1], max(dh[2], 0.003)]
    dc = [dc[0], dc[1], dc[2] - dh[2] + 0.0005]
    col.append(_box('col_deck', dc, dh, 3))
    for k, (c, h) in enumerate(r['motors']):
        col.append(_box(f'col_motor{k}', c, h, 3))
    for k, (c, h) in enumerate(r['mounts']):
        col.append(_box(f'col_mount{k}', c, h, 3))
    col.append(_box('col_servo', *r['servo'], 3))
    for k, (c, h) in enumerate(r['brackets']):
        col.append(_box(f'col_bracket{k}', c, h, 3))
    lc = r['lidar_centre']
    lh = (r['lidar_top'] - r['lidar_bottom']) / 2
    col.append(f'<geom name="col_lidar" type="cylinder" pos="{lc[0]:.4f} {lc[1]:.4f} '
               f'{r["lidar_bottom"] + lh:.4f}" size="{r["lidar_radius"]:.4f} {lh:.4f}" '
               f'group="3" rgba="0 0 0 0"/>')

    px, py, pz = r['bucket_pivot']
    scan_z = r['lidar_top'] - 0.025
    # The webcam: on a short mast at the deck's front edge, over the bucket,
    # pitched down so the bucket's rim is at the bottom of the frame. The CAD
    # has no camera part; this is where it is assumed to go.
    cam_x = r['deck'][0][0] + r['deck'][1][0] - 0.01
    cam_z, cam_pitch = 0.15, math.radians(8.0)
    return f"""
    <body name="rover" pos="{sx:.4f} {sy:.4f} {sand_z + 0.004:.4f}" euler="0 0 {syaw:.5f}">
      <freejoint name="rover"/>
      <inertial pos="0 0 0.085" mass="{MASS['chassis']}" diaginertia="0.075 0.060 0.120"/>
      <geom name="vis_frame" type="mesh" mesh="chassis_frame" material="deck" group="3" contype="0" conaffinity="0"/>
      <geom name="vis_motor" type="mesh" mesh="chassis_motor" material="motor" group="3" contype="0" conaffinity="0"/>
      <geom name="vis_mount" type="mesh" mesh="chassis_mount" material="mount" group="3" contype="0" conaffinity="0"/>
      <geom name="vis_servo" type="mesh" mesh="chassis_servo" material="servo" group="3" contype="0" conaffinity="0"/>
      <geom name="vis_lidar" type="mesh" mesh="chassis_lidar" material="lidar" group="3" contype="0" conaffinity="0"/>
      {''.join(col)}
      <site name="imu" pos="0 0 0.1" group="5"/>
      <site name="lidar" pos="{lc[0]:.4f} {lc[1]:.4f} {scan_z:.4f}" group="5"/>
      <camera name="front" pos="{cam_x:.4f} 0 {cam_z}" fovy="50"
              xyaxes="0 -1 0 {math.sin(cam_pitch):.5f} 0 {math.cos(cam_pitch):.5f}"/>
      <geom name="vis_camera" type="box" pos="{cam_x:.4f} 0 {cam_z}" size="0.012 0.03 0.012"
            material="servo" group="3" contype="0" conaffinity="0"/>
      <geom name="vis_mast" type="cylinder" pos="{cam_x:.4f} 0 {(cam_z + 0.096) / 2:.4f}"
            size="0.004 {(cam_z - 0.096) / 2 - 0.01:.4f}" material="alu" group="3"
            contype="0" conaffinity="0"/>
      <camera name="chase" pos="-1.25 0.55 0.75" xyaxes="-0.40 -0.92 0 0.45 -0.2 0.87" fovy="55"/>
      <camera name="bucket_side" pos="{px + 0.02:.4f} -0.55 0.16" xyaxes="1 0 0 0 0.2 0.98" fovy="40"/>
      {''.join(wheels)}
      <body name="bucket" pos="{px:.5f} {py:.5f} {pz:.5f}">
        <inertial pos="-0.004 0 -0.002" mass="{MASS['bucket']}" diaginertia="4.5e-4 3.0e-4 4.5e-4"/>
        <!-- axis -y: a positive angle lifts the lip (curl), negative tips it -->
        <joint name="bucket" type="hinge" axis="0 -1 0" range="-2.10 2.10" damping="0.08" armature="0.004"/>
        <geom name="vis_bucket" type="mesh" mesh="bucket" material="bucket" group="3" contype="0" conaffinity="0"/>
        {bucket_collision(r)}
        <site name="bucket_lip" pos="{r['bucket_lip_tip'][0]:.4f} 0 {r['bucket_lip_tip'][1]:.4f}" group="5"/>
      </body>
    </body>"""


def build_xml(layout, terrain, rocks, markers, start, grain_pool, grain_radius):
    """MJCF for one arena, and the in-memory assets it references."""
    r = load_rover()
    assets = {}
    for name in ('chassis_frame', 'chassis_motor', 'chassis_mount', 'chassis_servo',
                 'chassis_lidar', 'bucket', 'plate_l', 'plate_r',
                 'wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr'):
        with open(os.path.join(ROVER_DIR, f'{name}.stl'), 'rb') as handle:
            assets[f'{name}.stl'] = handle.read()
    assets['concrete.png'] = concrete_png()
    assets['timber.png'] = timber_png()
    rng_tex = np.random.default_rng(99)
    for kind in KINDS:
        assets[f'rock_{kind}.png'] = rock_texture(rng_tex, kind)

    rock_assets, rock_geoms = [], []
    for k, rock in enumerate(rocks):
        assets[f'rock{k}.obj'] = rock_obj(rock.mesh)
        rock_assets.append(f'<mesh name="rock{k}" file="rock{k}.obj"/>')
        z = terrain.height_at(rock.x, rock.y)
        shade = 0.85 + 0.3 * ((k * 0.618) % 1.0)
        rock_geoms.append(
            f'<geom name="rock{k}" type="mesh" mesh="rock{k}" material="rock_{rock.kind}" '
            f'pos="{rock.x:.4f} {rock.y:.4f} {z:.4f}" group="2" contype="3" conaffinity="3" '
            f'rgba="{shade:.3f} {shade:.3f} {shade:.3f} 1" friction="0.7 0.01 0.001"/>')

    marker_assets, marker_geoms = [], []
    for m in markers:
        png, quiet = _aruco_png(m.id)
        assets[f'aruco{m.id}.png'] = png
        verts, uv, faces = _marker_quad(m, quiet)
        marker_assets.append(
            f'<texture name="tex_aruco{m.id}" type="2d" file="aruco{m.id}.png"/>'
            f'<material name="mat_aruco{m.id}" texture="tex_aruco{m.id}" specular="0.1"/>'
            f'<mesh name="aruco{m.id}" inertia="shell" '
            f'vertex="{_fmt(np.ravel(verts))}" texcoord="{_fmt(np.ravel(uv))}" '
            f'face="{" ".join(" ".join(str(i) for i in f) for f in faces)}"/>')
        marker_geoms.append(
            f'<geom name="aruco{m.id}" type="mesh" mesh="aruco{m.id}" '
            f'material="mat_aruco{m.id}" group="4" contype="0" conaffinity="0"/>')

    # ---- sandbox: glass on an aluminium frame, timber skirting, hall floor
    floor_z = T.Z_FLOOR
    glass_h = (WALL_TOP - floor_z) / 2
    glass_z = floor_z + glass_h
    gt = 0.006
    walls = [('wall_south', LENGTH / 2, -gt, LENGTH / 2 + 2 * gt, gt),
             ('wall_north', LENGTH / 2, WIDTH + gt, LENGTH / 2 + 2 * gt, gt),
             ('wall_west', -gt, WIDTH / 2, gt, WIDTH / 2),
             ('wall_east', LENGTH + gt, WIDTH / 2, gt, WIDTH / 2)]
    glass = ''.join(
        f'<geom name="{n}" type="box" pos="{x:.4f} {y:.4f} {glass_z:.4f}" '
        f'size="{hx:.4f} {hy:.4f} {glass_h:.4f}" group="1" material="glass" '
        f'contype="3" conaffinity="3"/>' for n, x, y, hx, hy in walls)
    frame = []
    post, rail = 0.02, 0.02
    outer = 2 * gt + post                       # post centre, outside the glass
    top = WALL_TOP + rail
    deco = 'contype="0" conaffinity="0"'
    posts = []
    for x in np.linspace(0, LENGTH, 7):
        posts += [(x, -outer), (x, WIDTH + outer)]
    for y in np.linspace(0, WIDTH, 4)[1:-1]:
        posts += [(-outer, y), (LENGTH + outer, y)]
    for k, (x, y) in enumerate(posts):
        frame.append(_box(f'post{k}', (x, y, (floor_z + top) / 2),
                          (post, post, (top - floor_z) / 2), 1, rgba=None,
                          extra=f'material="alu" {deco}'))
    # top rails, and timber skirting boards hiding the sand bed's edge
    skirt_h = (0.05 - floor_z) / 2
    sk = outer + post + 0.012
    sides = ((LENGTH / 2, -outer, LENGTH / 2 + outer, post, -sk, 0),
             (LENGTH / 2, WIDTH + outer, LENGTH / 2 + outer, post, WIDTH + sk, 0),
             (-outer, WIDTH / 2, post, WIDTH / 2 + outer, -sk, 1),
             (LENGTH + outer, WIDTH / 2, post, WIDTH / 2 + outer, LENGTH + sk, 1))
    for k, (x, y, hx, hy, skirt, vertical) in enumerate(sides):
        frame.append(_box(f'rail{k}', (x, y, WALL_TOP + rail / 2), (hx, hy, rail / 2), 1,
                          rgba=None, extra=f'material="alu" {deco}'))
        if vertical:
            centre, half = (skirt, y, floor_z + skirt_h), (0.012, hy + 0.04, skirt_h)
        else:
            centre, half = (x, skirt, floor_z + skirt_h), (hx + 0.04, 0.012, skirt_h)
        frame.append(_box(f'skirt{k}', centre, half, 1, rgba=None,
                          extra=f'material="timber" {deco}'))

    # ---- grains: a pool of rigid spheres parked out of sight until needed
    grng = np.random.default_rng(5)
    grains = []
    for k in range(grain_pool):
        g = 0.82 + 0.18 * grng.random()
        col = f'{0.80 * g:.3f} {0.69 * g:.3f} {0.51 * g:.3f} 1'
        gx = 1.0 + (k % 40) * 0.2
        gy = 1.0 + (k // 40) * 0.2
        grains.append(
            f'<body name="grain{k}" pos="{gx:.3f} {gy:.3f} {floor_z - 1.0:.3f}" gravcomp="1">'
            f'<freejoint/><geom name="grain{k}" type="sphere" size="{grain_radius}" '
            f'density="{QUARTZ}" group="4" rgba="{col}" contype="0" conaffinity="0" '
            f'friction="0.75 0.005 0.0005" solref="0.004 1" condim="3"/></body>')

    rows, cols = terrain.h.shape
    tex_h, tex_w = sand_texture(layout).shape[:2]
    # Each wheel has its own speed loop, as each gearmotor on a shared ESC
    # channel settles on its own torque-speed curve. (One actuator on a tendon
    # over both wheels would be an open differential: on uneven sand the
    # unloaded wheel spins and the rover does not move.) With the gear set to
    # the wheel radius, the command is a surface speed in m/s and
    # r^2 kv = 8 N m per rad/s of speed error.
    kv = 8.0 / r['wheel_radius'] ** 2
    fmax = MOTOR_TORQUE / r['wheel_radius']
    sand_z = terrain.height_at(start[0], start[1])
    xml = f"""
<mujoco model="zane_arena_3d">
  <compiler angle="radian" autolimits="true"/>
  <!-- CG, not Newton: a bucketful of grains is one big contact island, and
       Newton's factorisation of it is ~17x slower. The cone stays elliptic
       so skid-steer grip does not depend on heading (see world.py). -->
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="1"
          solver="CG" iterations="30" ls_iterations="12"/>
  <size memory="400M"/>
  <statistic center="{LENGTH / 2} {WIDTH / 2} 0" extent="8"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="45" azimuth="-128" elevation="-28"/>
    <quality shadowsize="8192" offsamples="8" numslices="40" numstacks="24"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.16 0.16 0.16" specular="0.02 0.02 0.02"/>
    <map znear="0.002" zfar="60" shadowclip="0.75" shadowscale="0.45" haze="0.35" fogstart="4" fogend="10"/>
    <rgba haze="0.82 0.86 0.92 1" fog="0.82 0.86 0.92 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.56 0.66 0.80"
             rgb2="0.93 0.93 0.94" width="512" height="3072"/>
    <texture name="sand" type="2d" builtin="flat" rgb1="0.8 0.7 0.5" width="{tex_w}" height="{tex_h}"/>
    <material name="sand" texture="sand" texrepeat="1 1" specular="0.08" shininess="0.05"/>
    <texture name="concrete" type="2d" file="concrete.png"/>
    <material name="concrete" texture="concrete" texrepeat="10 10" specular="0.25" shininess="0.4" reflectance="0.04"/>
    <texture name="timber" type="2d" file="timber.png"/>
    <material name="timber" texture="timber" texrepeat="4 1" specular="0.12" shininess="0.2"/>
    <material name="glass" rgba="0.82 0.92 1.0 0.13" specular="0.9" shininess="0.95"/>
    <material name="alu" rgba="0.74 0.76 0.79 1" specular="0.7" shininess="0.55"/>
    <material name="deck" rgba="0.86 0.87 0.88 1" specular="0.35" shininess="0.35"/>
    <material name="motor" rgba="0.90 0.43 0.08 1" specular="0.45" shininess="0.45"/>
    <material name="mount" rgba="0.22 0.23 0.25 1" specular="0.3" shininess="0.3"/>
    <material name="servo" rgba="0.08 0.09 0.11 1" specular="0.35" shininess="0.35"/>
    <material name="lidar" rgba="0.06 0.06 0.07 1" specular="0.55" shininess="0.6"/>
    <material name="bucket" rgba="0.93 0.55 0.10 1" specular="0.3" shininess="0.3"/>
    <material name="tyre" rgba="0.10 0.10 0.10 1" specular="0.12" shininess="0.1"/>
    {''.join(f'<texture name="rock_{k}" type="2d" file="rock_{k}.png"/>'
             f'<material name="rock_{k}" texture="rock_{k}" specular="0.12" shininess="0.15"/>'
             for k in KINDS)}
    <hfield name="sand" nrow="{rows}" ncol="{cols}"
            size="{LENGTH / 2} {WIDTH / 2} {T.Z_TOP - T.Z_FLOOR:.4f} 0.02"/>
    <mesh name="chassis_frame" file="chassis_frame.stl"/>
    <mesh name="chassis_motor" file="chassis_motor.stl"/>
    <mesh name="chassis_mount" file="chassis_mount.stl"/>
    <mesh name="chassis_servo" file="chassis_servo.stl"/>
    <mesh name="chassis_lidar" file="chassis_lidar.stl"/>
    <mesh name="bucket" file="bucket.stl"/>
    <mesh name="plate_l" file="plate_l.stl"/>
    <mesh name="plate_r" file="plate_r.stl"/>
    {''.join(f'<mesh name="wheel_{n}" file="wheel_{n}.stl"/>' for n in ('fl', 'fr', 'rl', 'rr'))}
    {''.join(rock_assets)}
    {''.join(marker_assets)}
  </asset>
  <worldbody>
    <light name="key" directional="true" pos="1 -5 9" dir="0.28 0.50 -0.82"
           diffuse="0.80 0.78 0.72" specular="0.25 0.25 0.23" castshadow="true"/>
    <light name="fill" directional="true" pos="8 9 6" dir="-0.40 -0.45 -0.80"
           diffuse="0.20 0.23 0.28" specular="0 0 0" castshadow="false"/>
    <light name="bounce" directional="true" pos="4.5 2.5 -2" dir="0 0 1"
           diffuse="0.07 0.06 0.05" specular="0 0 0" castshadow="false"/>
    <geom name="hall_floor" type="plane" pos="{LENGTH / 2} {WIDTH / 2} {floor_z}" size="30 30 0.1"
          material="concrete" group="1" contype="0" conaffinity="0"/>
    <geom name="floor" type="hfield" hfield="sand" pos="{LENGTH / 2} {WIDTH / 2} {floor_z}"
          material="sand" group="0" contype="1" conaffinity="1" condim="3"
          friction="0.55 0.02 0.0098" solref="0.03 1" solimp="0.9 0.95 0.004"/>
    {glass}
    {''.join(frame)}
    {''.join(rock_geoms)}
    {''.join(marker_geoms)}
    <camera name="overview" pos="{LENGTH / 2} -3.2 7.2" xyaxes="1 0 0 0 0.91 0.41" fovy="52"/>
    <camera name="corner" pos="-1.9 -1.6 2.4" xyaxes="0.62 -0.78 0 0.36 0.29 0.89" fovy="55"/>
    <camera name="excavation" pos="6.2 0.3 1.5" xyaxes="0.55 -0.83 0 0.44 0.29 0.85" fovy="60"/>
    {rover_xml(r, start, sand_z)}
    {''.join(grains)}
  </worldbody>
  <actuator>
    {''.join(f'<velocity name="m_{n}" joint="{n}" gear="{r["wheel_radius"]:.5f}" kv="{kv:.1f}" '
             f'ctrlrange="{-TOP_SPEED} {TOP_SPEED}" forcerange="{-fmax:.2f} {fmax:.2f}"/>'
             for n in ('fl', 'rl', 'fr', 'rr'))}
    <position name="bucket" joint="bucket" kp="25" kv="0.9" ctrlrange="-2.1 2.1"
              forcerange="{-SERVO_TORQUE} {SERVO_TORQUE}"/>
  </actuator>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <jointpos name="bucket_angle" joint="bucket"/>
  </sensor>
</mujoco>"""
    return xml, assets


# ============================================================== the world
class Arena3D:
    """One arena: model, data, deformable sand, grains, and the rover's controls.

    ``seed=None`` draws a fresh seed from the clock, so every launch is a new
    rock field and new sand; the seed is kept in ``self.seed`` so any run can
    be reproduced.
    """

    def __init__(self, seed=None, start=None, markings=True, grain_pool=GRAIN_POOL,
                 grain_radius=GRAIN_RADIUS, piles=None):
        """Lay the sand, scatter the rocks, build and settle the world."""
        self.seed = int(time.time() * 1000) % (2 ** 31) if seed is None else int(seed)
        rng = np.random.default_rng(self.seed)
        self.layout = Layout()
        heights = T.tilled_bed(rng)
        add, self.piles = T.dumped_piles(rng, self.layout.excavation, count=piles)
        self.terrain = T.SandTerrain(heights + add)
        self.start = start or (1.0, 4.0, 0.0)
        clear = [(self.start[0], self.start[1], 0.5)]
        self.rocks = scatter_rocks(rng, self.layout, self.piles, clear)
        self.markers = default_markers()
        self.rover_geometry = load_rover()
        self.grain_radius = float(grain_radius)
        self.grain_volume = 4.0 / 3.0 * math.pi * self.grain_radius ** 3 / PACKING

        xml, assets = build_xml(self.layout, self.terrain, self.rocks, self.markers,
                                self.start, grain_pool, self.grain_radius)
        self.xml = xml
        self.model = m = mujoco.MjModel.from_xml_string(xml, assets)
        self.data = d = mujoco.MjData(m)
        self.hfield = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, 'sand')
        m.hfield_data[:] = self.terrain.data()
        tex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, 'sand')
        self.sand_texture_id = tex
        sand = sand_texture(self.layout, markings)
        adr, n = m.tex_adr[tex], m.tex_width[tex] * m.tex_height[tex] * m.tex_nchannel[tex]
        # Row 0 of a 2D texture maps to the hfield's +y edge, like the image.
        m.tex_data[adr:adr + n] = sand.reshape(-1)

        def gid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)

        def bid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

        self.floor = gid('floor')
        self.rover_body = bid('rover')
        self.bucket_body = bid('bucket')
        self.bucket_joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'bucket')
        self.bucket_qadr = m.jnt_qposadr[self.bucket_joint]
        self.act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
                    for i in range(m.nu)}
        self.wheel_names = ('fl', 'fr', 'rl', 'rr')
        self.wheel_bodies = [bid(f'wheel_{n}') for n in self.wheel_names]
        self.tyres = [gid(f'tyre_{n}') for n in self.wheel_names]
        self.rover_geoms = np.array([i for i in range(m.ngeom)
                                     if self._in_rover(m.geom_bodyid[i])])
        self.bucket_geoms = np.array([i for i in range(m.ngeom)
                                      if m.geom_bodyid[i] == self.bucket_body
                                      and m.geom_group[i] == 5])
        self.rock_geoms = {gid(f'rock{k}'): k for k in range(len(self.rocks))}
        self.wall_geoms = {gid(n) for n in ('wall_south', 'wall_north', 'wall_west', 'wall_east')}
        self._rock_ids = np.array(list(self.rock_geoms), int)
        self._wall_ids = np.array(list(self.wall_geoms), int)

        # grains
        self.grain_bodies = np.array([bid(f'grain{k}') for k in range(grain_pool)])
        self.grain_geoms = np.array([gid(f'grain{k}') for k in range(grain_pool)])
        self.grain_qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.grain_bodies])
        self.grain_dadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.grain_bodies])
        self.grain_of_geom = np.full(m.ngeom, -1)
        self.grain_of_geom[self.grain_geoms] = np.arange(grain_pool)
        self.grain_active = np.zeros(grain_pool, bool)
        self.grain_still = np.zeros(grain_pool)
        self._park_all()
        self._slots = self._bucket_slots()
        r = self.rover_geometry
        low = [(np.array(c), np.maximum(np.array(h), 0.0015))
               for c, h in r['brackets'] + r['motors'] + r['mounts'] + [r['servo']]]
        self._plough_boxes = [(c, h) for c, h in low if c[2] - h[2] < 0.06]

        self._credit = 0.0               # carved volume not yet turned into grains
        self.dug = 0.0                   # m^3 the bucket has cut, lifetime
        self.spawned = 0                 # grains created, lifetime
        self.overflow = 0.0              # m^3 shoved ahead because it did not fit
        self._cut_force = np.zeros(3)
        self._cut_point = np.zeros(3)
        self._dirty_windows = []
        self._substep = 0
        self._bucket_target = 0.0
        self.bucket_command = 0.0
        self.touched_rocks = set()
        self.wall_hits = 0
        self._in_wall = False
        self.dumped_in_berm = 0.0
        self._settle()

    # ------------------------------------------------------------ helpers
    def _in_rover(self, body):
        m = self.model
        while body > 0:
            if body == self.rover_body:
                return True
            body = m.body_parentid[body]
        return False

    def _park_all(self):
        """Put every grain in the pool out of sight, weightless and ghostly."""
        m, d = self.model, self.data
        for k in range(len(self.grain_bodies)):
            self._park(k)
        mujoco.mj_forward(m, d)

    def _collide(self, ks, bits):
        """Set grains' collision bits. MuJoCo's broadphase also caches each
        body's OR of its geoms' bits at compile time, so both must change --
        set only the geom's and a grain parked at compile time never collides
        with anything again."""
        g, b = self.grain_geoms[ks], self.grain_bodies[ks]
        m = self.model
        m.geom_contype[g] = bits
        m.geom_conaffinity[g] = bits
        m.body_contype[b] = bits
        m.body_conaffinity[b] = bits

    def _park(self, k):
        m, d = self.model, self.data
        q = self.grain_qadr[k]
        d.qpos[q:q + 3] = (1.0 + (k % 40) * 0.2, 1.0 + (k // 40) * 0.2, T.Z_FLOOR - 1.0)
        d.qpos[q + 3:q + 7] = (1, 0, 0, 0)
        d.qvel[self.grain_dadr[k]:self.grain_dadr[k] + 6] = 0.0
        self._collide(k, 0)
        m.body_gravcomp[self.grain_bodies[k]] = 1.0
        self.grain_active[k] = False
        self.grain_still[k] = 0.0

    def _activate(self, k, pos, vel):
        m, d = self.model, self.data
        q = self.grain_qadr[k]
        d.qpos[q:q + 3] = pos
        d.qpos[q + 3:q + 7] = (1, 0, 0, 0)
        dv = self.grain_dadr[k]
        d.qvel[dv:dv + 3] = vel
        d.qvel[dv + 3:dv + 6] = 0.0
        self._collide(k, 3)
        m.body_gravcomp[self.grain_bodies[k]] = 0.0
        self.grain_active[k] = True
        self.grain_still[k] = 0.0

    def _grain_pos(self, ks):
        """Positions of grains ``ks`` from qpos, which (unlike xpos) is
        current even for a grain placed since the last physics step."""
        q = self.grain_qadr[ks]
        return self.data.qpos[q[:, None] + np.arange(3)]

    def _bucket_slots(self):
        """Where a new grain can appear inside the drum, in the bucket frame.

        A lattice filling the drum's inner cylinder. Grains are placed lowest
        first; whether they stay is up to gravity and the bucket's shape --
        a grain placed where the drum is open rolls out and rejoins the sand.
        """
        r = self.rover_geometry
        g = self.grain_radius
        pitch = 2.05 * g
        reach = r['bucket_shell_inner'] - g - 0.0008
        y_lo, y_hi = r['bucket_y_range']
        t = r['bucket_plate_thickness']
        ys = np.arange(y_lo + t + g + 0.0005, y_hi - t - g - 0.0005 + 1e-9, pitch)
        grid = np.arange(-reach, reach + 1e-9, pitch)
        slots = [(x, y, z) for x in grid for z in grid for y in ys
                 if math.hypot(x, z) <= reach]
        return np.array(slots)

    def _settle(self, seconds=0.6):
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        for _ in range(int(seconds / m.opt.timestep)):
            mujoco.mj_step(m, d)
        d.time = 0.0
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------ state
    @property
    def time(self):
        """Simulated seconds."""
        return float(self.data.time)

    def pose(self):
        """True (x, y, yaw) of the rover."""
        q = self.data.qpos
        w, x, y, z = q[3:7]
        return float(q[0]), float(q[1]), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def bucket_angle(self):
        """Bucket joint angle, rad: 0 as designed (lip at the sand),
        + curls it up to carry, - tips it to pour."""
        return float(self.data.qpos[self.bucket_qadr])

    def grains_in_bucket(self):
        """How many active grains are inside the drum right now."""
        if not self.grain_active.any():
            return 0
        return int(self._in_bucket(np.flatnonzero(self.grain_active)).sum())

    def bucket_load(self):
        """Sand in the bucket, (litres of loose sand, kg)."""
        n = self.grains_in_bucket()
        litres = n * self.grain_volume * 1000.0
        return litres, litres * T.BULK_DENSITY / 1000.0

    def berm_volume(self):
        """Loose sand added inside the berm target since the start, litres."""
        return self.terrain.volume_above_laid(self.layout.berm) * 1000.0

    # ------------------------------------------------------------ controls
    def drive(self, v, w):
        """Ground speed ``v`` m/s and turn rate ``w`` rad/s (skid-steer ideal)."""
        self.set_wheels(v - w * TRACK / 2, v + w * TRACK / 2)

    def set_wheels(self, left, right):
        """Surface speed demand per side, m/s (the two ESC channels)."""
        d = self.data
        left = float(np.clip(left, -TOP_SPEED, TOP_SPEED))
        right = float(np.clip(right, -TOP_SPEED, TOP_SPEED))
        for name, value in (('m_fl', left), ('m_rl', left), ('m_fr', right), ('m_rr', right)):
            d.ctrl[self.act[name]] = value

    def set_bucket(self, angle):
        """Servo target, rad. The servo slews there at its rated speed."""
        self.bucket_command = float(np.clip(angle, -2.1, 2.1))

    # ------------------------------------------------------------ stepping
    def step(self, n=1):
        """Advance ``n`` physics steps (2 ms each), sand included."""
        m, d = self.model, self.data
        dt = m.opt.timestep
        ia = self.act['bucket']
        for _ in range(n):
            # servo slew limit
            err = self.bucket_command - self._bucket_target
            self._bucket_target += float(np.clip(err, -SERVO_SPEED * dt, SERVO_SPEED * dt))
            d.ctrl[ia] = self._bucket_target
            # the cutting force from the last sand update, held between updates
            d.xfrc_applied[self.bucket_body, :3] = self._cut_force
            d.xfrc_applied[self.bucket_body, 3:] = np.cross(
                self._cut_point - d.xipos[self.bucket_body], self._cut_force)
            mujoco.mj_step(m, d)
            self._substep += 1
            if self._substep % SAND_EVERY == 0:
                self._sand(SAND_EVERY * dt)

    def advance(self, seconds):
        """Advance by ``seconds`` of simulated time."""
        self.step(max(1, int(round(seconds / self.model.opt.timestep))))

    # ------------------------------------------------------------ sand
    def _sand(self, dt):
        """One sand update: dig, press ruts, release and absorb grains, relax."""
        # The bucket cuts LAST: whatever else moved sand this update (slumping,
        # ploughing, grains landing) may have put some under the bucket, and
        # it must be cut into the drum before physics sees it. Sand
        # overlapping the drum for even one step crushes the grains in it
        # out through the shell.
        if self._substep % (SAND_EVERY * 4) == 0 and self._dirty_windows:
            for rows, cols in self._dirty_windows:
                self.terrain.relax(rows, cols)
            self._dirty_windows = []
        self._plough()
        self._ruts()
        self._grains(dt)
        self._contacts()
        self._dig(dt)
        self.terrain.flush(self.model.hfield_data)

    def _bucket_frame(self):
        d = self.data
        return d.xpos[self.bucket_body].copy(), d.xmat[self.bucket_body].reshape(3, 3).copy()

    def _bucket_floor(self, X, Y, z0, pos, rot):
        """Lowest point of the bucket above each (X, Y), or NaN if none.

        Exact for the shape the collision geoms approximate: a drum (a
        cylindrical shell about the shaft, open across its mouth) and the
        flared lip. A vertical ray from below each cell is intersected with
        both in the bucket's frame, vectorised over the cells.
        """
        r = self.rover_geometry
        p0 = (np.stack((X.ravel(), Y.ravel(), np.full(X.size, z0)), axis=1) - pos) @ rot
        u = rot[2]                                  # world +z in the bucket frame
        best = np.full(len(p0), np.inf)
        lo = min(r['bucket_shell_from_deg'], r['bucket_shell_to_deg'])
        span = abs(r['bucket_shell_from_deg'] - r['bucket_shell_to_deg'])
        a = u[0] ** 2 + u[2] ** 2
        b = 2.0 * (p0[:, 0] * u[0] + p0[:, 2] * u[2])
        c0 = p0[:, 0] ** 2 + p0[:, 2] ** 2

        def on_shell(t):
            qx, qz = p0[:, 0] + t * u[0], p0[:, 2] + t * u[2]
            ang = np.degrees(np.arctan2(qz, qx))
            return ((ang - lo) % 360.0) <= span

        if a > 1e-9:
            # entering the outer skin from below, or (through the open mouth)
            # meeting the inner skin from inside the drum
            for radius, root in ((r['bucket_shell_outer'], -1.0),
                                 (r['bucket_shell_inner'], 1.0)):
                disc = b * b - 4 * a * (c0 - radius * radius)
                ok = disc >= 0
                t = np.where(ok, (-b + root * np.sqrt(np.clip(disc, 0, None))) / (2 * a),
                             np.inf)
                ok &= on_shell(t)
                best = np.where(ok & (t < best), t, best)
        # the lip flare, as segments of its outer skin
        a0 = math.radians(r['bucket_shell_from_deg'])
        rm = 0.5 * (r['bucket_shell_inner'] + r['bucket_shell_outer'])
        pts = ([(rm * math.cos(a0), rm * math.sin(a0))]
               + [tuple(q) for q in r['bucket_lip_skin'][1:]]
               + [tuple(r['bucket_lip_tip'])])
        for (ax, az), (bx, bz) in zip(pts[:-1], pts[1:]):
            ex, ez = bx - ax, bz - az
            det = -u[0] * ez + u[2] * ex
            if abs(det) < 1e-9:
                continue
            rx, rz = ax - p0[:, 0], az - p0[:, 2]
            t = (-rx * ez + rz * ex) / det
            frac = (u[0] * rz - u[2] * rx) / det
            ok = (frac >= 0) & (frac <= 1) & (t < best)
            best = np.where(ok, t, best)
        # only where the ray is between the end plates
        y_lo, y_hi = r['bucket_y_range']
        ly = p0[:, 1] + np.where(np.isfinite(best), best, 0.0) * u[1]
        best = np.where((ly >= y_lo) & (ly <= y_hi), best, np.inf)
        return np.where(np.isfinite(best), z0 + best, np.nan).reshape(X.shape)

    def _dig(self, dt):
        """Cut the sand wherever the bucket's underside is below it.

        Sand above the bucket's lowest surface at each cell is cut. The volume
        becomes grains inside the drum while there is room, and is shoved
        ahead of the bucket once there is not. The cut resists the bucket's
        motion with CUT_RESISTANCE x the area it is cutting, the first-order
        Reece result for a blade in dry sand.
        """
        m, d = self.model, self.data
        pos, rot = self._bucket_frame()
        reach = 0.065
        rows, cols = self.terrain.window(pos[0] - reach, pos[0] + reach,
                                         pos[1] - reach, pos[1] + reach)
        h = self.terrain.h[rows, cols]
        if pos[2] - reach > h.max():
            self._cut_force *= 0.5
            return
        ys = np.arange(rows.start, rows.stop) * T.RES
        xs = np.arange(cols.start, cols.stop) * T.RES
        X, Y = np.meshgrid(xs, ys)
        z0 = min(float(h.min()), pos[2] - reach) - 0.01
        floor = self._bucket_floor(X, Y, z0, pos, rot)
        floor = np.where(floor < h, floor, np.nan)
        if not np.isfinite(floor).any():
            self._cut_force *= 0.5
            return
        hit = np.isfinite(floor)
        centre = np.array([X[hit].mean(), Y[hit].mean(), float(np.nanmean(floor))])
        volume = self.terrain.lower_to(rows, cols, floor)
        self._dirty_windows.append(self.terrain.window(xs[0], xs[-1], ys[0], ys[-1], pad=6))
        # velocity of the bucket where it is cutting
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.bucket_body, vel6, 0)
        v = vel6[3:] + np.cross(vel6[:3], centre - d.xipos[self.bucket_body])
        speed = float(np.linalg.norm(v))
        if speed > 1e-3:
            area = volume / (speed * dt)
            target = -v / speed * min(CUT_RESISTANCE * area, 60.0)
        else:
            target = np.zeros(3)
        self._cut_force = 0.6 * self._cut_force + 0.4 * target
        self._cut_point = centre
        self._credit += volume
        self.dug += volume
        self._spawn(pos, rot, v, centre)

    def _plough(self):
        """Low chassis parts push loose sand aside instead of riding on it.

        The bucket's side brackets clear the ground by only 35 mm, so driving
        into a heap they meet sand. Real loose sand gives way; a rigid
        heightfield would stop the rover dead. Sand above a low part's
        underside is moved just ahead of it (or beside it when it is not
        moving), where it slumps. Volume is conserved.
        """
        d = self.data
        pos = d.xpos[self.rover_body]
        rot = d.xmat[self.rover_body].reshape(3, 3)
        vel = d.qvel[0:3]
        omega = rot @ d.qvel[3:6]
        for c, half in self._plough_boxes:
            centre = pos + rot @ c
            corners = np.array([[sx * half[0], sy * half[1], -half[2]]
                                for sx in (-1, 1) for sy in (-1, 1)])
            bottom = float((pos + (c + corners) @ rot.T)[:, 2].min())
            ext = math.hypot(half[0], half[1]) + T.RES
            rows, cols = self.terrain.window(centre[0] - ext, centre[0] + ext,
                                             centre[1] - ext, centre[1] + ext)
            h = self.terrain.h[rows, cols]
            if h.max() <= bottom:
                continue
            ys = np.arange(rows.start, rows.stop)[:, None] * T.RES - centre[1]
            xs = np.arange(cols.start, cols.stop)[None, :] * T.RES - centre[0]
            lx = xs * rot[0, 0] + ys * rot[1, 0]
            ly = xs * rot[0, 1] + ys * rot[1, 1]
            # One cell of margin: the heightfield between cell centres is
            # triangles, and the cell just past an edge still reaches the part.
            inside = (np.abs(lx) <= half[0] + T.RES) & (np.abs(ly) <= half[1] + T.RES)
            floor = np.where(inside, bottom - 0.002, np.nan)
            volume = self.terrain.lower_to(rows, cols, floor)
            if volume <= 0.0:
                continue
            v = vel + np.cross(omega, centre - pos)
            speed = math.hypot(v[0], v[1])
            if speed > 0.02:
                push = np.array([v[0], v[1]]) / speed * (ext + 0.03)
            else:
                side = rot[:2, 1] * math.copysign(1.0, float(c[1]) or 1.0)
                push = side / (np.linalg.norm(side) + 1e-9) * (half[1] + 0.03)
            x, y = centre[0] + push[0], centre[1] + push[1]
            self.terrain.deposit(x, y, volume, spread=0.025)
            self._dirty_windows.append(self.terrain.window(
                min(x, centre[0]) - 0.08, max(x, centre[0]) + 0.08,
                min(y, centre[1]) - 0.08, max(y, centre[1]) + 0.08))

    def _spawn(self, pos, rot, vel, cut_centre):
        """Turn carved volume into grains in free slots, lowest first."""
        if self._credit < self.grain_volume:
            return
        d = self.data
        world = pos + self._slots @ rot.T
        active = np.flatnonzero(self.grain_active)
        if len(active):
            gpos = self._grain_pos(active)
            dist = np.linalg.norm(world[:, None, :] - gpos[None, :, :], axis=2).min(axis=1)
            free = dist > 1.9 * self.grain_radius
        else:
            free = np.ones(len(world), bool)
        # a slot buried in the sand is not free either
        heights = self.terrain.heights_at(world[:, 0], world[:, 1])
        free &= world[:, 2] - self.grain_radius > heights
        order = np.flatnonzero(free)[np.argsort(world[free, 2])]
        idle = np.flatnonzero(~self.grain_active)
        n = min(int(self._credit / self.grain_volume), len(order), len(idle))
        for k in range(n):
            self._activate(idle[k], world[order[k]], vel)
        self.spawned += n
        self._credit -= n * self.grain_volume
        if self._credit >= self.grain_volume:
            # Bucket full (or pool exhausted): the rest is shoved ahead of the
            # blade, where it piles up and slumps.
            # clear of the drum and lip (they reach ~0.09 m from the cut)
            speed = float(np.linalg.norm(vel[:2]))
            ahead = vel[:2] / speed * 0.10 if speed > 1e-3 else np.zeros(2)
            x, y = cut_centre[0] + ahead[0], cut_centre[1] + ahead[1]
            self.terrain.deposit(x, y, self._credit, spread=0.04)
            self.overflow += self._credit
            self._dirty_windows.append(self.terrain.window(x - 0.1, x + 0.1, y - 0.1, y + 0.1, pad=4))
            self._credit = 0.0

    def _in_bucket(self, ks, radius=0.06):
        """Which of grains ``ks`` are inside the drum's envelope."""
        pos, rot = self._bucket_frame()
        local = (self._grain_pos(ks) - pos) @ rot
        y_lo, y_hi = self.rover_geometry['bucket_y_range']
        return ((np.hypot(local[:, 0], local[:, 2]) < radius)
                & (local[:, 1] > y_lo - 0.005) & (local[:, 1] < y_hi + 0.005))

    def _grains(self, dt):
        """Absorb grains that have landed back into the heightfield."""
        if not self.grain_active.any():
            return
        m, d = self.model, self.data
        ks = np.flatnonzero(self.grain_active)
        pos = self._grain_pos(ks)
        vel = d.qvel[self.grain_dadr[ks][:, None] + np.arange(3)]
        speed = np.linalg.norm(vel, axis=1)
        inside = self._in_bucket(ks)
        # Inside the drum the shell is between a grain and the sand, so the
        # grain ignores the sand (collision bit 1) until it leaves the drum.
        # A safety net: the heightfield is never allowed to overlap the drum,
        # but a grain pinned against it by the servo would be crushed out.
        deep = self._in_bucket(ks, radius=self.rover_geometry['bucket_shell_outer']
                               + self.grain_radius)
        self._collide(ks, np.where(deep, 2, 3))
        # contacts with the sand
        on_sand = np.zeros(len(ks), bool)
        if d.ncon:
            pairs = d.contact.geom[:d.ncon]
            for a, b in ((0, 1), (1, 0)):
                sel = pairs[:, b] == self.floor
                grains = self.grain_of_geom[pairs[sel, a]]
                grains = grains[grains >= 0]
                if len(grains):
                    lookup = np.full(len(self.grain_bodies), -1)
                    lookup[ks] = np.arange(len(ks))
                    idx = lookup[grains]
                    on_sand[idx[idx >= 0]] = True
        still = speed < 0.05
        self.grain_still[ks] = np.where(still, self.grain_still[ks] + dt, 0.0)
        heights = self.terrain.heights_at(pos[:, 0], pos[:, 1])
        # Sand slumping into the trench the bucket cut raises the heightfield
        # over the bucket's own footprint; that says nothing about grains in
        # the drum, which the bucket, not the sand, is holding.
        buried = ~inside & (pos[:, 2] < heights - 0.01)
        lost = (pos[:, 0] < -0.05) | (pos[:, 0] > LENGTH + 0.05) \
            | (pos[:, 1] < -0.05) | (pos[:, 1] > WIDTH + 0.05) | (pos[:, 2] < T.Z_FLOOR)
        settle = ~inside & ((on_sand & (speed < 0.8)) | (self.grain_still[ks] > 0.3))
        for idx in np.flatnonzero(settle | buried | lost):
            k = ks[idx]
            x = float(np.clip(pos[idx, 0], 0.0, LENGTH))
            y = float(np.clip(pos[idx, 1], 0.0, WIDTH))
            self.terrain.deposit(x, y, self.grain_volume, spread=0.012)
            if self.layout.berm.contains(x, y):
                self.dumped_in_berm += self.grain_volume
            self._dirty_windows.append(self.terrain.window(x - 0.04, x + 0.04,
                                                           y - 0.04, y + 0.04, pad=3))
            self._park(k)

    def _ruts(self):
        """Loaded tyres press their footprint into the loose surface."""
        d = self.data
        loaded = set()
        if d.ncon:
            pairs = d.contact.geom[:d.ncon]
            for t in self.tyres:
                if ((pairs[:, 0] == t) & (pairs[:, 1] == self.floor)).any() or \
                        ((pairs[:, 1] == t) & (pairs[:, 0] == self.floor)).any():
                    loaded.add(t)
        radius = self.rover_geometry['wheel_radius']
        half_w = self.rover_geometry['wheel_width'] / 2
        for body, tyre in zip(self.wheel_bodies, self.tyres):
            if tyre not in loaded:
                continue
            c = d.xpos[body]
            axle = d.xmat[body].reshape(3, 3)[:, 1]
            fwd = np.cross(axle, (0.0, 0.0, 1.0))
            nf = np.linalg.norm(fwd[:2])
            if nf < 1e-6:
                continue
            fwd /= nf
            rows, cols = self.terrain.window(c[0] - radius, c[0] + radius,
                                             c[1] - radius, c[1] + radius)
            ys = np.arange(rows.start, rows.stop)[:, None] * T.RES
            xs = np.arange(cols.start, cols.stop)[None, :] * T.RES
            dx, dy = xs - c[0], ys - c[1]
            lat = dx * axle[0] + dy * axle[1]
            lon = dx * fwd[0] + dy * fwd[1]
            inside = (np.abs(lat) <= half_w) & (np.abs(lon) < radius * 0.6)
            under = c[2] - np.sqrt(np.clip(radius ** 2 - lon ** 2, 0.0, None))
            floor = np.where(inside, under, np.nan)
            self.terrain.compact(rows, cols, floor)

    def _contacts(self):
        """Penalty bookkeeping: rocks touched (-30 each), wall hits (-50)."""
        d = self.data
        if not d.ncon:
            self._in_wall = False
            return
        pairs = d.contact.geom[:d.ncon]
        rover = np.isin(pairs, self.rover_geoms)
        mixed = rover[:, 0] != rover[:, 1]
        other = np.where(rover[:, 0], pairs[:, 1], pairs[:, 0])[mixed]
        for g in other[np.isin(other, self._rock_ids)]:
            self.touched_rocks.add(self.rock_geoms[int(g)])
        wall_now = bool(np.isin(other, self._wall_ids).any())
        if wall_now and not self._in_wall:
            self.wall_hits += 1
        self._in_wall = wall_now

    # ------------------------------------------------------------ rendering
    def renderer(self, width=1280, height=720):
        """An offscreen renderer that shows every group (MuJoCo hides 3-5)."""
        return _Renderer(self, width, height)


class _Renderer:
    """Offscreen frames that keep the sand's shape and texture up to date."""

    def __init__(self, arena, width, height):
        """Create the GL context and upload the sand texture."""
        self.arena = arena
        self.r = mujoco.Renderer(arena.model, height=height, width=width)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 1
        self.option.geomgroup[5] = 0
        self.r._gl_context.make_current()
        mujoco.mjr_uploadTexture(arena.model, self.r._mjr_context, arena.sand_texture_id)

    def frame(self, camera):
        """RGB image from a named camera (or an MjvCamera)."""
        a = self.arena
        if a.terrain.dirty:
            self.r._gl_context.make_current()
            mujoco.mjr_uploadHField(a.model, self.r._mjr_context, a.hfield)
            a.terrain.dirty = False
        self.r.update_scene(a.data, camera=camera, scene_option=self.option)
        return self.r.render()

    def close(self):
        """Release the GL context."""
        self.r.close()

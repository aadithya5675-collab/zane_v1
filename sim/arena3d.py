"""The 3D arena: the competition sandbox, the rover with its bucket, and M-sand
that can be dug, carried and dumped.

This is the second-generation world. The first (world.py) remains the one the
stage-1 autonomy stack and its tests are built on; this one is built for the
full excavate-carry-dump cycle, with the rover's real parts in it.

WHAT IS IN IT

  Arena      9 x 5 m of tilled M-sand 30 cm deep, zones exactly as the rules'
             diagram: start 2 x 2 m top-left, construction 2 x 1.5 m
             bottom-left with the 1.25 x 0.9 m berm target, obstacle zone
             5.5 m, excavation zone 1.5 m. Glass walls on an aluminium frame
             (solid to the rover, invisible to the LiDAR), in a concrete hall.
  Sand       M-sand (msand.py). The bed is a deformable heightfield
             (terrain.py) that the bucket cuts, low chassis parts plough, and
             tyres rut; it avalanches to its 38 deg angle of repose. Loose sand
             is heaped across the excavation zone.
  Particles  sand the bucket cuts becomes thousands of 8 mm particles in a
             position-based solver of its own (granular.py), two-way coupled
             to the bucket: they ride in it, pour out of it, and load the
             servo with their real weight. Landed particles merge back into
             the heightfield. Volume is conserved through the whole cycle.
  Wheels     terramechanics, not a fixed friction: Bekker sinkage and
             compaction drag, Mohr-Coulomb shear with Janosi-Hanamoto slip
             (msand.wheel_state), updated from each tyre's load and slip.
  Drive      electrical (powertrain.py): PWM duty -> ESC -> OG555 500 RPM
             gearmotor with back-EMF -> wheel torque, all fed from a 3500 mAh
             LiPo whose voltage sags and whose watt-hours are counted.
  Bucket     the 60 kg-cm, 270 deg servo's own position loop, limited by its
             motor's torque-speed line, carrying the particles' load.
  Rocks      procedural boulders (rocks.py), 30-40 cm across and of varying
             height in the obstacle zone, smaller ones in the excavation
             zone. A NEW RANDOM FIELD EVERY TIME unless a seed is given.
  Rover      the prototype from its STEP (prepare_rover.py). FORWARD IS THE
             BUCKET END; the webcam sits over the bucket facing the same way.

GEOM GROUPS (what each sensor can see)
  0 sand   1 glass walls and frame   2 rocks   3 rover   4 particles, markers
  5 bucket collision (invisible)
The LiDAR sees 0 and 2; cameras see everything that is drawn.

COLLISION BITS
  sand 1   rover 1   bucket 2   rocks, glass 3
so the bucket does not collide with the sand (it cuts it instead -- see
``_dig``), and everything else collides with everything. Particles are not
MuJoCo bodies at all; they are drawn as one mesh of angular chips whose
vertices are rewritten every frame, which costs the physics nothing.

QUALITY
  'high'  the laptop: 8 mm particles, 4 k shadows, anti-aliasing
  'lite'  a Raspberry Pi 5 (4 GB): 11 mm particles, smaller textures and
          shadow maps, about a third of the memory
"""
import json
import math
import os
import time

import cv2
import mujoco
import numba
import numpy as np

import terrain as T
from arena import LENGTH, WIDTH, Layout, default_markers
from drive import duty_profile
from granular import Sand
from msand import MSAND, SOILS, cutting_force, wheel_state
from powertrain import (ELECTRONICS_W, PAYLOAD_TARGET_KG, Battery, DcMotor, Esc,
                        Servo)
from rocks import KINDS, rock_mesh, rock_obj, rock_texture
from world import _aruco_png, _fmt, _marker_quad

HERE = os.path.dirname(os.path.abspath(__file__))
ROVER_DIR = os.path.join(HERE, 'assets', 'rover_v2')
TEX_DIR = os.path.join(HERE, 'assets', 'textures')

QUALITY = {
    'high': dict(tex_ppm=512, shadow=8192, samples=8, grain_radius=0.004,
                 grain_pool=2600, threads=4),
    'lite': dict(tex_ppm=256, shadow=2048, samples=0, grain_radius=0.0055,
                 grain_pool=1100, threads=4),
}

WALL_TOP = 0.60                 # glass height above the mean sand surface
WHEEL_RADIUS = 0.0625           # the 125 mm wheel (Robocraze); lugs add ~3 mm
SAND_EVERY = 5                  # physics steps per heightfield update (100 Hz)
GRAIN_EVERY = 2                 # physics steps per particle step (250 Hz)
CARRY = math.radians(65.0)      # a bucket pose that holds its load
MAX_SINKAGE = 0.035             # no tyre sinks past half its radius here
ROOST = 0.05                    # share of a slipping tyre's sheared layer thrown clear
ROOST_MIN_SLIP = 0.15           # m/s of slip before the lugs throw sand at all
ROOST_RESERVE = 300             # particles kept free for the bucket

#: Mass budget (kg). The CAD carries no masses; these are itemised estimates:
#: Pi 5 + cooler 0.06, RPLIDAR A1 0.19, webcam 0.04, 6S 3500 mAh LiPo 0.56,
#: ESC 0.06, buck 0.03, wiring 0.12, four OG555 gearmotors 0.92, 60 kg servo
#: 0.18, deck and brackets 0.80 -> chassis 2.96; wheels 0.15 each; bucket 0.15.
#: About 3.7 kg in all. Weigh the rover and replace these.
MASS = dict(chassis=2.96, wheel=0.15, bucket=0.15)


def _merge_windows(windows, limit=40000):
    """The changed windows as few as possible: one box around them all when
    that box is small (they cluster round the rover), else as they are."""
    r0 = min(w[0].start for w in windows)
    r1 = max(w[0].stop for w in windows)
    c0 = min(w[1].start for w in windows)
    c1 = max(w[1].stop for w in windows)
    if (r1 - r0) * (c1 - c0) <= limit:
        return [(slice(r0, r1), slice(c0, c1))]
    return windows


def _cross(a, b):
    """3-vector cross product (numpy's is slow on one small vector)."""
    return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]))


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


def sand_texture(layout, markings=True, px_per_m=512, soil=MSAND):
    """The arena floor's albedo, RGB uint8, rows from +y (north) to -y.

    M-sand seen from a metre or so: tone drifting over metres and blotches
    over decimetres, and the minerals of the crushed rock as salt and pepper
    -- at 2 mm a pixel each pixel is a dozen grains of the 0.65 mm median, so
    a pixel is a mix of mineral colours, and the few grains near 4.75 mm show
    as specks of one. (Unreal adds the grains themselves close up, from
    unreal_link.grain_mosaic.) With ``markings`` the zone lines, the berm
    target and the corner reference are sprayed on. Cached on disk.
    """
    os.makedirs(TEX_DIR, exist_ok=True)
    path = os.path.join(TEX_DIR, f'msand_v2_{soil.rock}_{"marked" if markings else "plain"}'
                                 f'_{px_per_m}_{layout.berm.x_min:.3f}_{layout.berm.y_min:.3f}.npy')
    if os.path.exists(path):
        return np.load(path)
    rng = np.random.default_rng(20260925)
    w, h = int(LENGTH * px_per_m), int(WIDTH * px_per_m)
    base = np.array(soil.colour, np.float32)
    scale = px_per_m / 512.0
    tone = (0.05 * _noise(rng, h, w, 900 * scale, 3) + 0.035 * _noise(rng, h, w, 110 * scale, 3))
    warm = 0.025 * _noise(rng, h, w, 700 * scale, 2)
    img = np.empty((h, w, 3), np.float32)
    img[..., 0] = base[0] * (1 + tone + warm)
    img[..., 1] = base[1] * (1 + tone + 0.4 * warm)
    img[..., 2] = base[2] * (1 + tone - 0.5 * warm)
    # Salt and pepper: each pixel takes a mineral's colour in part -- more
    # where a coarse grain happens to fill it -- in bands, to spare memory.
    cols = np.array([c for c, _ in soil.minerals], np.float32)
    share = np.array([s for _, s in soil.minerals], np.float64)
    tint = cols / cols.mean(axis=0) / (share @ (cols / cols.mean(axis=0)))
    for r0 in range(0, h, 512):
        r1 = min(h, r0 + 512)
        pick = rng.choice(len(cols), size=(r1 - r0, w), p=share / share.sum())
        coarse = rng.random((r1 - r0, w), dtype=np.float32) ** 3
        mix = (0.25 + 0.6 * coarse)[..., None]
        img[r0:r1] *= 1.0 + mix * (tint[pick] - 1.0)
    grain = rng.standard_normal((h, w)).astype(np.float32)
    img *= (1 + cv2.GaussianBlur(grain, (0, 0), 0.6) * 0.06)[..., None]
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

    dark = (0.22, 0.21, 0.20)
    s, c, e = layout.start, layout.construction, layout.excavation
    line((s.x_max, s.y_min), (s.x_max, s.y_max), dark, dashed=True)
    line((s.x_min, s.y_min), (s.x_max, s.y_min), dark, dashed=True)
    line((c.x_min, c.y_max), (c.x_max, c.y_max), dark, dashed=True)
    line((c.x_max, c.y_min), (c.x_max, c.y_max), dark, dashed=True)
    line((e.x_min, 0.0), (e.x_min, WIDTH), dark, dashed=True)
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
        for target, value in ((overlay, green), (alpha, 1.0)):
            cv2.ellipse(target, px(cx0, by), (int(half_w * ppm),) * 2, 0, a0, a0 + 180,
                        value, lw, cv2.LINE_AA)
    k = 0.05
    for target, value in ((overlay, green), (alpha, 1.0)):
        cv2.circle(target, px(bx, by), int(k * ppm), value, max(1, lw // 2), cv2.LINE_AA)
    for dx, dy in ((1, 1), (1, -1)):
        line((bx - dx * k * 0.7, by - dy * k * 0.7), (bx + dx * k * 0.7, by + dy * k * 0.7), green)
    rx, ry, rr = 0.10, WIDTH - 0.10, 0.07
    for target, value in ((overlay, green), (alpha, 1.0)):
        cv2.circle(target, px(rx, ry), int(rr * ppm), value, lw, cv2.LINE_AA)
    line((rx - rr * 0.6, ry - rr * 0.6), (rx + rr * 0.6, ry + rr * 0.6), green)
    line((rx - rr * 0.6, ry + rr * 0.6), (rx + rr * 0.6, ry - rr * 0.6), green)
    patchy = np.clip(0.62 + 0.25 * _noise(rng, h, w, 6, 3), 0.25, 0.85)
    a = (alpha * patchy)[..., None]
    img[:] = img * (1 - a) + overlay * a


def _tileable(rng, size, cells_list, amps):
    """Seamless noise tile (for the hall floor)."""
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
    n = _tileable(rng, size, (4, 16, 64, 256), (0.03, 0.025, 0.02, 0.018))
    img = np.empty((size, size, 3), np.float32)
    img[..., 0] = 0.58 * (1 + n)
    img[..., 1] = 0.58 * (1 + n)
    img[..., 2] = 0.56 * (1 + n)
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
    """Boxes and prisms that stand in for the scoop against rocks and glass,
    in the bucket frame. (The sand and the particles see the exact shape.)"""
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


def rover_xml(r, start, sand_z, motor, servo):
    """The rover's body tree, placed at ``start`` = (x, y, yaw)."""
    sx, sy, syaw = start
    wheels = []
    for name, (cx, cy, cz) in sorted(r['wheel_centres'].items()):
        wheels.append(
            f'<body name="wheel_{name}" pos="{cx:.5f} {cy:.5f} {cz:.5f}">'
            f'<inertial pos="0 0 0" mass="{MASS["wheel"]}" diaginertia="2.4e-4 3.4e-4 2.4e-4"/>'
            # armature: the OG555's rotor seen through its 20:1 gearbox
            f'<joint name="{name}" type="hinge" axis="0 1 0" armature="{motor.armature:.2e}"/>'
            # priority: the tyre's friction, which the soil model rewrites
            # every update, is the contact's friction
            f'<geom name="tyre_{name}" type="cylinder" zaxis="0 1 0" priority="1" '
            f'size="{WHEEL_RADIUS:.5f} {r["wheel_width"] / 2:.5f}" group="3" '
            f'rgba="0 0 0 0" condim="6" friction="0.5 0.01 0.012" '
            f'solref="0.02 1" solimp="0.9 0.95 0.003"/>'
            f'<geom type="mesh" mesh="wheel_{name}" material="tyre" group="3" '
            f'contype="0" conaffinity="0"/>'
            f'<geom type="mesh" mesh="hub_{name}" material="hub" group="3" '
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
    low, high = servo.limits
    return f"""
    <body name="rover" pos="{sx:.4f} {sy:.4f} {sand_z + 0.004:.4f}" euler="0 0 {syaw:.5f}">
      <freejoint name="rover"/>
      <inertial pos="0 0 0.08" mass="{MASS['chassis']}" diaginertia="0.045 0.036 0.072"/>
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
        <inertial pos="-0.004 0 -0.002" mass="{MASS['bucket']}" diaginertia="3.0e-4 2.0e-4 3.0e-4"/>
        <!-- axis -y: a positive angle lifts the lip (curl), negative tips it.
             The range is the servo's 270 deg of travel about the CAD pose. -->
        <joint name="bucket" type="hinge" axis="0 -1 0" range="{low:.4f} {high:.4f}"
               damping="0.02" armature="0.004"/>
        <geom name="vis_bucket" type="mesh" mesh="bucket" material="bucket" group="3" contype="0" conaffinity="0"/>
        {bucket_collision(r)}
        <site name="bucket_lip" pos="{r['bucket_lip_tip'][0]:.4f} 0 {r['bucket_lip_tip'][1]:.4f}" group="5"/>
      </body>
    </body>"""


def chip_shapes(radius, variants=6, seed=31):
    """Angular chips of crushed rock, each about ``radius`` in size.

    The convex hull of a dozen jittered points on a sphere: flat facets and
    sharp edges, the look of M-sand rather than of river sand's rounded
    grains. Purely visual -- the solver treats every particle as a sphere,
    and the angularity is in its friction. Returns [(vertices, faces)].
    """
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(variants):
        pts = rng.standard_normal((12, 3))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        pts *= rng.uniform(0.65, 1.0, (12, 1))
        pts *= np.array([1.0, rng.uniform(0.75, 1.0), rng.uniform(0.6, 0.9)])
        pts *= radius / np.abs(pts).max() * 1.05
        hull = ConvexHull(pts)
        faces = hull.simplices.copy()
        for f in faces:                      # outward winding
            a, b, c = pts[f]
            if np.dot(_cross(b - a, c - a), a + b + c) < 0:
                f[1], f[2] = f[2], f[1]
        used = np.unique(faces)
        remap = -np.ones(len(pts), int)
        remap[used] = np.arange(len(used))
        out.append((pts[used], remap[faces]))
    return out


def sand_palette(soil=MSAND):
    """Colours of the rock's grains as a 64 x 1 texture (its minerals)."""
    cols = soil.grain_colours(np.random.default_rng(8), 64)
    img = (cols[None, :, :] * 255 + 0.5).astype(np.uint8)
    return cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()


def chip_mesh(count, radius):
    """One mesh holding ``count`` chips, spread over the arena's bounds so
    its compiled bounding sphere covers anywhere a particle can go. The
    vertices are rewritten every frame to where the particles are.

    Returns (vertices, faces, texcoords, vertices per chip, chip offsets).
    """
    shapes = chip_shapes(radius)
    rng = np.random.default_rng(6)
    verts, faces, uvs, offsets = [], [], [], []
    base = 0
    for k in range(count):
        v, f = shapes[k % len(shapes)]
        centre = np.array([LENGTH * (k % 97) / 96.0, WIDTH * ((k // 97) % 53) / 52.0,
                           T.Z_FLOOR - 1.0 + 2.0 * (k % 7) / 6.0])
        verts.append(v + centre)
        offsets.append(v)
        faces.append(f + base)
        u = (int(rng.integers(0, 64)) + 0.5) / 64.0
        uvs.append(np.tile([u, 0.5], (len(v), 1)))
        base += len(v)
    return (np.vstack(verts), np.vstack(faces), np.vstack(uvs),
            np.array([len(v) for v in offsets]), np.vstack(offsets))


def build_xml(layout, terrain, rocks, markers, start, quality, grain_pool, grain_radius,
              motor, servo, soil=MSAND):
    """MJCF for one arena, and the in-memory assets it references."""
    q = QUALITY[quality]
    r = load_rover()
    assets = {}
    for name in ('chassis_frame', 'chassis_motor', 'chassis_mount', 'chassis_servo',
                 'chassis_lidar', 'bucket', 'plate_l', 'plate_r',
                 'wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr',
                 'hub_fl', 'hub_fr', 'hub_rl', 'hub_rr'):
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
    outer = 2 * gt + post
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

    # ---- particles: ONE mesh of chips, moved every frame (granular.py
    # solves them; MuJoCo only draws them, so they cost the physics nothing)
    cverts, cfaces, cuvs, _, _ = chip_mesh(grain_pool, grain_radius)
    assets['palette.png'] = sand_palette(soil)
    face_list = ' '.join(str(int(i)) for i in cfaces.ravel())
    chips = (f'<mesh name="sandchips" inertia="shell" vertex="{_fmt(cverts.ravel())}" '
             f'face="{face_list}" texcoord="{_fmt(cuvs.ravel())}"/>'
             '<texture name="palette" type="2d" file="palette.png"/>'
             '<material name="chips" texture="palette" specular="0.15" shininess="0.1"/>')

    rows, cols = terrain.h.shape
    tex_h, tex_w = sand_texture(layout, px_per_m=q['tex_ppm'], soil=soil).shape[:2]
    sand_z = terrain.height_at(start[0], start[1])
    wheel_names = ('fl', 'rl', 'fr', 'rr')
    xml = f"""
<mujoco model="zane_arena_3d">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="1"/>
  <size memory="48M"/>
  <statistic center="{LENGTH / 2} {WIDTH / 2} 0" extent="8"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="45" azimuth="-128" elevation="-28"/>
    <quality shadowsize="{q['shadow']}" offsamples="{q['samples']}" numslices="40" numstacks="24"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.16 0.16 0.16" specular="0.02 0.02 0.02"/>
    <map znear="0.002" zfar="60" shadowclip="0.75" shadowscale="0.45" haze="0.35" fogstart="4" fogend="10"/>
    <rgba haze="0.82 0.86 0.92 1" fog="0.82 0.86 0.92 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.56 0.66 0.80"
             rgb2="0.93 0.93 0.94" width="256" height="1536"/>
    <texture name="sand" type="2d" builtin="flat" rgb1="0.6 0.6 0.55" width="{tex_w}" height="{tex_h}"/>
    <material name="sand" texture="sand" texrepeat="1 1" specular="0.10" shininess="0.08"/>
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
    <material name="tyre" rgba="0.13 0.13 0.14 1" specular="0.18" shininess="0.12"/>
    <material name="hub" rgba="0.10 0.33 0.78 1" specular="0.45" shininess="0.5"/>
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
    {''.join(f'<mesh name="wheel_{n}" file="wheel_{n}.stl"/><mesh name="hub_{n}" file="hub_{n}.stl"/>'
             for n in ('fl', 'fr', 'rl', 'rr'))}
    {chips}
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
          friction="0.5 0.01 0.01" solref="0.02 1" solimp="0.9 0.95 0.003"/>
    {glass}
    {''.join(frame)}
    {''.join(rock_geoms)}
    {''.join(marker_geoms)}
    <camera name="overview" pos="{LENGTH / 2} -3.2 7.2" xyaxes="1 0 0 0 0.91 0.41" fovy="52"/>
    <camera name="corner" pos="-1.9 -1.6 2.4" xyaxes="0.62 -0.78 0 0.36 0.29 0.89" fovy="55"/>
    <camera name="excavation" pos="6.2 0.3 1.5" xyaxes="0.55 -0.83 0 0.44 0.29 0.85" fovy="60"/>
    <geom name="sandchips" type="mesh" mesh="sandchips" material="chips" group="4"
          contype="0" conaffinity="0"/>
    {rover_xml(r, start, sand_z, motor, servo)}
  </worldbody>
  <actuator>
    {''.join(f'<motor name="m_{n}" joint="{n}" ctrlrange="-{motor.torque_stall * 1.6:.2f} {motor.torque_stall * 1.6:.2f}"/>'
             for n in wheel_names)}
    <motor name="servo" joint="bucket" ctrlrange="-{servo.torque_stall:.2f} {servo.torque_stall:.2f}"/>
  </actuator>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <jointpos name="bucket_angle" joint="bucket"/>
  </sensor>
</mujoco>"""
    return xml, assets


# ============================================================== the world
class Arena3D:
    """One arena: model, data, M-sand, particles, and the rover's electrics.

    ``seed=None`` draws a fresh seed from the clock, so every launch is a new
    rock field and new sand; the seed is kept in ``self.seed`` so any run can
    be reproduced.
    """

    def __init__(self, seed=None, start=None, markings=True, quality='high', piles=None,
                 cells=6, rock='granite'):
        """Lay the sand, scatter the rocks, build and settle the world."""
        self.seed = int(time.time() * 1000) % (2 ** 31) if seed is None else int(seed)
        self.quality = quality
        self.soil = SOILS[rock]          # M-sand crushed from granite or basalt
        self.markings = markings
        q = QUALITY[quality]
        numba.set_num_threads(max(1, min(q['threads'], numba.config.NUMBA_NUM_THREADS)))
        rng = np.random.default_rng(self.seed)
        self.layout = Layout()
        heights = T.tilled_bed(rng)
        add, self.piles = T.dumped_piles(rng, self.layout.excavation, count=piles)
        self.terrain = T.SandTerrain(heights + add)
        self.start = start or (1.0, 4.0, 0.0)
        clear = [(self.start[0], self.start[1], 0.5)]
        self.rocks = scatter_rocks(rng, self.layout, self.piles, clear)
        self.markers = default_markers()
        self.rover_geometry = r = load_rover()

        # the electrics
        self.battery = Battery(cells=cells)
        self.esc = Esc()
        self.wheel_names = ('fl', 'rl', 'fr', 'rr')
        self.motors = {n: DcMotor() for n in self.wheel_names}
        self.servo = Servo()
        self.profile = duty_profile()
        self.duty = [self.profile.neutral, self.profile.neutral]    # left, right

        # the loose sand
        self.sand = Sand(q['grain_pool'], q['grain_radius'], r, self.soil, LENGTH, WIDTH)

        xml, assets = build_xml(self.layout, self.terrain, self.rocks, self.markers,
                                self.start, quality, q['grain_pool'], q['grain_radius'],
                                self.motors['fl'], self.servo, self.soil)
        self.xml = xml
        self.model = m = mujoco.MjModel.from_xml_string(xml, assets)
        self.data = d = mujoco.MjData(m)
        self.hfield = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, 'sand')
        m.hfield_data[:] = self.terrain.data()
        tex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, 'sand')
        self.sand_texture_id = tex
        texture = sand_texture(self.layout, markings, q['tex_ppm'], self.soil)
        adr, n = m.tex_adr[tex], m.tex_width[tex] * m.tex_height[tex] * m.tex_nchannel[tex]
        # Row 0 of a 2D texture maps to the hfield's +y edge, like the image.
        m.tex_data[adr:adr + n] = texture.reshape(-1)

        def gid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)

        def bid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

        self.floor = gid('floor')
        self.rover_body = bid('rover')
        self.bucket_body = bid('bucket')
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'bucket')
        self.bucket_qadr = m.jnt_qposadr[jid]
        self.bucket_dadr = m.jnt_dofadr[jid]
        self.act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
        self.weight = float(m.body_subtreemass[self._rover_root()]) * 9.81
        self.wheel_bodies = [bid(f'wheel_{n}') for n in self.wheel_names]
        self.tyres = [gid(f'tyre_{n}') for n in self.wheel_names]
        self.wheel_dadr = [m.jnt_dofadr[m.body_jntadr[b]] for b in self.wheel_bodies]
        self.wheel_side = [0, 0, 1, 1]                # fl rl -> left, fr rr -> right
        self.rover_geoms = np.array([i for i in range(m.ngeom)
                                     if self._in_rover(m.geom_bodyid[i])])
        self.rock_geoms = {gid(f'rock{k}'): k for k in range(len(self.rocks))}
        self.wall_geoms = {gid(n) for n in ('wall_south', 'wall_north', 'wall_west', 'wall_east')}
        self._rock_ids = np.array(list(self.rock_geoms), int)
        self._wall_ids = np.array(list(self.wall_geoms), int)
        _, _, _, per_chip, offsets = chip_mesh(q['grain_pool'], q['grain_radius'])
        self.chip_mesh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, 'sandchips')
        self._chip_geom = gid('sandchips')
        self._chip_offsets = offsets
        self._chip_owner = np.repeat(np.arange(q['grain_pool']), per_chip)
        adr = m.mesh_vertadr[self.chip_mesh]
        self._chip_slice = slice(adr, adr + m.mesh_vertnum[self.chip_mesh])
        self._park = np.column_stack((np.full(q['grain_pool'], LENGTH / 2),
                                      np.full(q['grain_pool'], WIDTH / 2),
                                      np.full(q['grain_pool'], T.Z_FLOOR - 1.0)))
        self.particles_dirty = True
        # MuJoCo's own renderer draws the particles as one chip mesh, moved
        # every advance(); a renderer that reads sand.pos (Unreal) turns it off
        self.draw_chips = True
        low = [(np.array(c), np.maximum(np.array(h), 0.0015))
               for c, h in r['brackets'] + r['motors'] + r['mounts'] + [r['servo']]]
        self._plough_boxes = [(c, h) for c, h in low if c[2] - h[2] < 0.06]
        # the drum's opening, as a unit vector in the bucket frame: the middle
        # of the angular gap the shell leaves
        a0, a1 = r['bucket_shell_from_deg'], r['bucket_shell_to_deg']
        lo, hi = min(a0, a1), max(a0, a1)
        centre = math.radians((hi + lo + 360.0) / 2.0)
        self._mouth = np.array([math.cos(centre), 0.0, math.sin(centre)])
        self._lip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'bucket_lip')

        # soil state per wheel, for the HUD and the ruts
        self.wheel = [dict(load=0.0, sinkage=0.0, slip=0.0, mu=0.5, drag=0.0, roost=0.0)
                      for _ in self.wheel_names]
        self._contact_force = np.zeros(6)
        self._credit = 0.0               # carved volume not yet turned into particles
        self.dug = 0.0                   # m^3 the bucket has cut, lifetime
        self.spawned = 0                 # particles created, lifetime
        self.thrown = 0                  # particles the tyres have thrown, lifetime
        self._rng = np.random.default_rng(self.seed + 7)
        self.overflow = 0.0              # m^3 shoved ahead because it did not fit
        self.dumped_in_berm = 0.0        # m^3 of particles that landed in the target
        self._cut_force = np.zeros(3)
        self._cut_point = np.zeros(3)
        self._plough_force = np.zeros(3)
        self._plough_torque = np.zeros(3)
        self._dirty_windows = []
        self._substep = 0
        self.touched_rocks = set()
        self.wall_hits = 0
        self._in_wall = False

        # start with the bucket carried, not scraping the sand
        self.servo.command(CARRY)
        d.qpos[self.bucket_qadr] = CARRY
        self._settle()

    # ------------------------------------------------------------ helpers
    def _rover_root(self):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'rover')

    def _in_rover(self, body):
        m = self.model
        while body > 0:
            if body == self.rover_body:
                return True
            body = m.body_parentid[body]
        return False

    def _settle(self, seconds=0.6):
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        self.step(int(seconds / m.opt.timestep))
        d.time = 0.0
        self.battery.used_wh = self.battery.used_ah = 0.0
        self.battery.soc = 1.0
        self.servo.peak_torque = 0.0
        mujoco.mj_forward(m, d)
        self._sync_particles()

    def _bucket_frame(self):
        d = self.data
        return d.xpos[self.bucket_body].copy(), d.xmat[self.bucket_body].reshape(3, 3).copy()

    def _bucket_velocity(self):
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.bucket_body, vel6, 0)
        # object velocity is at the body's CoM; move it to the frame origin
        d = self.data
        omega, v_com = vel6[:3], vel6[3:]
        v_origin = v_com + _cross(omega, d.xpos[self.bucket_body] - d.xipos[self.bucket_body])
        return v_origin, omega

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

    def speed(self):
        """Ground speed along the rover's heading, m/s."""
        rot = self.data.xmat[self.rover_body].reshape(3, 3)
        return float(self.data.qvel[0:3] @ rot[:, 0])

    @property
    def bucket_angle(self):
        """Bucket joint angle, rad: 0 as designed (lip at the sand),
        + curls it up to carry, - tips it to pour."""
        return float(self.data.qpos[self.bucket_qadr])

    def grains_in_bucket(self):
        """How many particles the bucket is holding right now: in its
        envelope, off the ground, and moving with it."""
        idx = self.sand.active_index()
        if len(idx) == 0:
            return 0
        bpos, brot = self._bucket_frame()
        v, w = self._bucket_velocity()
        carried = v + np.cross(w, self.sand.pos[idx] - bpos)
        slip = np.linalg.norm(self.sand.vel[idx] - carried, axis=1)
        held = (self.sand.in_bucket(idx, bpos, brot) & ((self.sand.contact[idx] & 1) == 0)
                & (slip < 0.15))
        return int(held.sum())

    def bucket_load(self):
        """Sand in the bucket, (litres of loose sand, kg)."""
        n = self.grains_in_bucket()
        return n * self.sand.volume * 1000.0, n * self.sand.mass

    def berm_volume(self):
        """Loose sand added inside the berm target since the start, litres."""
        return self.terrain.volume_above_laid(self.layout.berm) * 1000.0

    def power_report(self):
        """What the electrics are doing right now."""
        return dict(volts=self.battery.voltage(), amps=self.battery.current,
                    soc=self.battery.soc, wh=self.battery.used_wh,
                    motor_amps=[self.motors[n].current for n in self.wheel_names],
                    servo_torque=self.servo.torque, servo_amps=self.servo.current,
                    servo_use=abs(self.servo.torque) / self.servo.torque_stall)

    # ------------------------------------------------------------ controls
    def set_duty(self, left, right):
        """PWM duty, percent of 20 ms, per ESC channel -- what the Pi writes."""
        self.duty = [float(left), float(right)]

    def set_throttle(self, left, right):
        """Signed throttle per channel, -1..1, as the ESC sees it."""
        e = self.esc
        span = e.full_ms - e.neutral_ms - e.deadband_ms

        def duty(t):
            if abs(t) < 1e-4:
                return 7.5
            pulse = e.neutral_ms + math.copysign(e.deadband_ms + span * min(abs(t), 1.0), t)
            return pulse / 20.0 * 100.0
        self.set_duty(duty(left), duty(right))

    def drive(self, linear, angular):
        """A Twist, through the production DutyProfile (rover_params.yaml),
        exactly as rover_motor_driver turns /cmd_vel_safe into PWM."""
        if linear == 0.0 and angular == 0.0:
            self.set_duty(self.profile.neutral, self.profile.neutral)
            return
        self.set_duty(*self.profile.duties(linear, angular))

    def set_bucket(self, angle):
        """Servo target, rad; clamped to its 270 deg of travel."""
        self.servo.command(angle)

    # ------------------------------------------------------------ stepping
    def step(self, n=1):
        """Advance ``n`` physics steps (2 ms each): electrics, sand, particles."""
        m, d = self.model, self.data
        dt = m.opt.timestep
        throttle = [self.esc.throttle(self.duty[0]), self.esc.throttle(self.duty[1])]
        for _ in range(n):
            # ---- electrics: battery -> ESC -> motors -> wheel torque
            v_batt = self.battery.voltage()
            power = ELECTRONICS_W
            limit = self.esc.current_limit / 2.0
            for k, name in enumerate(self.wheel_names):
                motor = self.motors[name]
                volts = throttle[self.wheel_side[k]] * v_batt
                d.ctrl[self.act[f'm_{name}']] = motor.step(volts, d.qvel[self.wheel_dadr[k]], limit)
                p = motor.electrical_power(volts)
                power += p / self.esc.efficiency if p > 0 else p * self.esc.efficiency
            d.ctrl[self.act['servo']] = self.servo.step(d.qpos[self.bucket_qadr],
                                                        d.qvel[self.bucket_dadr])
            power += self.servo.battery_power()
            self.battery.draw(power, dt)
            # ---- loads on the bucket (sand cut + particles held) and chassis
            f = self._cut_force + self.sand.force
            bpos = d.xpos[self.bucket_body]
            com = d.xipos[self.bucket_body]
            d.xfrc_applied[self.bucket_body, :3] = f
            d.xfrc_applied[self.bucket_body, 3:] = (
                _cross(self._cut_point - com, self._cut_force)
                + self.sand.torque + _cross(bpos - com, self.sand.force))
            d.xfrc_applied[self.rover_body, :3] = self._plough_force
            d.xfrc_applied[self.rover_body, 3:] = self._plough_torque
            mujoco.mj_step(m, d)
            self._substep += 1
            if self._substep % GRAIN_EVERY == 0 and self.sand.count:
                bpos, brot = self._bucket_frame()
                v, w = self._bucket_velocity()
                self.sand.step(GRAIN_EVERY * dt, bpos, brot, v, w, self.terrain.h, T.RES)
            elif not self.sand.count:
                self.sand.force[:] = 0.0
                self.sand.torque[:] = 0.0
            if self._substep % SAND_EVERY == 0:
                self._sand(SAND_EVERY * dt)

    def advance(self, seconds):
        """Advance by ``seconds`` of simulated time."""
        self.step(max(1, int(round(seconds / self.model.opt.timestep))))
        if self.draw_chips:
            self._sync_particles()

    def _sync_particles(self):
        """Move the chips to where the particles are (idle ones out of sight).

        The chip mesh was compiled into its own frame (MuJoCo recentres
        meshes), so world positions go through the geom's pose.
        """
        m, d = self.model, self.data
        centres = np.where(self.sand.active[:, None], self.sand.pos, self._park)
        world = centres[self._chip_owner] + self._chip_offsets
        gpos = d.geom_xpos[self._chip_geom]
        gmat = d.geom_xmat[self._chip_geom].reshape(3, 3)
        m.mesh_vert[self._chip_slice] = (world - gpos) @ gmat
        self.particles_dirty = True

    # ------------------------------------------------------------ sand
    def _sand(self, dt):
        """One heightfield update: soil under the wheels, slumping, ploughing,
        ruts, landed particles, penalties -- and the bucket cuts LAST: whatever
        else moved sand this update may have put some under the bucket, and it
        must be cut before physics sees it."""
        self._wheels()
        if self._substep % (SAND_EVERY * 4) == 0 and self._dirty_windows:
            for rows, cols in _merge_windows(self._dirty_windows):
                self.terrain.relax(rows, cols)
            self._dirty_windows = []
        # Ploughing, ruts and roost move sand by the centimetre: at 50 Hz a
        # rover at 1 m/s moves 2 cm, about a cell, between them -- and they
        # were a quarter of a dig's cost at 100 Hz.
        if self._substep % (SAND_EVERY * 2) == 0:
            self._plough(2.0 * dt)
            self._ruts()
            self._roost(2.0 * dt)
        self._land()
        self._contacts()
        self._dig(dt)
        self.terrain.flush(self.model.hfield_data)

    def _tyre_loads(self):
        """Normal force on each tyre from the sand, N."""
        m, d = self.model, self.data
        loads = [0.0] * len(self.tyres)
        if d.ncon:
            pairs = d.contact.geom[:d.ncon]
            for k, tyre in enumerate(self.tyres):
                hit = np.flatnonzero(((pairs[:, 0] == tyre) & (pairs[:, 1] == self.floor))
                                     | ((pairs[:, 1] == tyre) & (pairs[:, 0] == self.floor)))
                for c in hit:
                    mujoco.mj_contactForce(m, d, int(c), self._contact_force)
                    loads[k] += abs(self._contact_force[0])
        return loads

    def _wheels(self):
        """Terramechanics for each tyre, from its load and its slip.

        The soil sets the tyre's friction (Mohr-Coulomb x Janosi at the
        present slip), its rolling drag (Bekker compaction, as MuJoCo's
        rolling friction), its pivot scrub, and how far it sinks: the
        collision cylinder is shrunk by the sinkage, so the tyre sits in the
        sand as deep as it would, less whatever an earlier pass already
        compacted.
        """
        m, d = self.model, self.data
        loads = self._tyre_loads()
        rot = d.xmat[self.rover_body].reshape(3, 3)
        heading = rot[:, 0]
        omega = rot @ d.qvel[3:6]
        width = self.rover_geometry['wheel_width']
        # The contact solver's force is spiky (a wheel landing in a furrow
        # can read ten times its weight for a step); the soil answers to the
        # load it carries, so filter over 0.2 s and never believe more than
        # three wheels' share of the whole rover.
        cap = 3.0 * self.weight / len(self.tyres)
        alpha = min(1.0, SAND_EVERY * m.opt.timestep / 0.2)
        for k, (body, tyre) in enumerate(zip(self.wheel_bodies, self.tyres)):
            w = self.wheel[k]
            w['load'] += alpha * (min(loads[k], cap) - w['load'])
            arm = d.xpos[body] - d.xpos[self.rover_body]
            v = d.qvel[0:3] + _cross(omega, arm)
            along = float(v @ heading)
            radius = m.geom_size[tyre, 0]
            surface = float(d.qvel[self.wheel_dadr[k]]) * radius
            if w['load'] < 0.3:
                w['slip'] = 0.0
                continue
            s = wheel_state(w['load'], along, surface, WHEEL_RADIUS, width, self.soil)
            i, j = self.terrain.index(d.xpos[body][0], d.xpos[body][1])
            done = self.terrain.compaction[i, j]
            z = min(max(s['sinkage'] - done, 0.0), MAX_SINKAGE)
            # Sink as a rolling wheel does, not in one step: a wheel dropped
            # by its whole sinkage at once lands hard, reads a huge load,
            # and sinks further -- a runaway. 5 cm/s is plenty.
            now = WHEEL_RADIUS - m.geom_size[tyre, 0]
            z = now + max(-0.0005, min(0.0005, z - now))
            m.geom_size[tyre, 0] = WHEEL_RADIUS - z
            fresh = z / max(s['sinkage'], 1e-6)
            m.geom_friction[tyre] = (s['mu'], s['spin_arm'], s['roll_arm'] * fresh)
            w.update(sinkage=s['sinkage'], slip=s['slip'], mu=s['mu'], drag=s['drag'] * fresh)

    def _roost(self, dt):
        """A tyre turning faster than it travels throws sand off its lugs,
        backwards and up. The layer the lugs shear -- as deep as the tyre has
        sunk, as wide as it is -- moves at the slip speed; a share ROOST of it
        leaves the bed as particles, carved from under the tyre's trailing
        edge, so a spinning tyre digs itself in as a real one does."""
        sand = self.sand
        if sand.count > sand.capacity - ROOST_RESERVE:
            return
        d = self.data
        rot = d.xmat[self.rover_body].reshape(3, 3)
        omega = rot @ d.qvel[3:6]
        fwd = np.array([rot[0, 0], rot[1, 0], 0.0])
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        side = np.array([-fwd[1], fwd[0], 0.0])
        width = self.rover_geometry['wheel_width']
        up = np.array([0.0, 0.0, 1.0])
        for k, body in enumerate(self.wheel_bodies):
            w = self.wheel[k]
            c = d.xpos[body]
            v = d.qvel[0:3] + _cross(omega, c - d.xpos[self.rover_body])
            slip = float(d.qvel[self.wheel_dadr[k]]) * WHEEL_RADIUS - float(v @ fwd)
            if w['load'] < 0.3 or abs(slip) < ROOST_MIN_SLIP:
                w['roost'] = 0.0
                continue
            w['roost'] += ROOST * width * max(w['sinkage'], 0.004) * abs(slip) * dt
            n = min(int(w['roost'] / sand.volume), 4)
            if n == 0:
                continue
            back = -math.copysign(1.0, slip) * fwd
            across = self._rng.uniform(-0.4, 0.4, n) * width
            pts = c + back * (0.8 * WHEEL_RADIUS) + across[:, None] * side
            pts[:, 2] = self.terrain.heights_at(pts[:, 0], pts[:, 1]) + sand.radius + 0.004
            s = abs(slip)
            vel = (v + back * (s * self._rng.uniform(0.4, 0.8, n))[:, None]
                   + up * (s * self._rng.uniform(0.3, 0.7, n))[:, None]
                   + side * (0.15 * s * self._rng.standard_normal(n))[:, None])
            made = sand.emit(pts, vel)
            if made == 0:
                return
            under = c + back * (0.3 * WHEEL_RADIUS) + across[:made, None] * side
            if self.terrain.take(under[:, 0], under[:, 1], sand.volume) is not None:
                self._dirty_windows.append(self.terrain.window(
                    under[:, 0].min(), under[:, 0].max(), under[:, 1].min(),
                    under[:, 1].max(), pad=6))
            w['roost'] -= made * sand.volume
            self.thrown += made

    def _ruts(self):
        """Tyres leave ruts behind them as deep as they sank."""
        d = self.data
        for k, body in enumerate(self.wheel_bodies):
            w = self.wheel[k]
            if w['load'] < 0.3 or w['sinkage'] <= 0.0:
                continue
            c = d.xpos[body]
            axle = d.xmat[body].reshape(3, 3)[:, 1]
            fwd = _cross(axle, (0.0, 0.0, 1.0))
            nf = np.linalg.norm(fwd[:2])
            if nf < 1e-6:
                continue
            fwd /= nf
            rot = d.xmat[self.rover_body].reshape(3, 3)
            arm = c - d.xpos[self.rover_body]
            v = d.qvel[0:3] + _cross(rot @ d.qvel[3:6], arm)
            travel = float(v[:2] @ fwd[:2])
            if abs(travel) < 0.005:
                continue
            radius = WHEEL_RADIUS
            half_w = self.rover_geometry['wheel_width'] / 2
            rows, cols = self.terrain.window(c[0] - radius, c[0] + radius,
                                             c[1] - radius, c[1] + radius)
            ys = np.arange(rows.start, rows.stop)[:, None] * T.RES
            xs = np.arange(cols.start, cols.stop)[None, :] * T.RES
            dx, dy = xs - c[0], ys - c[1]
            lat = dx * axle[0] + dy * axle[1]
            lon = dx * fwd[0] + dy * fwd[1]
            behind = (lon * math.copysign(1.0, travel)) < 0.0
            inside = (np.abs(lat) <= half_w) & (np.abs(lon) < radius * 0.8) & behind
            # the nominal tyre's underside, from a centre that has sunk
            under = c[2] - np.sqrt(np.clip(radius ** 2 - lon ** 2, 0.0, None))
            floor = np.where(inside, under, np.nan)
            self.terrain.compact(rows, cols, floor, limit=w['sinkage'])

    def _land(self):
        """Particles that have come to rest on the sand rejoin the heightfield."""
        sand = self.sand
        idx = sand.active_index()
        if len(idx) == 0:
            return
        bpos, brot = self._bucket_frame()
        pos = sand.pos[idx]
        ground = (sand.contact[idx] & 1) > 0
        drum = sand.in_drum(idx, bpos, brot)
        speed = np.linalg.norm(sand.vel[idx], axis=1)
        heights = self.terrain.heights_at(pos[:, 0], pos[:, 1])
        envelope = sand.in_bucket(idx, bpos, brot)
        settle = ground & ~drum & ((speed < 0.5) | (sand.still[idx] > 0.15))
        # resting on other particles, clear of the bucket: part of a heap
        heaped = ~envelope & (sand.still[idx] > 0.25)
        buried = ~drum & (pos[:, 2] < heights - 0.02)
        done = settle | heaped | buried
        if not done.any():
            return
        xs, ys = pos[done, 0], pos[done, 1]
        window = self.terrain.deposit_many(xs, ys, sand.volume)
        if window is not None:
            rows, cols = window
            self._dirty_windows.append(self.terrain.window(
                xs.min(), xs.max(), ys.min(), ys.max(), pad=6))
        b = self.layout.berm
        inside = (xs >= b.x_min) & (xs <= b.x_max) & (ys >= b.y_min) & (ys <= b.y_max)
        self.dumped_in_berm += inside.sum() * sand.volume
        sand.remove(idx[done])

    def _bucket_floor(self, X, Y, z0, pos, rot):
        """Lowest point of the bucket above each (X, Y), or NaN if none.

        Exact for the drum (a cylindrical shell about the shaft, open across
        its mouth) and the flared lip: a vertical ray from below each cell is
        intersected with both in the bucket's frame, vectorised over cells.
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
            return ((np.degrees(np.arctan2(qz, qx)) - lo) % 360.0) <= span

        if a > 1e-9:
            for radius, root in ((r['bucket_shell_outer'], -1.0),
                                 (r['bucket_shell_inner'], 1.0)):
                disc = b * b - 4 * a * (c0 - radius * radius)
                ok = disc >= 0
                t = np.where(ok, (-b + root * np.sqrt(np.clip(disc, 0, None))) / (2 * a),
                             np.inf)
                ok &= on_shell(t)
                best = np.where(ok & (t < best), t, best)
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
        y_lo, y_hi = r['bucket_y_range']
        ly = p0[:, 1] + np.where(np.isfinite(best), best, 0.0) * u[1]
        best = np.where((ly >= y_lo) & (ly <= y_hi), best, np.inf)
        return np.where(np.isfinite(best), z0 + best, np.nan).reshape(X.shape)

    def _dig(self, dt):
        """Cut the sand wherever the bucket's underside is below it.

        The cut volume becomes particles in the drum while there is room, and
        is shoved ahead of the bucket once there is not. The bucket feels the
        cutting force for M-sand (msand.cutting_force) at the depth and width
        it is cutting, against its motion.
        """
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
        depth = float(np.nanmax(h - floor))
        lateral = X[hit] * rot[0, 1] + Y[hit] * rot[1, 1]      # across the bucket
        width = float(lateral.max() - lateral.min()) + T.RES
        centre = np.array([X[hit].mean(), Y[hit].mean(), float(np.nanmean(floor))])
        volume = self.terrain.lower_to(rows, cols, floor)
        self._dirty_windows.append(self.terrain.window(xs[0], xs[-1], ys[0], ys[-1], pad=6))
        v, w = self._bucket_velocity()
        v = v + _cross(w, centre - pos)
        speed = float(np.linalg.norm(v))
        if speed > 1e-3:
            target = -v / speed * min(cutting_force(depth, width, speed, self.soil), 200.0)
        else:
            target = np.zeros(3)
        self._cut_force = 0.6 * self._cut_force + 0.4 * target
        self._cut_point = centre
        self.dug += volume
        # Sand enters the drum only through its mouth: when the lip is in the
        # sand and the bucket moves into the cut with its opening leading
        # (driving in, or curling the lip up through it). Otherwise its back
        # or underside is doing the cutting -- reversing curled, or the drum
        # dragging through the bed in the carry pose once the tyres have sunk
        # (it clears hard ground by only ~1 cm) -- and the sand is shoved
        # aside, not scooped.
        mouth = rot @ self._mouth
        lip = self.data.site_xpos[self._lip_site]
        lip_in = lip[2] < self.terrain.height_at(lip[0], lip[1]) + 0.003
        scooping = lip_in and (speed < 1e-3 or float(v @ mouth) > 0.1 * speed)
        if scooping:
            self._credit += volume
        else:
            ahead = v[:2] / max(float(np.linalg.norm(v[:2])), 1e-6) * 0.10
            self.terrain.deposit(centre[0] + ahead[0], centre[1] + ahead[1], volume, spread=0.04)
            self.overflow += volume
            return
        n = int(self._credit / self.sand.volume)
        made = self.sand.spawn(n, pos, rot, v, self.terrain.h, T.RES)
        self.spawned += made
        self._credit -= made * self.sand.volume
        if made < n:
            # Drum full (or the pool is): the rest is shoved ahead of the
            # blade, clear of the drum and lip, where it piles up and slumps.
            sp = float(np.linalg.norm(v[:2]))
            ahead = v[:2] / sp * 0.10 if sp > 1e-3 else np.zeros(2)
            x, y = centre[0] + ahead[0], centre[1] + ahead[1]
            self.terrain.deposit(x, y, self._credit, spread=0.04)
            self._dirty_windows.append(self.terrain.window(x - 0.1, x + 0.1, y - 0.1, y + 0.1, pad=4))
            self.overflow += self._credit
            self._credit = 0.0

    def _plough(self, dt):
        """Low chassis parts push loose sand aside instead of riding on it,
        and feel the bulldozing force of doing so."""
        d = self.data
        pos = d.xpos[self.rover_body]
        rot = d.xmat[self.rover_body].reshape(3, 3)
        vel = d.qvel[0:3]
        omega = rot @ d.qvel[3:6]
        com = d.xipos[self.rover_body]
        force, torque = np.zeros(3), np.zeros(3)
        for c, half in self._plough_boxes:
            centre = pos + rot @ c
            if centre[2] - half[2] - 0.03 > self.terrain.height_at(centre[0], centre[1]) + 0.02:
                continue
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
            inside = (np.abs(lx) <= half[0] + T.RES) & (np.abs(ly) <= half[1] + T.RES)
            depth = float(np.max(np.where(inside, h - bottom, 0.0)))
            floor = np.where(inside, bottom - 0.002, np.nan)
            volume = self.terrain.lower_to(rows, cols, floor)
            if volume <= 0.0:
                continue
            v = vel + _cross(omega, centre - pos)
            speed = math.hypot(v[0], v[1])
            if speed > 0.02:
                push = np.array([v[0], v[1]]) / speed * (ext + 0.03)
                across = 2.0 * (half[1] if abs(v[:2] @ rot[:2, 0]) > abs(v[:2] @ rot[:2, 1])
                                else half[0])
                f = -v / max(np.linalg.norm(v), 1e-6) * min(
                    cutting_force(depth, across, speed, self.soil, rake_deg=90.0), 60.0)
                force += f
                torque += _cross(centre - com, f)
            else:
                side = rot[:2, 1] * math.copysign(1.0, float(c[1]) or 1.0)
                push = side / (np.linalg.norm(side) + 1e-9) * (half[1] + 0.03)
            x, y = centre[0] + push[0], centre[1] + push[1]
            self.terrain.deposit(x, y, volume, spread=0.025)
            self._dirty_windows.append(self.terrain.window(
                min(x, centre[0]) - 0.08, max(x, centre[0]) + 0.08,
                min(y, centre[1]) - 0.08, max(y, centre[1]) + 0.08))
        self._plough_force = 0.6 * self._plough_force + 0.4 * force
        self._plough_torque = 0.6 * self._plough_torque + 0.4 * torque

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
        """An offscreen renderer that shows every drawn group."""
        return _Renderer(self, width, height)


class _Renderer:
    """Offscreen frames that keep the sand's shape and texture up to date."""

    def __init__(self, arena, width, height):
        """Create the GL context."""
        self.arena = arena
        self.r = mujoco.Renderer(arena.model, height=height, width=width)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 1
        self.option.geomgroup[5] = 0

    def frame(self, camera):
        """RGB image from a named camera (or an MjvCamera)."""
        a = self.arena
        a._sync_particles()
        self.r._gl_context.make_current()
        mujoco.mjr_uploadMesh(a.model, self.r._mjr_context, a.chip_mesh)
        if a.terrain.dirty:
            mujoco.mjr_uploadHField(a.model, self.r._mjr_context, a.hfield)
            a.terrain.dirty = False
        self.r.update_scene(a.data, camera=camera, scene_option=self.option)
        return self.r.render()

    def close(self):
        """Release the GL context."""
        self.r.close()


__all__ = ['Arena3D', 'CARRY', 'PAYLOAD_TARGET_KG', 'QUALITY', 'load_rover',
           'scatter_rocks', 'sand_texture']

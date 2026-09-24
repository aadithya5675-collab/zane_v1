"""The MuJoCo world: arena, rocks, marker boards and the rover, plus sensors.

Physics is MuJoCo's. The rover is a free-floating chassis on four hinged
wheels, each driven by a torque-limited velocity servo -- a skid-steer body
that has to scrub its tyres sideways to turn, like the real one. The visual
meshes are the CAD export (see prepare_assets.py); collision uses primitives
of the same size, because contact on a 160k-triangle soup is slow and no more
truthful.

Sensors are modelled on the parts actually fitted:

  LiDAR   RPLIDAR A1: 720 beams per revolution at 10 Hz, 0.15-12 m, range
          noise ~1 %, occasional dropouts. Cast with mj_multiRay from the
          scan origin, so tilting it later is a change to one site's
          orientation and nothing else. Ranges come out in the LASER frame,
          which is mounted 180 deg round on this rover, so the production
          scan pipeline has to undo that exactly as it does on the Pi.
  Gyro    MPU6050 z rate only (the accelerometer is never read): true rate
          plus a constant bias and white noise, integrated like imu_node.
  Camera  Front webcam, 640x480, rendered offscreen.

SAND. MuJoCo cannot simulate grains at a useful speed, so tilled sand is
modelled by the effects that matter to a rover driving on it:
  * a rough heightfield -- rake furrows, metre-scale mounds, fine grain --
    so the chassis pitches and rolls, and a level LiDAR sometimes clips the
    ground in front of it exactly as it will in the arena;
  * soft contact, so wheels sink a few millimetres under load;
  * low grip (mu 0.55), so wheels spin and skid-steer pivots scrub;
  * rolling resistance proportional to each wheel's normal load, the
    compaction drag that makes sand hard work (Crr 0.15 by default).

GLASS WALLS. The arena walls are glass: drawn translucent, solid to the
body (touching one is still -50), and invisible to the LiDAR, so nothing
the planner does can depend on them. Keeping off them is the job of the
rover's own position estimate.

GEOM GROUPS, which decide what each sensor can see:
  0 sand   1 glass walls   2 rocks and boards   3 rover   4 lines and markers
The LiDAR sees 0 and 2; the camera sees everything.
"""
import json
import math
import os

import cv2
import mujoco
import numpy as np

from arena import (LENGTH, WALL_HEIGHT, WIDTH, marker_boards,
                   sand_heightfield)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, 'assets')

#: How far the scan plane sits below the top of the LiDAR housing. The A1's
#: optical window is in the spinning head, roughly 25 mm under its top.
SCAN_BELOW_TOP = 0.025


def load_geometry():
    """Numbers measured off the CAD model by prepare_assets.py."""
    with open(os.path.join(ASSETS, 'geometry.json')) as handle:
        return json.load(handle)


def _fmt(values):
    return ' '.join(f'{float(v):.6g}' for v in values)


def _aruco_png(marker_id, pixels=240):
    """PNG bytes of one 4x4 ArUco marker with a white quiet zone."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    inner = cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)
    border = pixels // 6
    image = cv2.copyMakeBorder(inner, border, border, border, border,
                               cv2.BORDER_CONSTANT, value=255)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.imencode('.png', image)[1].tobytes(), border / (pixels + 2 * border)


def _marker_quad(marker, quiet_fraction):
    """Vertices, UVs and faces for a textured quad showing ``marker``.

    The quad is the printed sheet including its white border, so the black
    square in the middle comes out at exactly ``marker.size``.
    """
    n = np.array([math.cos(marker.normal), math.sin(marker.normal), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(-n, up)
    sheet = marker.size / (1.0 - 2.0 * quiet_fraction)
    centre = np.array([marker.x, marker.y, marker.z]) + n * 0.004
    h = sheet / 2.0
    tl = centre - right * h + up * h
    tr = centre + right * h + up * h
    br = centre + right * h - up * h
    bl = centre - right * h - up * h
    # A thin slab rather than a bare quad: MuJoCo wants a mesh with volume.
    back = -n * 0.002
    verts = [tl, tr, br, bl, tl + back, tr + back, br + back, bl + back]
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)] * 2
    # Front face wound so its normal points along n.
    faces = [(0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return verts, uv, faces


def build_xml(boulders, markers, start, geometry=None, lidar_tilt_deg=0.0,
              camera_fovy=50.0, friction=0.55, mass=6.0, motor_torque=1.5,
              sand=None):
    """The MJCF for one episode, and the asset bytes it references."""
    g = geometry or load_geometry()
    assets = {}
    for name in ('chassis', 'lidar', 'wheel'):
        with open(os.path.join(ASSETS, f'{name}.stl'), 'rb') as handle:
            assets[f'{name}.stl'] = handle.read()

    marker_assets, marker_geoms = [], []
    for m in markers:
        png, quiet = _aruco_png(m.id)
        assets[f'aruco{m.id}.png'] = png
        verts, uv, faces = _marker_quad(m, quiet)
        marker_assets.append(
            f'<texture name="tex_aruco{m.id}" type="2d" file="aruco{m.id}.png"/>'
            f'<material name="mat_aruco{m.id}" texture="tex_aruco{m.id}"/>'
            f'<mesh name="aruco{m.id}" inertia="shell" '
            f'vertex="{_fmt(np.ravel(verts))}" texcoord="{_fmt(np.ravel(uv))}" '
            f'face="{" ".join(" ".join(str(i) for i in f) for f in faces)}"/>')
        marker_geoms.append(
            f'<geom name="aruco{m.id}" type="mesh" mesh="aruco{m.id}" '
            f'material="mat_aruco{m.id}" group="4" contype="0" conaffinity="0"/>')

    boards = []
    for i, (bx, by, yaw) in enumerate(marker_boards(markers)):
        boards.append(
            f'<geom name="board{i}" type="box" pos="{bx:.3f} {by:.3f} 0.3" '
            f'euler="0 0 {yaw:.4f}" size="0.008 0.2 0.3" group="2" '
            f'rgba="0.75 0.75 0.72 1"/>')

    rocks = []
    for i, b in enumerate(boulders):
        rocks.append(
            f'<geom name="boulder{i}" type="ellipsoid" pos="{b.x:.3f} {b.y:.3f} 0" '
            f'size="{b.radius:.3f} {b.radius:.3f} {b.height:.3f}" group="2" '
            f'rgba="0.45 0.42 0.40 1" friction="{friction} 0.01 0.001"/>')

    wall_t = 0.05
    walls = [
        ('wall_south', LENGTH / 2, -wall_t, LENGTH / 2 + 2 * wall_t, wall_t),
        ('wall_north', LENGTH / 2, WIDTH + wall_t, LENGTH / 2 + 2 * wall_t, wall_t),
        ('wall_west', -wall_t, WIDTH / 2, wall_t, WIDTH / 2),
        ('wall_east', LENGTH + wall_t, WIDTH / 2, wall_t, WIDTH / 2),
    ]
    wall_xml = ''.join(
        f'<geom name="{n}" type="box" pos="{x:.3f} {y:.3f} {WALL_HEIGHT / 2}" '
        f'size="{hx:.3f} {hy:.3f} {WALL_HEIGHT / 2}" group="1" '
        f'rgba="0.70 0.85 0.95 0.18"/>' for n, x, y, hx, hy in walls)

    from arena import Layout
    layout = Layout()

    def outline(name, zone, rgba, z=0.03, w=0.02):
        """Painted boundary lines, raised clear of the furrows."""
        x0, x1, y0, y1 = zone.x_min, zone.x_max, zone.y_min, zone.y_max
        edges = [((x0 + x1) / 2, y0, (x1 - x0) / 2, w),
                 ((x0 + x1) / 2, y1, (x1 - x0) / 2, w),
                 (x0, (y0 + y1) / 2, w, (y1 - y0) / 2),
                 (x1, (y0 + y1) / 2, w, (y1 - y0) / 2)]
        return ''.join(
            f'<geom name="{name}_{k}" type="box" pos="{cx:.3f} {cy:.3f} {z}" '
            f'size="{hx:.3f} {hy:.3f} 0.002" group="4" contype="0" '
            f'conaffinity="0" rgba="{_fmt(rgba)}"/>'
            for k, (cx, cy, hx, hy) in enumerate(edges))
    decals = ''.join(outline(f'zone_{z.name}', z, (*z.rgba[:3], 0.95))
                     for z in layout.zones if z.name != 'obstacle')
    decals += outline('berm_target', layout.berm, (0.8, 0.1, 0.1, 0.95),
                      z=0.032)

    r = g['wheel_radius']
    half_w = g['wheel_width'] / 2.0
    wheels = []
    names = []
    for cx, cy, cz in g['wheel_centres']:
        name = ('f' if cx > 0 else 'r') + ('l' if cy > 0 else 'r')
        names.append(name)
        wheels.append(
            f'<body name="wheel_{name}" pos="{cx:.4f} {cy:.4f} {cz:.4f}">'
            f'<inertial pos="0 0 0" mass="0.25" diaginertia="6e-4 1e-3 6e-4"/>'
            # armature: the motor's rotor inertia reflected through its
            # gearbox. Without it a stiff speed loop on a bare 0.25 kg wheel
            # chatters against the sand and the rover hops, turning at a
            # quarter of the rate Coulomb friction predicts; with it,
            # flat-ground pivots match that prediction.
            f'<joint name="{name}" type="hinge" axis="0 1 0" damping="0.01" '
            f'armature="0.01"/>'
            f'<geom name="tyre_{name}" type="cylinder" zaxis="0 1 0" '
            f'size="{r:.4f} {half_w:.4f}" group="3" rgba="0 0 0 0" '
            f'friction="{friction} 0.02 0.002" condim="4" '
            f'solref="0.05 1" solimp="0.9 0.95 0.01"/>'
            f'<geom type="mesh" mesh="wheel" group="3" contype="0" '
            f'conaffinity="0" rgba="0.12 0.12 0.12 1"/>'
            f'</body>')

    lidar_c = g['lidar_centre']
    scan_z = g['lidar_top'] - SCAN_BELOW_TOP
    tilt = math.radians(lidar_tilt_deg)
    # Nose-down tilt is a positive rotation about the body's +y axis.
    lidar_quat = (math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0)
    sx, sy, syaw = start
    heights, half_x, half_y = sand
    rows, cols = heights.shape
    zmax = float(heights.max() - heights.min()) or 1e-3
    # hfield elevations run 0..zmax above the geom; shift so mean sand is z=0.
    sand_z = float(heights.min())
    chassis_z = 0.0

    actuators = ''.join(
        f'<velocity name="m_{n}" joint="{n}" kv="8.0" '
        f'forcerange="{-motor_torque} {motor_torque}"/>' for n in names)

    xml = f"""
<mujoco model="zane_arena">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="1280" offheight="960" azimuth="-90" elevation="-55"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="sand" type="2d" builtin="flat" rgb1="0.86 0.79 0.62"
             rgb2="0.8 0.72 0.55" mark="random" random="0.25" width="512" height="512"/>
    <material name="sand" texture="sand" texrepeat="12 7"/>
    <hfield name="sand" nrow="{rows}" ncol="{cols}"
            size="{half_x} {half_y} {zmax:.5f} 0.1"/>
    <mesh name="chassis" file="chassis.stl" inertia="shell"/>
    <mesh name="lidar" file="lidar.stl" inertia="shell"/>
    <mesh name="wheel" file="wheel.stl" inertia="shell"/>
    {''.join(marker_assets)}
  </asset>
  <worldbody>
    <light pos="4.5 2.5 6" dir="0 0 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <geom name="floor" type="hfield" hfield="sand"
          pos="{LENGTH / 2} {WIDTH / 2} {sand_z:.5f}" material="sand" group="0"
          friction="{friction} 0.02 0.002" solref="0.05 1"
          solimp="0.9 0.95 0.01"/>
    {wall_xml}
    {decals}
    {''.join(rocks)}
    {''.join(boards)}
    {''.join(marker_geoms)}
    <camera name="overview" pos="{LENGTH / 2} -1.7 7.4" xyaxes="1 0 0 0 0.85 0.53" fovy="55"/>
    <body name="rover" pos="{sx:.4f} {sy:.4f} {chassis_z + 0.002:.4f}" euler="0 0 {syaw:.5f}">
      <freejoint name="rover"/>
      <inertial pos="0 0 0.09" mass="{mass - 1.0}" diaginertia="0.10 0.08 0.15"/>
      <geom name="chassis_vis" type="mesh" mesh="chassis" group="3" contype="0"
            conaffinity="0" rgba="0.25 0.45 0.75 1"/>
      <geom name="lidar_vis" type="mesh" mesh="lidar" group="3" contype="0"
            conaffinity="0" rgba="0.15 0.15 0.15 1"/>
      <geom name="deck" type="box" pos="0.005 0 0.075" size="0.215 0.165 0.025"
            group="3" rgba="0 0 0 0"/>
      <geom name="lidar_col" type="cylinder" group="3" rgba="0 0 0 0"
            pos="{lidar_c[0]:.4f} 0 {(g['lidar_top'] + 0.096) / 2:.4f}"
            size="{g['lidar_radius']:.4f} {(g['lidar_top'] - 0.096) / 2:.4f}"/>
      <site name="imu" pos="0 0 0.1"/>
      <site name="lidar" pos="{lidar_c[0]:.4f} 0 {scan_z:.4f}" quat="{_fmt(lidar_quat)}"/>
      <camera name="front" pos="{g['x_max'] - 0.02:.4f} 0 0.13" xyaxes="0 -1 0 0 0 1"
              fovy="{camera_fovy}"/>
      <camera name="chase" pos="-1.6 0 1.1" xyaxes="0 -1 0 0.55 0 0.83" fovy="60"/>
      {''.join(wheels)}
    </body>
  </worldbody>
  <actuator>{actuators}</actuator>
  <sensor><gyro name="gyro" site="imu"/></sensor>
</mujoco>"""
    return xml, assets, names


def sand_data(heights):
    """Normalise heights to the 0..1 elevation data an hfield stores."""
    span = float(heights.max() - heights.min()) or 1e-3
    return ((heights - heights.min()) / span).astype(np.float32).ravel()


class Lidar:
    """RPLIDAR A1 in the laser frame, mounted yawed by ``yaw_offset``."""

    def __init__(self, model, beams=720, range_min=0.15, range_max=12.0,
                 noise=0.01, dropout=0.02, yaw_offset=math.pi, seed=0):
        """Precompute beam directions in the laser frame."""
        self.model = model
        self.beams = int(beams)
        self.range_min, self.range_max = float(range_min), float(range_max)
        self.noise, self.dropout = float(noise), float(dropout)
        self.angle_min = -math.pi
        self.increment = 2.0 * math.pi / self.beams
        # Laser angle a points along body angle a + yaw_offset.
        body_angles = (self.angle_min + np.arange(self.beams) * self.increment
                       + yaw_offset)
        self._local = np.column_stack((np.cos(body_angles), np.sin(body_angles),
                                       np.zeros(self.beams)))
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'lidar')
        # Sand and rocks only. Group 1 is the glass walls: the laser passes
        # straight through them, so the planner never sees a wall.
        self._groups = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
        self._geomid = np.zeros(self.beams, dtype=np.int32)
        self._dist = np.zeros(self.beams, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def scan(self, data):
        """One revolution of ranges, inf where nothing returned."""
        origin = data.site_xpos[self.site].copy()
        rot = data.site_xmat[self.site].reshape(3, 3)
        vec = (self._local @ rot.T).ravel()
        mujoco.mj_multiRay(self.model, data, origin, vec, self._groups, 1, -1,
                           self._geomid, self._dist, None, self.beams,
                           self.range_max)
        ranges = self._dist.copy()
        miss = (self._geomid < 0) | (ranges < 0)
        ranges = ranges * (1.0 + self.rng.normal(0.0, self.noise, self.beams))
        drop = self.rng.random(self.beams) < self.dropout
        ranges[miss | drop | (ranges > self.range_max)] = np.inf
        ranges[ranges < self.range_min] = np.inf
        return ranges, self._geomid.copy()


class Gyro:
    """The MPU6050's z-rate, as imu_node integrates it.

    Bias is what survives the startup calibration: imu_node averages the
    stationary rate for a couple of seconds, which leaves a residual of a few
    hundredths of a degree per second, not the raw chip offset.
    """

    def __init__(self, model, bias_deg_s=0.03, noise_deg_s=0.05, seed=0):
        """Draw a residual bias for this episode."""
        rng = np.random.default_rng(seed + 101)
        self.bias = math.radians(bias_deg_s) * rng.choice([-1.0, 1.0])
        self.noise = math.radians(noise_deg_s)
        self.rng = rng
        self.adr = model.sensor_adr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'gyro')]
        self.yaw = 0.0

    def update(self, data, dt):
        """Integrate one step and return the yaw imu_node would publish."""
        rate = data.sensordata[self.adr + 2]
        self.yaw += (rate + self.bias + self.rng.normal(0.0, self.noise)) * dt
        self.yaw = (self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        return self.yaw


class World:
    """One episode's model, data, sensors and the scoring monitors."""

    def __init__(self, boulders, markers, start, seed=0, lidar_tilt_deg=0.0,
                 camera=True, camera_size=(640, 480), camera_fovy=50.0,
                 lidar_kwargs=None, gyro_kwargs=None, rolling_resistance=0.15,
                 sand_kwargs=None, friction=0.55):
        """Compile the model, lay the sand, and set up sensors."""
        sand = sand_heightfield(np.random.default_rng(seed + 303),
                                **(sand_kwargs or {}))
        xml, assets, wheel_names = build_xml(boulders, markers, start,
                                             lidar_tilt_deg=lidar_tilt_deg,
                                             camera_fovy=camera_fovy,
                                             friction=friction, sand=sand)
        self.xml = xml
        self.model = mujoco.MjModel.from_xml_string(xml, assets)
        self.model.hfield_data[:] = sand_data(sand[0])
        self.sand = sand
        self.data = mujoco.MjData(self.model)
        self.boulders = boulders
        self.markers = markers
        self.wheel_names = wheel_names
        self.geometry = load_geometry()
        self.lidar = Lidar(self.model, seed=seed, **(lidar_kwargs or {}))
        self.gyro = Gyro(self.model, seed=seed, **(gyro_kwargs or {}))
        self.camera_fovy = camera_fovy
        self.camera_size = camera_size
        self._renderer = None
        self.camera_enabled = camera

        m = self.model
        self.rover_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'rover')
        rover_bodies = {self.rover_body} | {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'wheel_{n}')
            for n in wheel_names}
        self.rover_geoms = {i for i in range(m.ngeom)
                            if m.geom_bodyid[i] in rover_bodies}
        self.boulder_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f'boulder{i}'): i
            for i in range(len(boulders))}
        self.wall_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n): n
            for n in ('wall_south', 'wall_north', 'wall_west', 'wall_east')}
        self.board_geoms = {i for i in range(m.ngeom)
                            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
                                or '').startswith('board')}
        # side of each wheel actuator: 0 left, 1 right
        self._act_side = [0 if n.endswith('l') else 1 for n in wheel_names]
        self.wheel_radius = self.geometry['wheel_radius']
        self.rolling_resistance = float(rolling_resistance)
        self._wheel_bodies = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'wheel_{n}')
            for n in wheel_names]
        self._tyre_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f'tyre_{n}'): k
            for k, n in enumerate(wheel_names)}
        self._floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self._force6 = np.zeros(6)
        weight = float(self.model.body_mass.sum()) * 9.81
        self._load = [weight / len(wheel_names)] * len(wheel_names)
        self._settle_on_sand(start)

        #: Distinct contact events, for the scoring (-30 per rock, -50 per wall).
        self.touched_boulders = set()
        self.wall_hits = 0
        self.board_hits = 0
        self._in_wall_contact = False
        self._in_board_contact = False

    # ----------------------------------------------------------- state
    @property
    def time(self):
        """Simulated seconds."""
        return float(self.data.time)

    def pose(self):
        """True (x, y, yaw) of the rover's body origin."""
        q = self.data.qpos
        w, x, y, z = q[3:7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float(q[0]), float(q[1]), yaw

    def tilt(self):
        """Roll/pitch magnitude in radians -- a flipped rover is a failed run."""
        w, x, y, z = self.data.qpos[3:7]
        up_z = 1 - 2 * (x * x + y * y)
        return math.acos(max(-1.0, min(1.0, up_z)))

    # ----------------------------------------------------------- stepping
    def step(self, left_speed, right_speed, duration):
        """Hold wheel surface speeds for ``duration`` s of physics."""
        m, d = self.model, self.data
        omega = (left_speed / self.wheel_radius, right_speed / self.wheel_radius)
        for i, side in enumerate(self._act_side):
            d.ctrl[i] = omega[side]
        steps = max(1, int(round(duration / m.opt.timestep)))
        for _ in range(steps):
            self._apply_rolling_resistance()
            mujoco.mj_step(m, d)
            self._check_contacts()

    def _settle_on_sand(self, start):
        """Drop the rover onto the sand under it and let it come to rest."""
        heights, half_x, half_y = self.sand
        rows, cols = heights.shape
        col = int(round((start[0] - LENGTH / 2 + half_x) / (2 * half_x) * (cols - 1)))
        row = int(round((start[1] - WIDTH / 2 + half_y) / (2 * half_y) * (rows - 1)))
        patch = heights[max(0, row - 12):row + 13, max(0, col - 12):col + 13]
        self.data.qpos[2] = float(patch.max()) + 0.01
        mujoco.mj_forward(self.model, self.data)
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _apply_rolling_resistance(self):
        """Compaction drag: Crr x each tyre's normal load, against its travel.

        Applied at the wheel centre, opposing the wheel's velocity over the
        ground. Pivots feel it too, which is much of why skid steering on
        sand is slow to turn.
        """
        m, d = self.model, self.data
        d.xfrc_applied[self._wheel_bodies] = 0.0
        if self.rolling_resistance <= 0.0:
            return
        load = [0.0] * len(self._wheel_bodies)
        for i in range(d.ncon):
            c = d.contact[i]
            k = self._tyre_geoms.get(c.geom1, self._tyre_geoms.get(c.geom2))
            if k is None or self._floor not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(m, d, i, self._force6)
            load[k] += abs(self._force6[0])
        # The solver's instantaneous contact force is noisy step to step;
        # sand's drag answers to the load the wheel is carrying, so filter it
        # (0.1 s) before it becomes a force.
        alpha = min(1.0, m.opt.timestep / 0.1)
        for k in range(len(load)):
            self._load[k] += alpha * (load[k] - self._load[k])
        for k, body in enumerate(self._wheel_bodies):
            if self._load[k] <= 0.5:
                continue
            # Axle velocity from the chassis' rigid motion: the free joint's
            # linear velocity is world-frame, its angular velocity body-frame.
            # Only the component along the direction the tyre rolls is
            # resisted: sideways scrub is already contact friction, and
            # counting it twice would make every pivot look worse than sand
            # really makes it.
            rot = d.xmat[self.rover_body].reshape(3, 3)
            omega = rot @ d.qvel[3:6]
            arm = d.xpos[body] - d.xpos[self.rover_body]
            vel = d.qvel[0:3] + np.cross(omega, arm)
            heading = rot[:, 0]
            along = vel[0] * heading[0] + vel[1] * heading[1]
            if abs(along) < 1e-3:
                continue
            drag = -math.copysign(self.rolling_resistance * self._load[k], along)
            d.xfrc_applied[body, 0] = drag * heading[0]
            d.xfrc_applied[body, 1] = drag * heading[1]

    def _check_contacts(self):
        d = self.data
        wall_now = board_now = False
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            if a in self.rover_geoms:
                other = b
            elif b in self.rover_geoms:
                other = a
            else:
                continue
            if other in self.boulder_geoms:
                self.touched_boulders.add(self.boulder_geoms[other])
            elif other in self.wall_geoms:
                wall_now = True
            elif other in self.board_geoms:
                board_now = True
        if wall_now and not self._in_wall_contact:
            self.wall_hits += 1
        if board_now and not self._in_board_contact:
            self.board_hits += 1
        self._in_wall_contact = wall_now
        self._in_board_contact = board_now

    # ----------------------------------------------------------- camera
    @property
    def renderer(self):
        """Offscreen renderer, created on first use."""
        if self._renderer is None:
            w, h = self.camera_size
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        return self._renderer

    def render(self, camera, size):
        """RGB frame from any camera at any size (renderers are cached)."""
        cache = self.__dict__.setdefault('_renderers', {})
        if size not in cache:
            cache[size] = mujoco.Renderer(self.model, height=size[1],
                                          width=size[0])
        r = cache[size]
        option = mujoco.MjvOption()
        option.geomgroup[:] = 1
        r.update_scene(self.data, camera=camera, scene_option=option)
        return r.render()

    def camera_image(self, camera='front'):
        """RGB frame from a named camera."""
        r = self.renderer
        option = mujoco.MjvOption()
        option.geomgroup[:] = 1          # MuJoCo hides groups 3-5 by default
        r.update_scene(self.data, camera=camera, scene_option=option)
        return r.render()

    def camera_intrinsics(self):
        """Pinhole K for the front camera, from its field of view.

        On the rover this comes from a checkerboard calibration instead.
        """
        w, h = self.camera_size
        f = (h / 2.0) / math.tan(math.radians(self.camera_fovy) / 2.0)
        return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])

    def camera_mount(self):
        """Front camera position in the body frame, and its forward axis."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, 'front')
        return self.model.cam_pos[cid].copy()

    def clearance_to_boulders(self):
        """Smallest gap between the true body rectangle and any rock rim."""
        x, y, yaw = self.pose()
        g = self.geometry
        best = float('inf')
        c, s = math.cos(yaw), math.sin(yaw)
        for b in self.boulders:
            dx, dy = b.x - x, b.y - y
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            ex = max(g['x_min'] - lx, 0.0, lx - g['x_max'])
            ey = max(g['y_min'] - ly, 0.0, ly - g['y_max'])
            best = min(best, math.hypot(ex, ey) - b.radius)
        return best

    def close(self):
        """Release the GL context."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        for r in self.__dict__.pop('_renderers', {}).values():
            r.close()

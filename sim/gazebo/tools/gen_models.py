#!/usr/bin/env python3
"""Generate the rover model, the marker board and the worlds for Gazebo.

    python sim/gazebo/tools/gen_models.py          (from the repo root)

Writes into sim/gazebo/zane_gazebo/:

  models/zane_rover/       the rover: CAD visuals, measured body, sensors,
                           motors (JointController = the OG555's torque line)
  models/aruco_board/      the marker board: ArUco 4X4_50 id 0, 180 mm, on A4
  worlds/marker_course.sdf the course of drives 11-13, rebuilt from drive 12's
                           first LiDAR scan (test/data/drive12_start.json)
  worlds/marker_course.json  where the board and every block are, for the
                           run monitor
  worlds/flat_floor.sdf    the rover alone on the floor, for tools/calibrate.py

GEOMETRY. The body is the operator's tape measurement (2026-10-25): 51 cm
long, 46 cm across the wheels, the LiDAR on the centre line 30 cm behind the
front and 21 cm from the back -- the same numbers the planner uses
(rover_params.yaml: length 0.42 + front_extra 0.09, width 0.46). The wheels
are the CAD's (131 mm tyres 59 mm wide, wheelbase 0.38 m) inside that
envelope: the back tyres' edges at the back, the front tyres' at the front.
The CAD meshes are only the look.

NO EXCAVATOR (2026-11-05). The old bucket, which sat between the front
tyres with its lip level with them, its servo, and the brackets that held
it are gone from this model: a team-mate is designing the new excavation
mechanism. The outline does not change -- the front tyres reach the same
51 cm -- so the planner's footprint still fits. The webcam keeps its place
(rover_params camera_x 0.30) on a short bracket off the deck's front edge.

MASS. 3.38 kg: sim/arena3d.py's itemised estimate (Pi, LiDAR, webcam, 6S
3500 mAh pack, ESC, buck, wiring, four OG555, deck; 0.15 kg a wheel) less
the 60 kg-cm servo (0.18) and the bucket (0.15). Nobody has weighed the
rover yet.
"""
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
PKG = os.path.join(REPO, 'sim', 'gazebo', 'zane_gazebo')
ASSETS = os.path.join(REPO, 'sim', 'assets', 'rover_v2')
COURSE = os.path.join(REPO, 'src', 'rover_obstacle_avoidance', 'test', 'data',
                      'drive12_start.json')
DATA = os.path.join(REPO, 'src', 'rover_obstacle_avoidance', 'test', 'data')
# the lab block course of 2026-11-06, one world per real start scan
LABS = {'lab_course': os.path.join(DATA, 'lab1_start.json'),     # drive 1
        'lab_course4': os.path.join(DATA, 'lab4_start.json')}    # drive 4

sys.path.insert(0, PKG)
from zane_gazebo.esc_model import MOTOR, WHEEL_RADIUS  # noqa: E402

# ------------------------------------------------------------------ the body
# Model frame: x forward (camera end), y left, z up; origin on the floor
# under the LiDAR's spin axis -- base_link, as in the rover's own TF tree.
# 2026-12-04 rover (operator's ROVER(Assembly).stl, sim/assets/rover_v4): the
# origin is on the sand under the deck's centre. Wheels 265 mm x 102 mm at
# +-186.9 mm along, +-211.2 mm across; deck 430 x 330 mm, 183 mm up; bucket
# on two arms at the front reaches 366 mm ahead of the centre.
BACK = -0.319                   # m, the rear tyres' edge
FRONT = 0.319                   # m, the front tyres' edge (bucket: 0.366)
TRACK = 0.4224                  # m, wheel centre to centre
WHEEL_WIDTH = 0.102
WHEELBASE = 0.3738
REAR_AXLE = -WHEELBASE / 2
FRONT_AXLE = WHEELBASE / 2
WHEELS = {'fl': (FRONT_AXLE, TRACK / 2), 'fr': (FRONT_AXLE, -TRACK / 2),
          'rl': (REAR_AXLE, TRACK / 2), 'rr': (REAR_AXLE, -TRACK / 2)}
BODY_STL = os.path.join(REPO, 'sim', 'assets', 'rover_v4', 'rover_assembly.stl')
STL_FLOOR = -0.1831             # m: the STL's z of the sand (wheel bottoms)
DECK_Z = 0.1831                 # deck underside above the sand
HALF_WIDTH = 0.2625             # tyre outside to the centre line

LIDAR_Z = 0.25                  # the sensor mast on the deck (not used: no LiDAR)
# Webcam (Lenovo FHD) at the front, centred. Re-mounted and fixed rigidly
# 2026-11-06, measured from the LiDAR (paver blocks at known distances, their
# feet and middles in a standing-still frame): lens 13.4 cm up, looking 11 deg
# DOWN, turned 1 deg right -- rover_params camera_height / camera_pitch_deg /
# camera_yaw_deg.
# Tilt hinge locked after it moved (evening): 3.5 deg down, 0.5 deg left.
# 2026-12-04: where the webcam sits on the new rover is not decided; the
# bucket's lift arms block a lens low at the deck's front, so this places
# it on a mast at the deck front, 30 cm up, 20 deg down. Keep it equal to
# rover_params camera_x / camera_height / camera_pitch_deg until fitted.
CAMERA = dict(x=0.215, y=0.0, z=0.30, pitch_up=math.radians(-20.0),
              yaw=0.0, fx=690.0, width=1280, height=720)
IMU_POSE = (0.0, 0.0, 0.19)     # GY-521 on the deck; only its axes matter
DECK_FRONT = 0.215              # the deck's front edge

MASS_CHASSIS = 2.96             # estimate: not weighed yet
MASS_WHEEL = 0.15
COM = (0.03, 0.0, 0.17)         # estimate: the bucket and arms are at the front

ROVER_FLAGS = 0x2               # rover visuals: hidden from its own sensors
SENSOR_MASK = 0x1               # what the LiDAR and webcam render


def body_mesh(src, dst):
    """The rover STL without its four wheels (they are drawn on the spinning
    wheel links): every connected part spanning more than 0.25 m in two
    directions is a 265 mm tyre and is left out."""
    import struct
    data = open(src, 'rb').read()
    count = struct.unpack('<I', data[80:84])[0]
    tris = np.frombuffer(data[84:84 + count * 50], dtype=np.dtype(
        [('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    corners = tris['v'].reshape(-1, 3, 3)
    _, ids = np.unique(np.round(corners.reshape(-1, 3), 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    parent = list(range(int(ids.max()) + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in ids:
        root = find(a)
        parent[find(b)] = root
        parent[find(c)] = find(root)
    roots = np.array([find(i) for i in ids[:, 0]])
    keep = np.ones(len(roots), bool)
    for r in np.unique(roots):
        part = corners[roots == r].reshape(-1, 3)
        size = part.max(0) - part.min(0)
        if np.sum(size > 250.0) >= 2:
            keep &= roots != r
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as out:
        out.write(b'zane rover body (wheels removed)'.ljust(80, b' '))
        out.write(struct.pack('<I', int(keep.sum())))
        out.write(tris[keep].tobytes())
    return int(keep.sum()), int((~keep).sum())


def trim_frame(src, dst, deck_edge=0.2155):
    """Copy the CAD frame mesh without the old bucket brackets.

    The brackets (Body13/14 of the CAD) are separate solids that reach past
    the deck's front edge; every connected piece of the mesh with a vertex
    beyond ``deck_edge`` (CAD x, metres) is left out. sim/assets/rover_v2 is
    not touched: the MuJoCo simulator still uses it."""
    import struct
    data = open(src, 'rb').read()
    count = struct.unpack('<I', data[80:84])[0]
    tris = np.frombuffer(data[84:84 + count * 50], dtype=np.dtype(
        [('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    corners = tris['v'].reshape(-1, 3, 3)
    _, ids = np.unique(np.round(corners.reshape(-1, 3), 6), axis=0,
                       return_inverse=True)
    ids = ids.reshape(-1, 3)
    parent = list(range(int(ids.max()) + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in ids:
        root = find(a)
        parent[find(b)] = root
        parent[find(c)] = find(root)
    roots = np.array([find(i) for i in ids[:, 0]])
    beyond = set(roots[corners[:, :, 0].max(1) > deck_edge].tolist())
    keep = np.array([r not in beyond for r in roots.tolist()])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as out:
        out.write(b'zane frame without the old bucket brackets'.ljust(80, b' '))
        out.write(struct.pack('<I', int(keep.sum())))
        out.write(tris[keep].tobytes())
    return int(keep.sum()), int((~keep).sum())


def fmt(*values):
    return ' '.join(f'{v:.6g}' for v in values)


def box_inertia(mass, x, y, z):
    return (mass / 12.0 * (y * y + z * z), mass / 12.0 * (x * x + z * z),
            mass / 12.0 * (x * x + y * y))


def tyre_geometry():
    """The tyre's collision shape: a ball of the tyre's radius, which meets
    triangle-mesh terrain (craters, the tilled relief) cleanly -- a cylinder
    on sloped mesh facets stopped the rover pivoting at all (2026-11-05).
    esc_calibration.yaml's tyre is fitted with it. ZANE_TYRE=cylinder: the
    old shape (its fit: mu_lateral 0.46, slip_longitudinal 0.64)."""
    if os.environ.get('ZANE_TYRE', 'sphere') == 'sphere':
        return f'<sphere><radius>{WHEEL_RADIUS}</radius></sphere>'
    return (f'<cylinder><radius>{WHEEL_RADIUS}</radius>'
            f'<length>{WHEEL_WIDTH}</length></cylinder>')


def tyre_surface(mu_lateral, mu_longitudinal):
    # fdir1 is the axle (the wheel link's z). DART applies mu along fdir1
    # and mu2 across it, so mu is the tyre's sideways grip and mu2 its grip
    # along the direction of rolling.
    return f"""
        <surface>
          <friction>
            <ode>
              <mu>{mu_lateral:.4g}</mu>
              <mu2>{mu_longitudinal:.4g}</mu2>
              <fdir1>0 0 1</fdir1>
            </ode>
          </friction>
        </surface>"""


def rover_sdf(tyre):
    """The rover model. ``tyre`` holds the calibrated contact parameters."""
    kx, ky, kz = box_inertia(MASS_CHASSIS, 0.42, 0.40, 0.10)
    wheel_axle = (MASS_WHEEL * WHEEL_RADIUS ** 2 / 2.0
                  + MOTOR['armature'])        # the rotor, through 20:1
    # The rotor's inertia is the motor's, not the wheel's, so on its own it
    # breaks the rule a rigid body's moments obey (ixx + iyy >= izz) and
    # Gazebo refuses the link. The cross moments are raised just enough;
    # that adds ~2 % to the rover's yaw inertia.
    wheel_cross = max(MASS_WHEEL * (3 * WHEEL_RADIUS ** 2 + WHEEL_WIDTH ** 2)
                      / 12, wheel_axle / 2.0 * 1.01)

    def mesh_visual(name, mesh, x=0.0, y=0.0, z=0.0, roll=0.0, yaw=0.0,
                    colour='0.7 0.7 0.7 1', folder='meshes', scale=1.0):
        return f"""
      <visual name="{name}">
        <pose>{fmt(x, y, z, roll, 0, yaw)}</pose>
        <geometry><mesh><uri>model://zane_rover/{folder}/{mesh}.stl</uri><scale>{fmt(scale, scale, scale)}</scale></mesh></geometry>
        <material><diffuse>{colour}</diffuse><ambient>{colour}</ambient></material>
        <visibility_flags>{ROVER_FLAGS}</visibility_flags>
      </visual>"""

    # the STL is in mm, y forward, x right: turned -90 deg about z
    chassis_visuals = mesh_visual('body', 'rover_body', 0, 0, -STL_FLOOR, yaw=-math.pi / 2,
                                  colour='0.25 0.45 0.3 1', folder='body', scale=0.001)
    cam_roll_free = f'{fmt(CAMERA["x"], CAMERA["y"], CAMERA["z"], 0, -CAMERA["pitch_up"], CAMERA["yaw"])}'
    hfov = 2.0 * math.atan(CAMERA['width'] / 2.0 / CAMERA['fx'])

    def wheel(name):
        x, y = WHEELS[name]
        side = 'left' if y > 0 else 'right'
        return f"""
    <link name="wheel_{name}">
      <!-- z along the axle (+y of the rover) -->
      <pose>{fmt(x, y, WHEEL_RADIUS, -math.pi / 2, 0, 0)}</pose>
      <inertial>
        <mass>{MASS_WHEEL}</mass>
        <inertia><ixx>{wheel_cross:.4e}</ixx><iyy>{wheel_cross:.4e}</iyy><izz>{wheel_axle:.4e}</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="tyre_col">
        <geometry>{tyre_geometry()}</geometry>{tyre_surface(tyre['mu_lateral'], tyre['mu_longitudinal'])}
      </collision>
      <visual name="tyre">
        <geometry><cylinder><radius>{WHEEL_RADIUS}</radius><length>{WHEEL_WIDTH}</length></cylinder></geometry>
        <material><diffuse>0.08 0.08 0.08 1</diffuse><ambient>0.08 0.08 0.08 1</ambient></material>
        <visibility_flags>{ROVER_FLAGS}</visibility_flags>
      </visual>
    </link>
    <joint name="wheel_{name}_joint" type="revolute">
      <parent>base_link</parent>
      <child>wheel_{name}</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>-1e16</lower><upper>1e16</upper></limit>
        <!-- the gearbox: the OG555's no-load current times its kt -->
        <dynamics><friction>{MOTOR['friction']:.4f}</friction><damping>{tyre['joint_damping']:.4g}</damping></dynamics>
      </axis>
    </joint>
    <!-- the {side} ESC channel; tau = p_gain (target - omega), the motor's own line -->
    <plugin filename="gz-sim-joint-controller-system" name="gz::sim::systems::JointController">
      <joint_name>wheel_{name}_joint</joint_name>
      <topic>/zane/esc/{side}</topic>
      <use_force_commands>true</use_force_commands>
      <p_gain>{MOTOR['stiffness']:.5f}</p_gain>
      <i_gain>0</i_gain>
      <d_gain>0</d_gain>
      <cmd_max>{MOTOR['torque_limit']:.3f}</cmd_max>
      <cmd_min>{-MOTOR['torque_limit']:.3f}</cmd_min>
    </plugin>"""

    return f"""<?xml version="1.0"?>
<!-- Generated by sim/gazebo/tools/gen_models.py: edit that, not this. -->
<sdf version="1.9">
  <model name="zane_rover">
    <link name="base_link">
      <inertial>
        <pose>{fmt(*COM, 0, 0, 0)}</pose>
        <mass>{MASS_CHASSIS:.3f}</mass>
        <inertia><ixx>{kx:.4f}</ixx><iyy>{ky:.4f}</iyy><izz>{kz:.4f}</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <!-- collisions: the measured body -->
      <collision name="deck_col">
        <pose>{fmt(0, 0, DECK_Z - 0.015, 0, 0, 0)}</pose>
        <geometry><box><size>0.43 0.33 0.04</size></box></geometry>
      </collision>
      <collision name="lidar_col">
        <pose>{fmt(0, 0, DECK_Z + 0.046, 0, 0, 0)}</pose>
        <geometry><cylinder><radius>0.0411</radius><length>0.083</length></cylinder></geometry>
      </collision>
      <collision name="webcam_col">
        <pose>{fmt(CAMERA['x'] - 0.015, 0, CAMERA['z'], 0, 0, 0)}</pose>
        <geometry><box><size>0.03 0.09 0.03</size></box></geometry>
      </collision>
      {chassis_visuals}
      <visual name="webcam_case">
        <pose>{fmt(CAMERA['x'] - 0.016, 0, CAMERA['z'], 0, -CAMERA['pitch_up'], CAMERA['yaw'])}</pose>
        <geometry><box><size>0.028 0.09 0.03</size></box></geometry>
        <material><diffuse>0.05 0.05 0.05 1</diffuse><ambient>0.05 0.05 0.05 1</ambient></material>
        <visibility_flags>{ROVER_FLAGS}</visibility_flags>
      </visual>
      <visual name="webcam_bracket">
        <pose>{fmt((DECK_FRONT - 0.01 + CAMERA['x'] - 0.015) / 2, 0, 0.1, 0, 0, 0)}</pose>
        <geometry><box><size>{fmt(CAMERA['x'] - 0.005 - DECK_FRONT, 0.03, 0.006)}</size></box></geometry>
        <material><diffuse>0.6 0.6 0.62 1</diffuse><ambient>0.6 0.6 0.62 1</ambient></material>
        <visibility_flags>{ROVER_FLAGS}</visibility_flags>
      </visual>
      <visual name="webcam_mast">
        <pose>{fmt(CAMERA['x'] - 0.02, 0, (CAMERA['z'] + 0.09) / 2, 0, 0, 0)}</pose>
        <geometry><cylinder><radius>0.005</radius><length>{CAMERA['z'] - 0.105:.3f}</length></cylinder></geometry>
        <material><diffuse>0.6 0.6 0.62 1</diffuse><ambient>0.6 0.6 0.62 1</ambient></material>
        <visibility_flags>{ROVER_FLAGS}</visibility_flags>
      </visual>

      <!-- RPLIDAR A1, mounted turned 180 deg: this frame is the 'laser' frame -->
      <sensor name="rplidar" type="gpu_lidar">
        <pose>{fmt(0, 0, LIDAR_Z, 0, 0, math.pi)}</pose>
        <topic>/zane/lidar/scan</topic>
        <update_rate>40</update_rate>
        <always_on>true</always_on>
        <lidar>
          <scan>
            <horizontal><samples>1440</samples><resolution>1</resolution>
              <min_angle>{-math.pi:.6f}</min_angle><max_angle>{math.pi:.6f}</max_angle></horizontal>
            <vertical><samples>1</samples><resolution>1</resolution>
              <min_angle>0</min_angle><max_angle>0</max_angle></vertical>
          </scan>
          <range><min>0.05</min><max>16.0</max><resolution>0.001</resolution></range>
          <visibility_mask>{SENSOR_MASK}</visibility_mask>
        </lidar>
      </sensor>

      <!-- Lenovo FHD webcam: fx 690 px at 1280 wide (measured), so ~86 deg -->
      <sensor name="webcam" type="camera">
        <pose>{cam_roll_free}</pose>
        <topic>/zane/camera/image</topic>
        <update_rate>15</update_rate>
        <always_on>true</always_on>
        <camera>
          <horizontal_fov>{hfov:.5f}</horizontal_fov>
          <image><width>{CAMERA['width']}</width><height>{CAMERA['height']}</height><format>R8G8B8</format></image>
          <clip><near>0.02</near><far>40</far></clip>
          <noise><type>gaussian</type><mean>0</mean><stddev>0.007</stddev></noise>
          <visibility_mask>{SENSOR_MASK}</visibility_mask>
        </camera>
      </sensor>

      <!-- GY-521: the true body rate; zane_gazebo/mpu6050_sim makes it the chip's -->
      <sensor name="mpu6050" type="imu">
        <pose>{fmt(*IMU_POSE, 0, 0, 0)}</pose>
        <topic>/zane/imu</topic>
        <update_rate>200</update_rate>
        <always_on>true</always_on>
      </sensor>
    </link>
{''.join(wheel(n) for n in ('fl', 'fr', 'rl', 'rr'))}

    <!-- Tyre slip: a tyre pushing with force F slips by slip_compliance * F/N
         of its rolling speed (N its share of the weight). Rolling straight
         it hardly pushes; pivoting it pushes hard and slips, as on the floor. -->
    <plugin filename="gz-sim-wheel-slip-system" name="gz::sim::systems::WheelSlip">{''.join(f'''
      <wheel link_name="wheel_{n}">
        <slip_compliance_lateral>{tyre.get('slip_lateral', 0.0):.4g}</slip_compliance_lateral>
        <slip_compliance_longitudinal>{tyre.get('slip_longitudinal', 0.0):.4g}</slip_compliance_longitudinal>
        <wheel_normal_force>{(MASS_CHASSIS + 4 * MASS_WHEEL) * 9.81 / 4:.3f}</wheel_normal_force>
        <wheel_radius>{WHEEL_RADIUS}</wheel_radius>
      </wheel>''' for n in ('fl', 'fr', 'rl', 'rr'))}
    </plugin>
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <odom_frame>odom</odom_frame>
      <robot_base_frame>base_link</robot_base_frame>
      <odom_topic>/zane/ground_truth</odom_topic>
      <odom_publish_frequency>50</odom_publish_frequency>
      <dimensions>3</dimensions>
    </plugin>
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
      <topic>/zane/joint_states</topic>
    </plugin>
  </model>
</sdf>
"""


# ------------------------------------------------------------- the board
BOARD = dict(width=0.31, height=0.45, thickness=0.03,
             marker_centre_z=0.30, page=(0.210, 0.297), marker=0.180)


def marker_png(path, px_per_mm=5):
    """An A4 page with ArUco 4X4_50 id 0, 180 mm, as docs/markers prints it."""
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = int(BOARD['marker'] * 1000 * px_per_mm)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        marker = cv2.aruco.generateImageMarker(dictionary, 0, side)
    else:
        marker = cv2.aruco.drawMarker(dictionary, 0, side)
    w = int(BOARD['page'][0] * 1000 * px_per_mm)
    h = int(BOARD['page'][1] * 1000 * px_per_mm)
    page = np.full((h, w), 255, dtype=np.uint8)
    top, left = (h - side) // 2, (w - side) // 2
    page[top:top + side, left:left + side] = marker
    cv2.imwrite(path, page)


def page_obj(path):
    """The A4 sheet as a quad facing -x, the image the right way round."""
    w, h = BOARD['page'][0] / 2, BOARD['page'][1] / 2
    with open(path, 'w') as out:
        out.write('# A4 page facing -x; generated by gen_models.py\n'
                  'mtllib page.mtl\n'
                  f'v 0 {w} {-h}\nv 0 {-w} {-h}\nv 0 {-w} {h}\nv 0 {w} {h}\n'
                  'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn -1 0 0\n'
                  'usemtl page\nf 1/1/1 2/2/1 3/3/1 4/4/1\n')
    with open(os.path.join(os.path.dirname(path), 'page.mtl'), 'w') as out:
        out.write('newmtl page\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\n'
                  'map_Kd aruco_4x4_50_id0.png\n')


def board_sdf(page_offset):
    """The board; the page sits ``page_offset`` m to the left of its middle."""
    b = BOARD
    return f"""<?xml version="1.0"?>
<!-- Generated by sim/gazebo/tools/gen_models.py. Origin: floor, middle of the
     board's front face; the face looks along -x. -->
<sdf version="1.9">
  <model name="aruco_board">
    <static>true</static>
    <link name="board">
      <collision name="board">
        <pose>{fmt(b['thickness'] / 2, 0, b['height'] / 2, 0, 0, 0)}</pose>
        <geometry><box><size>{fmt(b['thickness'], b['width'], b['height'])}</size></box></geometry>
      </collision>
      <visual name="board">
        <pose>{fmt(b['thickness'] / 2, 0, b['height'] / 2, 0, 0, 0)}</pose>
        <geometry><box><size>{fmt(b['thickness'], b['width'], b['height'])}</size></box></geometry>
        <material><diffuse>0.62 0.5 0.36 1</diffuse><ambient>0.62 0.5 0.36 1</ambient></material>
      </visual>
      <visual name="marker_page">
        <pose>{fmt(-0.0008, page_offset, b['marker_centre_z'], 0, 0, 0)}</pose>
        <geometry><mesh><uri>model://aruco_board/meshes/page.obj</uri></mesh></geometry>
        <material>
          <diffuse>1 1 1 1</diffuse><ambient>1 1 1 1</ambient><specular>0 0 0 1</specular>
          <pbr><metal>
            <albedo_map>model://aruco_board/meshes/aruco_4x4_50_id0.png</albedo_map>
            <metalness>0</metalness><roughness>1</roughness>
          </metal></pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


# ------------------------------------------------------------- the course
def surfaces(points, link=0.06):
    """test/course_sim.surfaces: runs of points joined by steps <= link."""
    points = np.asarray(points, dtype=float)
    order = np.argsort(np.arctan2(points[:, 1], points[:, 0]))
    points = points[order]
    groups, current = [], [points[0]]
    for point in points[1:]:
        if math.hypot(*(point - current[-1])) <= link:
            current.append(point)
        else:
            groups.append(np.array(current))
            current = [point]
    groups.append(np.array(current))
    return groups


def simplify(line, tolerance=0.01):
    """test/course_sim._simplify (Douglas-Peucker)."""
    if len(line) < 3:
        return line
    start, end = line[0], line[-1]
    chord = end - start
    length = math.hypot(*chord)
    if length < 1e-9:
        offsets = np.hypot(*(line - start).T)
    else:
        offsets = np.abs(chord[0] * (line[:, 1] - start[1])
                         - chord[1] * (line[:, 0] - start[0])) / length
    worst = int(np.argmax(offsets))
    if offsets[worst] <= tolerance:
        return np.array([start, end])
    left = simplify(line[:worst + 1], tolerance)
    right = simplify(line[worst:], tolerance)
    return np.vstack((left[:-1], right))


def course():
    """The course as boxes, and the board's pose, from drive 12's scan.

    Every surface the LiDAR saw becomes a solid as in test/course_sim.solids:
    its face, simplified to 1 cm, with 10 cm of depth behind it. Surfaces
    narrower than the board (paver blocks, the odd chair leg) stand 20 cm
    tall -- above the 15 cm scan plane, below the camera's line over them
    -- and wider ones (walls, furniture) 60 cm.

    The board is the surface the camera's line of sight meets. drive12's
    note records that line at -2.60 deg, before the camera's 3.9 deg
    mounting yaw was found; corrected (+1.3 deg) it meets the board's middle
    as the LiDAR saw it, so the marker goes there. The board's right end was
    hidden from the LiDAR by a row-2 block; it is drawn 0.31 m wide, as
    drive 10 measured it.
    """
    with open(COURSE) as handle:
        data = json.load(handle)
    points = np.asarray(data['points'], dtype=float)
    groups = surfaces(points)
    noted = np.asarray(data['marker'])
    board_index = min(range(len(groups)), key=lambda i: np.min(
        np.hypot(*(groups[i] - noted).T)))

    board = groups[board_index]
    centre = board.mean(axis=0)
    _, _, vt = np.linalg.svd(board - centre)
    along = vt[0] if vt[0][1] > 0 else -vt[0]       # pointing left (+y)
    normal = np.array([along[1], -along[0]])         # pointing away (+x)
    if normal @ centre < 0:
        normal = -normal
    t = (board - centre) @ along
    left_end = centre + along * t.max()
    middle = left_end - along * BOARD['width'] / 2
    # the camera's corrected line of sight, from (0.30, 0) at +1.3 deg
    bearing = math.radians(-2.60 + 3.9)
    ray = np.array([math.cos(bearing), math.sin(bearing)])
    origin = np.array([CAMERA['x'], 0.0])
    hit = origin + ray * ((centre - origin) @ normal) / (ray @ normal)
    board_pose = dict(x=float(middle[0]), y=float(middle[1]),
                      yaw=float(math.atan2(normal[1], normal[0])),
                      marker=[float(hit[0]), float(hit[1])])
    offset = float((hit - middle) @ along)

    return board_pose, offset, solids(groups, skip=board_index)


def solids(groups, skip=None):
    """Every surface the LiDAR saw as boxes: its face simplified to 1 cm,
    10 cm deep behind it; narrow ones (paver blocks, legs) 20 cm tall,
    wider ones (walls, furniture) 60 cm."""
    blocks = []
    for index, group in enumerate(groups):
        if index == skip:
            continue
        if len(group) == 1:
            x, y = group[0]
            group = np.array([[x, y - 0.01], [x, y + 0.01]])
        line = simplify(group)
        extent = math.hypot(*(group[-1] - group[0]))
        height = 0.20 if extent < 0.22 else 0.60
        kind = 'block' if extent < 0.22 else 'wall'
        for p, q in zip(line, line[1:]):
            d = q - p
            length = math.hypot(*d)
            if length < 1e-6:
                continue
            n = np.array([d[1], -d[0]]) / length
            mid = (p + q) / 2
            if n @ mid < 0:
                n = -n
            c = mid + n * 0.05
            blocks.append(dict(kind=kind, x=float(c[0]), y=float(c[1]),
                               yaw=float(math.atan2(d[1], d[0])),
                               length=float(length + 0.01), depth=0.10,
                               height=height, surface=index))
    return blocks


def lab_course(source):
    """The lab block course of 2026-11-06 (no marker), from a drive's first
    full scan: the rover's own returns dropped, everything else solid."""
    with open(source) as handle:
        points = np.asarray(json.load(handle)['points'], dtype=float)
    # only the body itself: a wall stood 2 cm behind the back edge
    inside = ((points[:, 0] > BACK) & (points[:, 0] < FRONT)
              & (np.abs(points[:, 1]) < 0.23))
    return solids(surfaces(points[~inside]))


def world_sdf(name, board_pose, offset, blocks, sensors=True, rtf=1.0, course=False):
    plugins = """
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>"""
    if sensors:
        plugins += """
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>"""
    colours = {'block': '0.6 0.52 0.44 1', 'wall': '0.82 0.78 0.7 1'}   # block: paver brown
    elements = []
    for k, b in enumerate(blocks):
        size = fmt(b['length'], b['depth'], b['height'])
        pose = fmt(b['x'], b['y'], b['height'] / 2, 0, 0, b['yaw'])
        elements.append(f"""
        <collision name="{b['kind']}_{k}"><pose>{pose}</pose>
          <geometry><box><size>{size}</size></box></geometry>
          <surface><friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction></surface>
        </collision>
        <visual name="{b['kind']}_{k}"><pose>{pose}</pose>
          <geometry><box><size>{size}</size></box></geometry>
          <material><diffuse>{colours[b['kind']]}</diffuse><ambient>{colours[b['kind']]}</ambient></material>
        </visual>""")
    course_model = ''
    board_include = ''
    if board_pose is not None or course:
        course_model = f"""
    <model name="course">
      <static>true</static>
      <link name="course">{''.join(elements)}
      </link>
    </model>"""
    if board_pose is not None:
        # the board model's origin is the middle of its face; move it so
        # the marker (centred on the page) sits where the camera saw it
        board_include = f"""
    <include>
      <uri>model://aruco_board</uri>
      <name>aruco_board</name>
      <pose>{fmt(board_pose['x'], board_pose['y'], 0, 0, 0, board_pose['yaw'])}</pose>
    </include>"""
    return f"""<?xml version="1.0"?>
<!-- Generated by sim/gazebo/tools/gen_models.py: edit that, not this. -->
<sdf version="1.9">
  <world name="{name}">
    <physics name="1ms" type="dart">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>{rtf}</real_time_factor>
    </physics>{plugins}
    <gravity>0 0 -9.81</gravity>
    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.75 0.8 0.85 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>
    <light type="directional" name="ceiling">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 6 0 0 0</pose>
      <diffuse>0.85 0.85 0.82 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>-0.25 0.15 -0.95</direction>
    </light>
    <model name="floor">
      <static>true</static>
      <link name="floor">
        <collision name="floor">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="floor">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
          <material><diffuse>0.62 0.6 0.56 1</diffuse><ambient>0.62 0.6 0.56 1</ambient></material>
        </visual>
      </link>
    </model>{course_model}{board_include}
    <include>
      <uri>model://zane_rover</uri>
      <name>zane_rover</name>
      <pose>0 0 0.002 0 0 0</pose>
    </include>
  </world>
</sdf>
"""


def main():
    calibration = os.path.join(PKG, 'config', 'esc_calibration.yaml')
    import yaml
    with open(calibration) as handle:
        tyre = yaml.safe_load(handle)['tyre']

    rover_dir = os.path.join(PKG, 'models', 'zane_rover')
    os.makedirs(os.path.join(rover_dir, 'meshes'), exist_ok=True)
    with open(os.path.join(rover_dir, 'model.sdf'), 'w') as out:
        out.write(rover_sdf(tyre))
    with open(os.path.join(rover_dir, 'model.config'), 'w') as out:
        out.write(_model_config('zane_rover', 'Zane, base rover (no excavator): '
                                'four OG555 skid steer, RPLIDAR A1, GY-521, '
                                'Lenovo webcam'))
    kept, dropped = body_mesh(BODY_STL, os.path.join(rover_dir, 'body', 'rover_body.stl'))
    print(f'body: kept {kept} triangles, dropped {dropped} (the four wheels)')

    board_pose, offset, blocks = course()
    board_dir = os.path.join(PKG, 'models', 'aruco_board')
    os.makedirs(os.path.join(board_dir, 'meshes'), exist_ok=True)
    marker_png(os.path.join(board_dir, 'meshes', 'aruco_4x4_50_id0.png'))
    page_obj(os.path.join(board_dir, 'meshes', 'page.obj'))
    with open(os.path.join(board_dir, 'model.sdf'), 'w') as out:
        out.write(board_sdf(offset))
    with open(os.path.join(board_dir, 'model.config'), 'w') as out:
        out.write(_model_config('aruco_board', 'ArUco 4X4_50 id 0, 180 mm, '
                                'on an A4 sheet on a 31 cm board'))

    worlds = os.path.join(PKG, 'worlds')
    os.makedirs(worlds, exist_ok=True)
    with open(os.path.join(worlds, 'marker_course.sdf'), 'w') as out:
        out.write(world_sdf('marker_course', board_pose, offset, blocks))
    for world, source in LABS.items():
        lab = lab_course(source)
        with open(os.path.join(worlds, world + '.sdf'), 'w') as out:
            out.write(world_sdf(world, None, 0.0, lab, course=True))
        with open(os.path.join(worlds, world + '.json'), 'w') as out:
            json.dump({'source': os.path.relpath(source, REPO).replace(os.sep, '/'),
                       'board': None,
                       'body': {'back': BACK, 'front': FRONT, 'half_width': HALF_WIDTH},
                       'camera': CAMERA, 'blocks': lab}, out, indent=1)
        print(f'{world}: {len(lab)} boxes from '
              f'{len(set(b["surface"] for b in lab))} surfaces')
    with open(os.path.join(worlds, 'flat_floor.sdf'), 'w') as out:
        out.write(world_sdf('flat_floor', None, 0.0, [], sensors=False))
    with open(os.path.join(worlds, 'marker_course.json'), 'w') as out:
        json.dump({'source': os.path.relpath(COURSE, REPO).replace('\\', '/'),
                   'board': {**board_pose, 'width': BOARD['width'],
                             'height': BOARD['height'],
                             'marker_offset_along': offset,
                             'marker_z': BOARD['marker_centre_z']},
                   'body': {'back': BACK, 'front': FRONT, 'half_width': HALF_WIDTH},
                   'camera': CAMERA,
                   'blocks': blocks}, out, indent=1)
    print(f'rover: wheels {WHEELS}')
    print(f'board: middle ({board_pose["x"]:.3f}, {board_pose["y"]:.3f}) '
          f'yaw {math.degrees(board_pose["yaw"]):+.1f} deg; marker at '
          f'{board_pose["marker"]} ({offset:+.3f} m along the board)')
    print(f'course: {len(blocks)} boxes from '
          f'{len(set(b["surface"] for b in blocks))} surfaces')


def _model_config(name, description):
    return f"""<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>{description}</description>
</model>
"""


if __name__ == '__main__':
    main()

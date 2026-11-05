"""A perfect camera hazard detector, for the simulation only.

Stage 1 of docs/CAMERA_HAZARDS.md: before training any detector, find out
whether hazards the *camera* could place on the ground fix the crater
failures at all. From Gazebo's ground truth and the arena as built, it
reports what a perfect detector looking through the rover's webcam would:
each rock's outline and each crater's rim, only where they fall inside the
camera's view (its field of view, the ground between the bottom of the
frame and ``max_range``), with position noise, in the body frame, on
/camera/hazards (geometry_msgs/PoseArray, one pose per point) -- the topic
a real detector will publish.
"""
import json
import math

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rover_obstacle_avoidance.camera_ground import CameraGround

CRATER_SPACING = 0.05       # m between rim points


class HazardOracle(Node):

    def __init__(self):
        super().__init__('hazard_oracle')
        self.declare_parameter('course', '')
        self.declare_parameter('rate', 10.0)
        self.declare_parameter('max_range', 3.0)
        self.declare_parameter('noise', 0.02)          # m, plus 2 % of range
        get = lambda n: self.get_parameter(n).value     # noqa: E731
        with open(str(get('course'))) as handle:
            course = json.load(handle)
        cam = course.get('camera') or {}
        width = cam.get('width', 1280)
        height = cam.get('height', 720)
        fx = cam.get('fx', 690.0)
        self.camera = CameraGround(
            fx, fx, width / 2, height / 2, cam.get('z', 0.22),
            pitch_up=cam.get('pitch_up', math.radians(10.0)),
            x=cam.get('x', 0.30), yaw=cam.get('yaw', 0.0),
            max_range=float(get('max_range')))
        self.size = (width, height)
        self.noise = float(get('noise'))
        self.rng = np.random.default_rng(0)
        arena = course.get('arena', {})
        hazards = []
        for rock in arena.get('rocks', []):
            outline = rock.get('outline')
            if outline:
                hazards.append(np.asarray(outline, dtype=float))
        for crater in arena.get('craters', []):
            r = crater['d'] / 2
            n = max(12, int(2 * math.pi * r / CRATER_SPACING))
            t = np.linspace(0, 2 * math.pi, n, endpoint=False)
            hazards.append(np.column_stack((crater['x'] + r * np.cos(t),
                                            crater['y'] + r * np.sin(t))))
        self.world = np.vstack(hazards) if hazards else np.empty((0, 2))
        self.pose = None
        self.stamp = None
        self.create_subscription(Odometry, '/sim/ground_truth', self._odom,
                                 qos_profile_sensor_data)
        self.pub = self.create_publisher(PoseArray, '/camera/hazards', 10)
        self.create_timer(1.0 / float(get('rate')), self._tick)
        self.get_logger().info(f'{len(self.world)} hazard points in the arena; '
                               f'reporting what the webcam would see')

    def _odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        self.stamp = msg.header.stamp

    def _tick(self):
        if self.pose is None or not len(self.world):
            return
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.world[:, 0] - x, self.world[:, 1] - y
        body = np.column_stack((c * dx + s * dy, -s * dx + c * dy))
        seen = []
        w, h = self.size
        for bx, by in body:
            if bx < 0.3 or math.hypot(bx, by) > self.camera.max_range + 0.5:
                continue
            pix = self.camera.project((bx, by, 0.0))
            if pix is None or not (0 <= pix[0] < w and 0 <= pix[1] < h):
                continue
            rng = math.hypot(bx - self.camera.x, by)
            if rng > self.camera.max_range:
                continue
            sigma = self.noise + 0.02 * rng
            seen.append((bx + self.rng.normal(0, sigma), by + self.rng.normal(0, sigma)))
        msg = PoseArray()
        msg.header.stamp = self.stamp
        msg.header.frame_id = 'base_link'
        for bx, by in seen:
            p = Pose()
            p.position.x, p.position.y = float(bx), float(by)
            p.orientation.w = 1.0
            msg.poses.append(p)
        self.pub.publish(msg)


def main(argv=None):
    rclpy.init(args=argv)
    node = HazardOracle()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

"""The RPLIDAR A1 and its driver: Gazebo's lidar in, sllidar_node's /scan out.

  Gazebo gpu_lidar (/zane/lidar/scan: 1440 rays, 40 Hz, laser frame)
        --> sllidar_model.Rplidar (spinning head, noise, dropout, binning)
        --> /scan (sensor_msgs/LaserScan, frame 'laser'), as sllidar_node

It stands in for the vendor driver only: everything downstream of /scan --
the static transform with its 180 degree mounting yaw, the navigator's own
filtering, the seek -- is the rover's code, unchanged. The LiDAR sits in
Gazebo exactly where it sits on the rover, turned 180 degrees, so the laser
frame here is the laser frame there.
"""
import sys
import threading

from gz.msgs10.laserscan_pb2 import LaserScan as GzLaserScan
from gz.transport13 import Node as GzNode
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import LaserScan

from zane_gazebo.sllidar_model import Rplidar


class RplidarSim(Node):
    """Publish /scan the way sllidar_node does, from Gazebo's rays."""

    def __init__(self):
        super().__init__('rplidar_a1_sim')
        self.declare_parameter('gz_topic', '/zane/lidar/scan')
        self.declare_parameter('frame_id', 'laser')
        self.declare_parameter('rotation_hz', 13.6)
        self.declare_parameter('sample_rate', 8000.0)
        self.declare_parameter('max_range', 16.0)
        self.declare_parameter('noise', 0.005)
        self.declare_parameter('dropout', 0.08)
        self.declare_parameter('seed', -1)
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        seed = int(get('seed'))
        self.frame_id = str(get('frame_id'))
        self.lidar = Rplidar(rotation_hz=float(get('rotation_hz')),
                             sample_rate=float(get('sample_rate')),
                             max_range=float(get('max_range')),
                             noise=float(get('noise')),
                             dropout=float(get('dropout')),
                             seed=None if seed < 0 else seed)
        # sllidar_node: create_publisher("scan", QoS(KeepLast(10)))
        self.pub = self.create_publisher(LaserScan, 'scan', QoSProfile(depth=10))
        self._lock = threading.Lock()
        self.published = 0
        self.gz = GzNode()
        topic = str(get('gz_topic'))
        if not self.gz.subscribe(GzLaserScan, topic, self._gz_scan_cb):
            raise RuntimeError(f'cannot subscribe to {topic}')
        self.get_logger().info(
            f'RPLIDAR A1 (Sensitivity, {self.lidar.bins} bins, '
            f'{float(get("rotation_hz")):.1f} rev/s) from {topic}')
        self.create_timer(10.0, self._report)

    def _gz_scan_cb(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self._lock:
            scans = self.lidar.feed(t, msg.ranges, msg.angle_min,
                                    msg.angle_step)
        for scan in scans:
            self.pub.publish(self._to_msg(scan))
            self.published += 1

    def _to_msg(self, scan):
        msg = LaserScan()
        sec = int(scan.stamp)
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = int(round((scan.stamp - sec) * 1e9)) % 1000000000
        msg.header.frame_id = self.frame_id
        msg.angle_min = scan.angle_min
        msg.angle_max = scan.angle_max
        msg.angle_increment = scan.angle_increment
        msg.scan_time = scan.scan_time
        msg.time_increment = scan.time_increment
        msg.range_min = scan.range_min
        msg.range_max = scan.range_max
        msg.ranges = scan.ranges.astype(float).tolist()
        msg.intensities = scan.intensities.astype(float).tolist()
        return msg

    def _report(self):
        if self.published == 0:
            self.get_logger().warn('no scans yet: is Gazebo running?',
                                   throttle_duration_sec=30.0)


def main(args=None):
    rclpy.init(args=args)
    node = RplidarSim()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:                    # the context went away mid-spin
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())

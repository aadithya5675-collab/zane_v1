#!/usr/bin/env python3
"""
Obstacle Avoidance Node.

Bridges the teleop String commands and the motor driver Twist interface.

Data flow:
  rover_teleop  -->  /desired_cmd (String)   --> this node
  sllidar_node  -->  /scan       (LaserScan) --> this node
  this node     -->  /nav_cmd_vel (Twist)    --> command_arbiter --> motor
  this node     -->  /rover_cmd   (String)   --> live_obstacle_dashboard (compat)
"""
import math

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_msgs.msg import Bool

# Normalised command vectors: (linear_x_sign, angular_z_sign)
# Actual speeds are applied via parameters.
_CMD_MAP = {
    'FORWARD': (1.0, 0.0),
    'BACKWARD': (-1.0, 0.0),
    'LEFT': (0.0, 1.0),    # REP-103: +z = counter-clockwise = left turn
    'RIGHT': (0.0, -1.0),  # REP-103: -z = clockwise = right turn
    'STOP': (0.0, 0.0),
}


class SimpleObstacleAvoidanceNode(Node):
    """Subscribes to /desired_cmd + /scan, publishes a Twist to /nav_cmd_vel."""

    def __init__(self):
        """Initialise node, parameters, subscriptions, and publishers."""
        super().__init__('obstacle_avoidance_node')

        # Parameters
        self.declare_parameter('obstacle_threshold', 0.30)
        self.declare_parameter('scan_angle_deg', 30.0)
        self.declare_parameter('linear_speed', 0.25)   # m/s for FORWARD/BACKWARD
        self.declare_parameter('angular_speed', 1.0)   # rad/s for LEFT/RIGHT

        # State
        self.desired_cmd = 'STOP'
        self.hand_detected = False

        # Subscriptions
        self.create_subscription(
            String,
            '/desired_cmd',
            self._desired_cmd_cb,
            10
        )

        self.create_subscription(
            LaserScan,
            '/scan',
            self._scan_cb,
            10
        )
        
        self.create_subscription(
            Bool,
            '/hand_detected',
            self._hand_cb,
            10
        )

        # Publishers
        # Primary output: Twist to motor driver
        # Only the command arbiter publishes /cmd_vel_safe.
        self._cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel_safe', 10)

        # Legacy String output: kept for live_obstacle_dashboard compatibility
        self._rover_cmd_pub = self.create_publisher(String, '/rover_cmd', 10)

        self.get_logger().info(
            'Obstacle Avoidance Node initialised. '
            'Publishing Twist --> /nav_cmd_vel, String --> /rover_cmd.'
        )

    def _desired_cmd_cb(self, msg: String) -> None:
        """Cache the latest teleop String command."""
        cmd = msg.data.strip().upper()
        if cmd in _CMD_MAP:
            self.desired_cmd = cmd
        else:
            self.get_logger().warn(
                f'Unknown desired_cmd: "{msg.data}" -- ignoring.'
            )

    def _hand_cb(self, msg: Bool) -> None:
        """Cache the latest hand detection status."""
        self.hand_detected = msg.data

    def _scan_cb(self, scan_msg: LaserScan) -> None:
        """Process LiDAR scan, apply safety override, publish Twist + String."""
        import math
        threshold = self.get_parameter('obstacle_threshold').get_parameter_value().double_value
        lin_spd = self.get_parameter('linear_speed').get_parameter_value().double_value
        ang_spd = self.get_parameter('angular_speed').get_parameter_value().double_value

        # Robot is 50cm wide, so half-width is 0.25m. Add 5cm padding for safety = 0.30m
        half_width = 0.30 

        front_ranges = []
        back_ranges = []

        for i, r in enumerate(scan_msg.ranges):
            if not math.isfinite(r) or r < scan_msg.range_min or r > scan_msg.range_max:
                continue

            raw_rad = scan_msg.angle_min + i * scan_msg.angle_increment
            # +180 deg phase correction (pi radians) for LiDAR orientation
            corrected_rad = raw_rad + math.pi
            
            x = r * math.cos(corrected_rad)
            y = r * math.sin(corrected_rad)

            # Check if the obstacle is within our robot's lane (width)
            if abs(y) <= half_width:
                if x > 0: # In front of LiDAR
                    front_ranges.append(x)
                elif x < 0: # Behind LiDAR
                    back_ranges.append(abs(x))

        min_front = min(front_ranges) if front_ranges else float('inf')
        min_back = min(back_ranges) if back_ranges else float('inf')

        # Safety override
        decision = self.desired_cmd
        reason = 'CLEAR'

        if self.hand_detected:
            decision = 'STOP'
            reason = 'HAND DETECTED'
        elif self.desired_cmd == 'FORWARD' and min_front <= threshold:
            decision = 'STOP'
            reason = f'FRONT BLOCKED ({min_front:.2f} m)'

        elif self.desired_cmd == 'BACKWARD' and min_back <= threshold:
            decision = 'STOP'
            reason = f'BACK BLOCKED ({min_back:.2f} m)'

        # Build Twist from command map
        lx_sign, az_sign = _CMD_MAP.get(decision, (0.0, 0.0))
        twist = Twist()
        twist.linear.x = lx_sign * lin_spd
        twist.angular.z = az_sign * ang_spd
        self._cmd_vel_pub.publish(twist)

        # Legacy String publish
        str_msg = String()
        str_msg.data = decision
        self._rover_cmd_pub.publish(str_msg)

        # Log only when driving, to avoid spam at idle
        if self.desired_cmd != 'STOP':
            self.get_logger().info(
                f'F:{min_front:.2f}m B:{min_back:.2f}m | '
                f'desired={self.desired_cmd} -> cmd={decision} ({reason})'
            )


def main(args=None) -> None:
    """Rover obstacle avoidance entry point."""
    rclpy.init(args=args)
    node = SimpleObstacleAvoidanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

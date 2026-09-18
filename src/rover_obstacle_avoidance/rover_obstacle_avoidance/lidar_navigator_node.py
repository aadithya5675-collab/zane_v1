#!/usr/bin/env python3
"""Autonomous LiDAR obstacle avoidance for the Zane rover.

Data flow:
  sllidar_node  -->  /scan        (LaserScan) --> this node
  this node     -->  /cmd_vel_safe (Twist)    --> rover_motor_driver
  this node     -->  /rover_cmd    (String)   --> dashboards (compatibility)
  this node     -->  /nav_status   (String)   --> whatever wants to watch it

All the reasoning lives in :mod:`local_planner`, :mod:`scan_geometry` and
:mod:`rover_geometry`, none of which import ROS, so the behaviour can be
tested against recorded and simulated scans without a rover. This file is
only the wiring: parameters in, scan converted, decision published, and the
safety interlocks that a node holding a motor bus has to own.

Two defaults are deliberately inconvenient. ``shadow_mode`` starts true, so a
fresh launch plans and publishes zero until somebody decides otherwise; and
the scan watchdog stops the rover when /scan goes quiet, because a planner
steering on a stale scan is worse than one that is not steering at all.
"""
import math

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rover_obstacle_avoidance.local_planner import (LocalPlanner,
                                                    PlannerConfig)
from rover_obstacle_avoidance.scan_geometry import prepare_scan
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

#: Planner settings that are exposed one-for-one as ROS parameters.
_PLANNER_PARAMS = (
    ('length', 0.55), ('width', 0.50), ('margin', 0.06),
    ('forward_speed', 0.12), ('maneuver_speed', 0.10),
    ('reverse_speed', 0.08), ('pivot_speed', 0.6),
    ('max_arc_angular', 0.9),
    ('stop_distance', 0.45), ('clear_distance', 0.90),
    ('horizon', 3.0), ('sample_dt', 0.10),
    ('min_progress', 0.22), ('min_pivot_rotation', 0.35),
    ('settle_time', 0.35), ('commit_time', 1.2),
    ('max_consider_range', 5.0), ('gap_search_range', 4.0),
    ('gap_clearance', 0.08),
    ('weight_progress', 1.0), ('weight_clearance', 0.8),
    ('weight_alignment', 1.4), ('weight_turn', 0.25),
    ('weight_reverse', 1.1), ('weight_switch', 0.30),
    ('restore_heading', True), ('restore_gain', 0.8),
    ('max_restore_angular', 0.35), ('heading_deadband', 0.09),
    ('stuck_window', 4.0), ('stuck_distance', 0.08),
    ('max_search_rotation', 7.5), ('min_search_rotation', 0.30),
    ('max_backoff', 0.30),
    ('realign_threshold', 0.17), ('realign_room_ratio', 0.6),
    ('gap_reach_weight', 1.0), ('gap_width_weight', 0.4),
    ('gap_heading_weight', 0.9), ('gap_forward_arc', 1.92),
)


class LidarNavigatorNode(Node):
    """Turn each scan into a Twist, or into a very deliberate zero."""

    def __init__(self):
        """Declare parameters, build the planner, and wire the topics up."""
        super().__init__('lidar_navigator')

        for name, default in _PLANNER_PARAMS:
            self.declare_parameter(name, default)
        self.declare_parameter('arc_radii', [0.35, 0.5, 0.8, 1.5])

        # Node-level parameters, which are not the planner's business.
        self.declare_parameter('shadow_mode', True)
        self.declare_parameter('laser_yaw_offset_deg', 180.0)
        self.declare_parameter('scan_timeout', 0.6)
        self.declare_parameter('despeckle_radius', 0.12)
        self.declare_parameter('protect_within', 1.0)
        self.declare_parameter('stop_on_hand', True)
        self.declare_parameter('status_period', 0.5)
        self.declare_parameter('log_period', 1.0)
        # Log why every manoeuvre was rejected, each time the planner
        # re-plans. Off by default because it is a line per decision, but it
        # is the only thing that answers "why did it back off instead of
        # turning?" without guessing -- the choice is only as good as the
        # options, and the rejections say what the options were.
        self.declare_parameter('log_evaluations', False)

        self.planner = LocalPlanner(self._planner_config())
        self.shadow_mode = bool(self.get_parameter('shadow_mode').value)
        self.yaw_offset = math.radians(
            float(self.get_parameter('laser_yaw_offset_deg').value))
        self.scan_timeout = float(self.get_parameter('scan_timeout').value)
        self.stop_on_hand = bool(self.get_parameter('stop_on_hand').value)
        self.log_evaluations = bool(self.get_parameter('log_evaluations').value)

        self.hand_detected = False
        self.enabled = True
        self.last_scan_time = None
        self.last_decision = None
        self._last_log = self.get_clock().now()

        self.create_subscription(LaserScan, '/scan', self._scan_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, '/hand_detected', self._hand_cb, 10)
        self.create_subscription(Bool, '/nav_enable', self._enable_cb, 10)

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel_safe', 10)
        self._legacy_pub = self.create_publisher(String, '/rover_cmd', 10)
        self._status_pub = self.create_publisher(String, '/nav_status', 10)

        # Independent of the scan: if scans stop arriving, something still has
        # to command zero, and it cannot be the scan callback.
        self.create_timer(0.1, self._watchdog)
        self.create_timer(float(self.get_parameter('status_period').value),
                          self._publish_status)

        footprint = self.planner.footprint
        self.get_logger().info(
            f'LiDAR navigator up. Body {footprint.length:.2f}x'
            f'{footprint.width:.2f}m, margin {footprint.margin:.2f}m, '
            f'turning circle {footprint.rotation_radius * 2:.2f}m, '
            f'needs a {self.planner.required_gap_width:.2f}m opening. '
            f'Laser yaw offset {math.degrees(self.yaw_offset):.0f}deg.')
        if self.shadow_mode:
            self.get_logger().warn(
                'SHADOW MODE: planning normally but publishing zero. '
                'Set shadow_mode:=false to let it drive.')

    def _planner_config(self):
        """Build a :class:`PlannerConfig` from the declared parameters."""
        values = {name: self.get_parameter(name).value
                  for name, _ in _PLANNER_PARAMS}
        radii = tuple(float(r) for r in self.get_parameter('arc_radii').value)
        if not radii or any(r <= 0.0 for r in radii):
            raise ValueError('arc_radii must all be positive')
        values['arc_radii'] = radii
        return PlannerConfig(**values)

    # ------------------------------------------------------------ callbacks
    def _hand_cb(self, msg):
        """Cache hand detection; the camera pairing builds on this."""
        self.hand_detected = bool(msg.data)

    def _enable_cb(self, msg):
        """Allow anything to pause the rover without killing the node."""
        enabled = bool(msg.data)
        if enabled != self.enabled:
            self.get_logger().warn(
                f'navigation {"ENABLED" if enabled else "PAUSED"} by /nav_enable')
            # Coming back from a pause with a stale committed manoeuvre would
            # resume a move planned against a scan from before the pause.
            if enabled:
                self.planner.reset(keep_heading=True)
        self.enabled = enabled

    def _scan_cb(self, msg):
        """Plan from one scan and publish the result."""
        now = self.get_clock().now()
        if self.last_scan_time is None:
            dt = float(msg.scan_time) or 0.1
        else:
            dt = (now - self.last_scan_time).nanoseconds / 1e9
        self.last_scan_time = now
        # A wild dt corrupts both the dead reckoning and the settle timers.
        dt = min(max(dt, 0.01), 0.5)

        points = prepare_scan(
            msg.ranges, msg.angle_min, msg.angle_increment,
            msg.range_min, msg.range_max, self.planner.footprint,
            yaw_offset=self.yaw_offset,
            max_range=self.planner.config.max_consider_range,
            despeckle_radius=float(self.get_parameter('despeckle_radius').value),
            protect_within=float(self.get_parameter('protect_within').value))

        # Anything that will swallow the command has to be known before
        # planning, so the planner is told whether its decision will actually
        # reach the wheels rather than assuming it did.
        suppressed = (self.shadow_mode or not self.enabled
                      or (self.hand_detected and self.stop_on_hand))
        decision = self.planner.plan(points, dt=dt, executed=not suppressed)
        self.last_decision = decision
        # evaluations are only attached when the planner actually re-planned,
        # so this stays quiet while a manoeuvre is being held.
        if self.log_evaluations and decision.evaluations:
            self._log_evaluations(decision)

        if self.hand_detected and self.stop_on_hand:
            self._publish(0.0, 0.0, decision, 'HAND DETECTED: holding still')
            return
        if not self.enabled:
            self._publish(0.0, 0.0, decision, 'paused by /nav_enable')
            return
        if self.shadow_mode:
            self._publish(0.0, 0.0, decision,
                          f'SHADOW: would {decision.action} '
                          f'(v={decision.linear:.2f} w={decision.angular:.2f})')
            return
        self._publish(decision.linear, decision.angular, decision,
                      decision.reason)

    def _log_evaluations(self, decision):
        """Say what every candidate manoeuvre offered, and why it lost."""
        parts = []
        for evaluation in decision.evaluations:
            name = evaluation.primitive.name
            if evaluation.feasible:
                parts.append(f'{name}=OK[score {evaluation.score:.2f} '
                             f'd{evaluation.free_distance:.2f} '
                             f'clr{evaluation.min_clearance:.2f}]')
            else:
                parts.append(f'{name}=no[{evaluation.reason}]')
        self.get_logger().info(
            f'CHOSE {decision.action} ({decision.state}) from: '
            + ' '.join(parts))

    def _watchdog(self):
        """Stop the rover when the LiDAR goes quiet."""
        if self.last_scan_time is None:
            return
        age = (self.get_clock().now() - self.last_scan_time).nanoseconds / 1e9
        if age > self.scan_timeout:
            twist = Twist()
            self._cmd_pub.publish(twist)
            self._legacy_pub.publish(String(data='STOP'))
            self.get_logger().error(
                f'no scan for {age:.2f}s: stopping (planner blind)',
                throttle_duration_sec=2.0)

    # ------------------------------------------------------------- plumbing
    def _publish(self, linear, angular, decision, reason):
        """Publish the command, the legacy string, and a throttled log line."""
        twist = Twist()
        twist.linear.x = float(linear)
        twist.angular.z = float(angular)
        self._cmd_pub.publish(twist)
        self._legacy_pub.publish(String(data=self._legacy_word(linear, angular)))

        now = self.get_clock().now()
        period = float(self.get_parameter('log_period').value)
        if (now - self._last_log).nanoseconds / 1e9 >= period:
            self._last_log = now
            self.get_logger().info(
                f'[{decision.state}] {decision.action} '
                f'v={linear:+.2f} w={angular:+.2f} '
                f'front={decision.front_distance:.2f}m :: {reason}')

    @staticmethod
    def _legacy_word(linear, angular):
        """Collapse a Twist into the String the old dashboard understands."""
        if linear == 0.0 and angular == 0.0:
            return 'STOP'
        if abs(linear) >= abs(angular) * 0.2:
            return 'FORWARD' if linear > 0.0 else 'BACKWARD'
        return 'LEFT' if angular > 0.0 else 'RIGHT'

    def _publish_status(self):
        """Emit a one-line machine-readable summary of the last decision."""
        decision = self.last_decision
        if decision is None:
            return
        gap = decision.gap
        gap_text = ('none' if gap is None else
                    f'{gap.width:.2f}m@{math.degrees(gap.centre_angle):+.0f}deg')
        self._status_pub.publish(String(
            data=(f'state={decision.state} action={decision.action} '
                  f'v={decision.linear:.3f} w={decision.angular:.3f} '
                  f'front={decision.front_distance:.2f} gap={gap_text} '
                  f'heading_off={math.degrees(self.planner.heading_offset):+.0f}deg '
                  f'shadow={self.shadow_mode} hand={self.hand_detected} '
                  f'reason={decision.reason}')))

    def destroy_node(self):
        """Leave the motor bus holding a zero, whatever happens above."""
        try:
            self._cmd_pub.publish(Twist())
            self._legacy_pub.publish(String(data='STOP'))
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    """Run the LiDAR navigator node."""
    rclpy.init(args=args)
    node = LidarNavigatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('interrupted, stopping rover')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

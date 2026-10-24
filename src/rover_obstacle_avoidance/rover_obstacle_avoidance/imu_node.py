#!/usr/bin/env python3
"""Publish the rover's heading from a GY-521 (MPU6050) on the I2C bus.

  MPU6050 --I2C--> this node --> /imu/yaw (Float32, radians) --> navigator

Why this exists: the LiDAR was being asked to do two jobs, and it is only good
at one of them. Finding obstacles and working out which way is open is exactly
what a 360 degree scanner is for. Executing the turn was the other job, and
there it was being used as a protractor -- watching the room slide past and
guessing when 40 degrees had gone by -- from a scan that is smeared across the
turn precisely because the rover is turning. The gyro measures the turn
directly, at 200 Hz, and does not care what the room looks like.

So the split is clean. The LiDAR says *which way*. The IMU says *how far round
we have come*. Neither is asked to do the other's work.

**Gyroscope only.** The accelerometer is never read, and its axes are held in
standby so it never powers up. Stillness -- which is when the gyro's zero may
be re-measured -- is judged from the commanded twist on /cmd_vel_safe instead,
which is a better witness than the accelerometer ever was: a rover rolling at
constant speed reads exactly 1 g and looks stationary to an accelerometer,
while the command stream knows the wheels are turning.

The heading is gyro-only integration, with the bias measured at startup and
re-measured whenever the rover is standing still. There is no magnetometer, so
this is heading relative to wherever the rover was switched on, which is all
the planner ever wanted -- it steers by "how far off my original line am I",
never by a compass bearing.

This node does not give up. The chip can be missing at startup, or hang, or
have its power interrupted; in every case the node keeps trying to bring it
back and says clearly what it is doing, because the alternative is a rover
that silently drives on dead reckoning for the rest of the afternoon.

REP-103 throughout: z up, yaw positive turning left.
"""
import math

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rover_obstacle_avoidance.mpu6050 import (MPU6050, YawTracker,
                                              paced_samples, window_drift)
from std_msgs.msg import Bool, Float32, String


class ImuNode(Node):
    """Read the MPU6050's gyro and publish a heading."""

    def __init__(self):
        """Declare parameters and start trying to reach the chip."""
        super().__init__('rover_imu')

        self.declare_parameter('i2c_bus', 1)
        self.declare_parameter('i2c_address', 0x68)
        self.declare_parameter('gyro_range', 500)
        self.declare_parameter('bandwidth', 21)
        self.declare_parameter('sample_rate', 200)
        self.declare_parameter('read_rate', 100.0)
        # Set true if the board is mounted upside down. Check it with
        # tools/verify_imu.py before trusting a single turn: a sign error
        # here turns every correction into a turn the wrong way, and the
        # rover will chase its own heading until the turn times out.
        self.declare_parameter('invert_yaw', False)
        # Roughly 2.5 s at 200 Hz. Long enough to average out the noise,
        # short enough that nobody is tempted to skip it.
        self.declare_parameter('calibration_samples', 500)
        # A calibration taken while the rover moved has a wrong bias. It is
        # thrown away and taken again ``calibration_retry_period`` later,
        # and no heading is published until one passes. Floor run
        # 2026-10-24: a calibration taken while the navigator was already
        # driving gave a bias of +6.7 deg/s, the heading drifted 7 deg/s at
        # a standstill, and the rover curved away from its marker.
        #   max_calibration_drift_deg - slice averages may differ this much
        #   max_calibration_bias_deg  - a resting MPU6050 reads 1-3 deg/s
        self.declare_parameter('max_calibration_drift_deg', 1.0)
        self.declare_parameter('max_calibration_bias_deg', 5.0)
        self.declare_parameter('calibration_retry_period', 1.5)
        # Drift handling; see YawTracker.
        self.declare_parameter('still_rate', 0.02)
        self.declare_parameter('still_time', 0.75)
        self.declare_parameter('bias_gain', 0.05)
        self.declare_parameter('status_period', 2.0)
        # How long a non-zero command keeps the rover counted as moving after
        # it stops arriving. One command period plus slack: the wheels do not
        # halt the instant the topic goes quiet.
        self.declare_parameter('moving_hold', 0.5)
        # Consecutive read failures before the chip is declared lost and
        # reopened from scratch. At 100 Hz this is a fifth of a second, well
        # past any transient the driver's own retries would have absorbed.
        self.declare_parameter('failures_before_reopen', 20)
        self.declare_parameter('reopen_period', 2.0)

        self.tracker = YawTracker(
            invert=bool(self.get_parameter('invert_yaw').value),
            still_rate=float(self.get_parameter('still_rate').value),
            still_time=float(self.get_parameter('still_time').value),
            bias_gain=float(self.get_parameter('bias_gain').value))

        self.imu = None
        #: True once a calibration has passed; nothing is published before.
        self.calibrated = False
        self.calibration_attempts = 0
        self.failures = 0
        self.total_failures = 0
        self.samples = 0
        self._last_command = None
        self._moving = False

        self._yaw_pub = self.create_publisher(Float32, '/imu/yaw',
                                              qos_profile_sensor_data)
        self._status_pub = self.create_publisher(String, '/imu/status', 10)
        self.create_subscription(Bool, '/imu/recalibrate',
                                 self._recalibrate_cb, 10)
        # What the rover has been told to do. Only used to decide when the
        # gyro's zero may be re-measured -- never to estimate the heading.
        self.create_subscription(Twist, '/cmd_vel_safe', self._command_cb, 10)

        self._last_read = self.get_clock().now()
        period = 1.0 / max(1.0, float(self.get_parameter('read_rate').value))
        self.create_timer(period, self._read)
        self.create_timer(float(self.get_parameter('status_period').value),
                          self._publish_status)
        # Opening the chip is retried on a timer rather than done once in the
        # constructor, so a module that is not powered yet -- or one that has
        # hung and been power-cycled -- is picked up without restarting ROS.
        self.create_timer(float(self.get_parameter('reopen_period').value),
                          self._ensure_open)
        self.create_timer(
            float(self.get_parameter('calibration_retry_period').value),
            self._retry_calibration)
        self._ensure_open()

    # ------------------------------------------------------------ the device
    def _ensure_open(self):
        """Open and calibrate the chip, if it is not already working."""
        if self.imu is not None:
            return
        try:
            self.imu = MPU6050(
                bus=int(self.get_parameter('i2c_bus').value),
                address=int(self.get_parameter('i2c_address').value),
                gyro_range=int(self.get_parameter('gyro_range').value),
                bandwidth=int(self.get_parameter('bandwidth').value),
                sample_rate=int(self.get_parameter('sample_rate').value))
        except Exception as error:
            self.get_logger().error(
                f'IMU not available ({error}); retrying. The rover will run '
                f'on dead reckoning until it appears.',
                throttle_duration_sec=10.0)
            self.imu = None
            return

        self.get_logger().info(
            f'MPU6050 found at 0x'
            f'{int(self.get_parameter("i2c_address").value):02x} '
            f'(WHO_AM_I 0x{self.imu.who_am_i:02x}), gyro at '
            f'{self.imu.sample_rate:.0f} Hz, accelerometer '
            f'{"in standby" if self.imu.accel_standby else "NOT in standby"}.')
        if not self.imu.accel_standby:
            # Nothing reads it either way, so this is not a fault -- but the
            # operator asked for it off and is entitled to know it is not.
            self.get_logger().warn(
                'this part ignored the accelerometer standby request; it is '
                'still never read, but it is drawing power')
        self.failures = 0
        self._calibrate()
        self._last_read = self.get_clock().now()

    def _lost(self, error):
        """Give up on the current handle so it will be reopened."""
        self.get_logger().error(
            f'IMU stopped responding after {self.samples} samples ({error}). '
            f'Reopening. If this repeats, the module is losing power -- check '
            f'that its LED is steady, not blinking.')
        try:
            self.imu.close()
        except Exception:
            pass
        self.imu = None
        self.failures = 0

    def _calibrate(self):
        """Measure the gyro's zero, with the rover held still."""
        count = int(self.get_parameter('calibration_samples').value)
        self.get_logger().warn(
            f'calibrating gyro from {count} samples -- KEEP THE ROVER STILL')
        samples = []
        try:
            # Paced at the chip's output rate. Read back to back, 500 reads
            # finish in a fraction of a second and many return the same
            # register contents twice, so the "500 samples" were really a
            # few dozen and the bias was averaged over far less time than
            # the parameter promised.
            samples = paced_samples(lambda: self.imu.read_gyro()[2], count,
                                    1.0 / max(1.0, self.imu.sample_rate))
        except OSError as error:
            self._lost(error)
            return
        self.calibration_attempts += 1
        drift_limit = math.radians(
            float(self.get_parameter('max_calibration_drift_deg').value))
        bias_limit = math.radians(
            float(self.get_parameter('max_calibration_bias_deg').value))
        # Measure first, and only adopt the result if the rover was still:
        # the average rate must agree across slices of the window (see
        # window_drift), and the bias must be one a resting MPU6050 can have.
        # Fast vibration from the ESCs twitching at neutral passes; being
        # picked up or pushed does not.
        drift = window_drift(samples)
        previous = (self.tracker.bias, self.tracker.yaw)
        bias, spread = self.tracker.calibrate(samples)
        if drift > drift_limit or abs(bias) > bias_limit:
            self.tracker.bias, self.tracker.yaw = previous
            self.get_logger().error(
                f'calibration {self.calibration_attempts} rejected: average '
                f'rate wandered {math.degrees(drift):.2f} deg/s, bias '
                f'{math.degrees(bias):+.2f} deg/s -- the rover was moving. '
                f'Retrying; no heading is published until it is still.')
            return
        self.calibrated = True
        self.get_logger().info(
            f'gyro bias {math.degrees(bias):+.3f} deg/s (average wandered '
            f'{math.degrees(drift):.3f}, peak-to-peak '
            f'{math.degrees(spread):.2f} deg/s; attempt '
            f'{self.calibration_attempts}). Publishing heading.')

    def _retry_calibration(self):
        """Try again after a rejected calibration."""
        if self.imu is not None and not self.calibrated:
            self._calibrate()
            self._last_read = self.get_clock().now()

    # ------------------------------------------------------------ callbacks
    def _command_cb(self, msg):
        """Note whether the rover is being told to move."""
        moving = abs(msg.linear.x) > 1e-6 or abs(msg.angular.z) > 1e-6
        if moving:
            self._last_command = self.get_clock().now()
        self._moving = moving

    def _is_moving(self):
        """Report whether the rover should be considered in motion.

        A command that has stopped arriving is not a command to stop, and the
        wheels do not halt the instant the topic goes quiet, so a recent
        non-zero command keeps counting for a little while.
        """
        if self._moving:
            return True
        if self._last_command is None:
            return False
        age = (self.get_clock().now() - self._last_command).nanoseconds / 1e9
        return age < float(self.get_parameter('moving_hold').value)

    def _recalibrate_cb(self, msg):
        """Re-measure the bias on request, for when a run starts badly."""
        if msg.data and self.imu is not None:
            self.calibrated = False
            self._calibrate()
            self._last_read = self.get_clock().now()

    def _read(self):
        """Take one sample, integrate it, publish the heading."""
        if self.imu is None:
            return
        now = self.get_clock().now()
        dt = (now - self._last_read).nanoseconds / 1e9
        self._last_read = now
        try:
            gyro = self.imu.read_gyro()
        except OSError as error:
            self.failures += 1
            self.total_failures += 1
            limit = int(self.get_parameter('failures_before_reopen').value)
            if self.failures >= limit:
                self._lost(error)
            else:
                self.get_logger().warn(f'I2C read failed: {error}',
                                       throttle_duration_sec=2.0)
            return
        self.failures = 0
        if not self.calibrated:
            return
        self.samples += 1
        yaw = self.tracker.update(gyro[2], dt, moving=self._is_moving())
        self._yaw_pub.publish(Float32(data=float(yaw)))

    def _publish_status(self):
        """Emit a line a human can read while the rover sits there."""
        if self.imu is None:
            self._status_pub.publish(String(data='state=NO_DEVICE'))
            return
        self._status_pub.publish(String(data=(
            f'state=OK yaw={math.degrees(self.tracker.yaw):+.1f}deg '
            f'bias={math.degrees(self.tracker.bias):+.3f}deg/s '
            f'still={self.tracker.stationary} moving={self._is_moving()} '
            f'samples={self.samples} read_errors={self.total_failures}')))

    def destroy_node(self):
        """Close the bus on the way out."""
        if self.imu is not None:
            try:
                self.imu.close()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    """Run the IMU node."""
    rclpy.init(args=args)
    node = ImuNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

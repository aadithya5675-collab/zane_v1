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

So the split is now clean. The LiDAR says *which way*. The IMU says *how far
round we have come*. Neither is asked to do the other's work.

The heading is gyro-only: integrated rate, with the bias measured at startup
and re-measured whenever the rover is provably still. There is no
magnetometer, so this is heading relative to wherever the rover was switched
on, which is all the planner ever wanted -- it steers by "how far off my
original line am I", never by a compass bearing.

REP-103 throughout: z up, yaw positive turning left.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rover_obstacle_avoidance.mpu6050 import MPU6050, YawTracker
from std_msgs.msg import Bool, Float32, String


class ImuNode(Node):
    """Read the MPU6050 and publish a heading."""

    def __init__(self):
        """Declare parameters, open the chip, and find the gyro's bias."""
        super().__init__('rover_imu')

        self.declare_parameter('i2c_bus', 1)
        self.declare_parameter('i2c_address', 0x68)
        self.declare_parameter('gyro_range', 500)
        self.declare_parameter('accel_range', 8)
        self.declare_parameter('bandwidth', 21)
        self.declare_parameter('sample_rate', 200)
        self.declare_parameter('read_rate', 100.0)
        # Set true if the board is mounted upside down. Check it with
        # tools/verify_imu.py before trusting a single turn: a sign error
        # here turns every correction into a turn the wrong way, and the
        # rover will chase its own heading until it gives up.
        self.declare_parameter('invert_yaw', False)
        # Roughly 2.5 s at 200 Hz. Long enough to average out the noise,
        # short enough that nobody is tempted to skip it.
        self.declare_parameter('calibration_samples', 500)
        # Drift handling; see YawTracker.
        self.declare_parameter('still_rate', 0.02)
        self.declare_parameter('still_gravity', 0.6)
        self.declare_parameter('still_time', 0.75)
        self.declare_parameter('bias_gain', 0.05)
        self.declare_parameter('status_period', 2.0)

        self.tracker = YawTracker(
            invert=bool(self.get_parameter('invert_yaw').value),
            still_rate=float(self.get_parameter('still_rate').value),
            still_gravity=float(self.get_parameter('still_gravity').value),
            still_time=float(self.get_parameter('still_time').value),
            bias_gain=float(self.get_parameter('bias_gain').value))

        self.imu = MPU6050(
            bus=int(self.get_parameter('i2c_bus').value),
            address=int(self.get_parameter('i2c_address').value),
            gyro_range=int(self.get_parameter('gyro_range').value),
            accel_range=int(self.get_parameter('accel_range').value),
            bandwidth=int(self.get_parameter('bandwidth').value),
            sample_rate=int(self.get_parameter('sample_rate').value))
        self.get_logger().info(
            f'MPU6050 found at 0x'
            f'{int(self.get_parameter("i2c_address").value):02x} '
            f'(WHO_AM_I 0x{self.imu.who_am_i:02x}), sampling at '
            f'{self.imu.sample_rate:.0f} Hz.')

        self._yaw_pub = self.create_publisher(Float32, '/imu/yaw',
                                              qos_profile_sensor_data)
        self._status_pub = self.create_publisher(String, '/imu/status', 10)
        self.create_subscription(Bool, '/imu/recalibrate',
                                 self._recalibrate_cb, 10)

        self._calibrate()

        self._last_read = self.get_clock().now()
        period = 1.0 / max(1.0, float(self.get_parameter('read_rate').value))
        self.create_timer(period, self._read)
        self.create_timer(float(self.get_parameter('status_period').value),
                          self._publish_status)

    def _calibrate(self):
        """Measure the gyro's zero, with the rover held still."""
        count = int(self.get_parameter('calibration_samples').value)
        self.get_logger().warn(
            f'calibrating gyro from {count} samples -- KEEP THE ROVER STILL')
        samples = []
        gravity = []
        for _ in range(count):
            accel, gyro, _ = self.imu.read()
            samples.append(gyro[2])
            gravity.append(math.sqrt(sum(a * a for a in accel)))
        bias, spread = self.tracker.calibrate(samples)
        mean_gravity = sum(gravity) / len(gravity)

        self.get_logger().info(
            f'gyro bias {math.degrees(bias):+.3f} deg/s, sample spread '
            f'{math.degrees(spread):.3f} deg/s, gravity '
            f'{mean_gravity:.2f} m/s^2.')
        # A wide spread means something moved during calibration, and the bias
        # is then an average of the movement. Loud, because every turn the
        # rover makes afterwards inherits the error.
        if spread > math.radians(3.0):
            self.get_logger().error(
                f'gyro readings varied by {math.degrees(spread):.1f} deg/s '
                f'during calibration: the rover was not still, and the bias '
                f'is wrong. Publish true to /imu/recalibrate once it is '
                f'settled.')
        if abs(mean_gravity - 9.81) > 1.5:
            self.get_logger().error(
                f'measured gravity is {mean_gravity:.2f} m/s^2, not ~9.81: '
                f'check the accelerometer range and that the board is not '
                f'being shaken.')

    def _recalibrate_cb(self, msg):
        """Re-measure the bias on request, for when a run starts badly."""
        if msg.data:
            self._calibrate()
            self._last_read = self.get_clock().now()

    def _read(self):
        """Take one sample, integrate it, publish the heading."""
        now = self.get_clock().now()
        dt = (now - self._last_read).nanoseconds / 1e9
        self._last_read = now
        try:
            accel, gyro, _ = self.imu.read()
        except OSError as error:
            # A bus glitch is one lost sample; the navigator's IMU watchdog
            # handles a bus that has genuinely gone away.
            self.get_logger().error(f'I2C read failed: {error}',
                                    throttle_duration_sec=2.0)
            return
        gravity = math.sqrt(sum(a * a for a in accel))
        yaw = self.tracker.update(gyro[2], dt, gravity=gravity)
        self._yaw_pub.publish(Float32(data=float(yaw)))

    def _publish_status(self):
        """Emit a line a human can read while the rover sits there."""
        self._status_pub.publish(String(data=(
            f'yaw={math.degrees(self.tracker.yaw):+.1f}deg '
            f'bias={math.degrees(self.tracker.bias):+.3f}deg/s '
            f'still={self.tracker.stationary}')))

    def destroy_node(self):
        """Close the bus on the way out."""
        try:
            self.imu.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    """Run the IMU node."""
    rclpy.init(args=args)
    try:
        node = ImuNode()
    except Exception as error:
        # Without this the failure is a traceback in a launch log nobody
        # reads, and the rover drives on dead reckoning while appearing fine.
        print(f'IMU unavailable: {error}')
        rclpy.logging.get_logger('rover_imu').fatal(f'IMU unavailable: {error}')
        rclpy.shutdown()
        return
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

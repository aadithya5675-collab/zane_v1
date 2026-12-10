#!/usr/bin/env python3
"""VL53L0X ToF range, for the seek's crater check (marker_seek tof_crater).

  /tof/range (Float32, m)  ~30 Hz; nan = no echo (out of range -- over a hole)

Wiring (docs/WIRING.md): VIN pin 17 (3.3 V), GND pin 9, SDA pin 3, SCL pin
5 (the gyro's I2C bus; ToF 0x29, gyro 0x68), XSHUT pin 11 (GPIO 17).
Needs `pip install adafruit-circuitpython-vl53l0x` (with adafruit-blinka).
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32


class TofNode(Node):
    def __init__(self):
        super().__init__('tof')
        self.declare_parameter('rate', 30.0)
        self.declare_parameter('max_range', 1.2)      # m: longer = no echo
        self.declare_parameter('xshut_gpio', 17)      # -1: not wired
        self.max_range = float(self.get_parameter('max_range').value)
        self.pub = self.create_publisher(Float32, '/tof/range', qos_profile_sensor_data)
        self.sensor = None
        self._open()
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self.tick)

    def _open(self):
        xshut = int(self.get_parameter('xshut_gpio').value)
        if xshut >= 0:
            try:                                      # a reset pulse frees a hung sensor
                import time

                import lgpio
                h = lgpio.gpiochip_open(4)
                lgpio.gpio_claim_output(h, xshut, 0)
                time.sleep(0.01)
                lgpio.gpio_write(h, xshut, 1)
                time.sleep(0.01)
            except Exception as err:                  # noqa: BLE001 -- not wired / no GPIO
                self.get_logger().warn(f'XSHUT GPIO {xshut}: {err}')
        try:
            import adafruit_vl53l0x
            import board
            import busio
            self.sensor = adafruit_vl53l0x.VL53L0X(busio.I2C(board.SCL, board.SDA))
            self.sensor.measurement_timing_budget = 33000     # us: ~30 Hz
            self.sensor.start_continuous()
            self.get_logger().info('VL53L0X on I2C 0x29: /tof/range')
        except Exception as err:                      # noqa: BLE001
            self.sensor = None
            self.get_logger().error(f'no VL53L0X ({err}): /tof/range not published',
                                    throttle_duration_sec=10.0)

    def tick(self):
        if self.sensor is None:
            return
        try:
            mm = self.sensor.range
        except Exception as err:                      # noqa: BLE001 -- I2C glitch: try again
            self.get_logger().warn(f'ToF read failed: {err}', throttle_duration_sec=5.0)
            return
        m = mm / 1000.0
        # the module reports ~8.19 m (8190 mm) or more when nothing returns
        self.pub.publish(Float32(data=m if 0.0 < m <= self.max_range else math.nan))


def main(args=None):
    rclpy.init(args=args)
    node = TofNode()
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

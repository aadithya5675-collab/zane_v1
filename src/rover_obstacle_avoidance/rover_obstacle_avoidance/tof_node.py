#!/usr/bin/env python3
"""VL53L0X ToF range, for the seek's crater check (marker_seek tof_crater).

  /tof/range (Float32, m)  ~30 Hz; nan = no echo (out of range -- over a hole)

Wiring (docs/WIRING.md): VIN pin 17 (3.3 V), GND pin 9, SDA pin 15 (GPIO 22),
SCL pin 16 (GPIO 23), XSHUT pin 11 (GPIO 17). Its own I2C bus 5 (config.txt:
dtoverlay=i2c-gpio,bus=5,i2c_gpio_sda=22,i2c_gpio_scl=23): on the gyro's bus
it locked both up under the full stack (2026-12-10), and the gyro drives.
Needs `pip install adafruit-circuitpython-vl53l0x adafruit-extended-bus`.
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
        self.declare_parameter('i2c_bus', 5)          # /dev/i2c-5, never the gyro's 1
        self.max_range = float(self.get_parameter('max_range').value)
        self.pub = self.create_publisher(Float32, '/tof/range', qos_profile_sensor_data)
        self.sensor = None
        self._fails = 0
        self._open()
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self.tick)

    def _open(self):
        xshut = int(self.get_parameter('xshut_gpio').value)
        if xshut >= 0:
            try:                                      # a reset pulse frees a hung sensor
                import time

                import lgpio
                if not hasattr(self, '_gpio'):
                    self._gpio = lgpio.gpiochip_open(4)
                    lgpio.gpio_claim_output(self._gpio, xshut, 0)
                h = self._gpio
                lgpio.gpio_write(h, xshut, 0)
                time.sleep(0.01)
                lgpio.gpio_write(h, xshut, 1)
                time.sleep(0.01)
            except Exception as err:                  # noqa: BLE001 -- not wired / no GPIO
                self.get_logger().warn(f'XSHUT GPIO {xshut}: {err}')
        try:
            import adafruit_vl53l0x
            from adafruit_extended_bus import ExtendedI2C
            bus = int(self.get_parameter('i2c_bus').value)
            self.sensor = adafruit_vl53l0x.VL53L0X(ExtendedI2C(bus), io_timeout_s=0.5)
            self.sensor.measurement_timing_budget = 33000     # us: ~30 Hz
            self.sensor.io_timeout_s = 0.1            # default 0 waits forever: a hung read froze the node (arena_tof7)
            self.sensor.start_continuous()
            self.get_logger().info(f'VL53L0X on /dev/i2c-{bus} 0x29: /tof/range')
        except Exception as err:                      # noqa: BLE001
            self.sensor = None
            self.get_logger().error(f'no VL53L0X ({err}): /tof/range not published',
                                    throttle_duration_sec=10.0)

    def tick(self):
        if self.sensor is None:
            self._fails += 1
            if self._fails % 60 == 0:                 # ~2 s: try the sensor again
                self._open()
            return
        try:
            mm = self.sensor.range
            self._fails = 0
        except Exception as err:                      # noqa: BLE001 -- I2C glitch
            self._fails += 1
            self.get_logger().warn(f'ToF read failed ({self._fails}): {err}', throttle_duration_sec=2.0)
            if self._fails >= 3:                      # stuck: XSHUT reset and set it up again
                self.sensor = None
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

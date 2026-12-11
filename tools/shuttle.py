#!/usr/bin/env python3
"""Blind timed shuttle (operator 2026-12-11), no obstacle checks:

  repeat N: forward V m/s for T s (gyro holds the heading) -> EXCAVATE ->
            turn 180 (gyro) -> forward T s -> DUMP -> turn 180

    python3 tools/shuttle.py [--speed 0.3] [--secs 60] [--loops 2]

Needs imu_node, rover_motor_driver and excavator_node running. While the
bucket runs its routine (it drives the wheels itself) this stays silent.
Ctrl-C stops the wheels.
"""
import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32, String


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Shuttle:
    def __init__(self, args):
        self.args = args
        rclpy.init()
        self.n = rclpy.create_node('shuttle')
        self.cmd = self.n.create_publisher(Twist, '/cmd_vel_safe', 10)
        self.bucket_pub = self.n.create_publisher(String, '/excavator/cmd', 10)
        self.yaw, self.bucket = None, ''
        self.n.create_subscription(Float32, '/imu/yaw', lambda m: setattr(self, 'yaw', m.data),
                                   qos_profile_sensor_data)
        self.n.create_subscription(String, '/excavator/status',
                                   lambda m: setattr(self, 'bucket', m.data.split()[0]), 10)

    def spin(self, secs=0.1):
        rclpy.spin_once(self.n, timeout_sec=secs)

    def send(self, v=0.0, w=0.0):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd.publish(t)

    def stop(self):
        for _ in range(5):
            self.send()
            time.sleep(0.05)

    def say(self, text):
        print(time.strftime('%H:%M:%S'), text, flush=True)

    def forward(self, heading):
        self.say(f'forward {self.args.speed} m/s for {self.args.secs:.0f} s, heading {math.degrees(heading):+.0f}')
        end = time.monotonic() + self.args.secs
        while time.monotonic() < end:
            self.spin(0.05)
            err = wrap(heading - self.yaw)
            self.send(self.args.speed, max(-0.4, min(0.4, 2.0 * err)))   # hold the heading
        self.stop()

    def turn(self, heading):
        self.say(f'turn to {math.degrees(heading):+.0f}')
        end = time.monotonic() + 40.0
        while time.monotonic() < end:
            self.spin(0.05)
            err = wrap(heading - self.yaw)
            if abs(err) < math.radians(4):
                break
            self.send(0.0, math.copysign(0.6 if abs(err) > 0.5 else 0.45, err))
        self.stop()
        time.sleep(0.5)
        self.spin(0.05)
        self.say(f'  now {math.degrees(self.yaw):+.0f}')

    def routine(self, name):
        self.say(name)
        self.stop()
        self.bucket_pub.publish(String(data=name))
        busy, start, sent = False, time.monotonic(), time.monotonic()
        while time.monotonic() - start < 60.0:
            self.spin(0.1)
            if self.bucket not in ('', 'IDLE'):
                busy = True
            elif busy:
                break
            if not busy and time.monotonic() - sent > 3.0:      # not taken: ask again
                self.bucket_pub.publish(String(data=name))
                sent = time.monotonic()
        self.say(f'  {name} done ({self.bucket})')

    def run(self):
        self.say('waiting for the gyro')
        while self.yaw is None:
            self.spin(0.2)
        out = self.yaw
        for k in range(1, self.args.loops + 1):
            self.say(f'=== loop {k}/{self.args.loops}')
            self.forward(out)
            self.routine('EXCAVATE')
            back = wrap(out + math.pi)
            self.turn(back)
            self.forward(back)
            self.routine('DUMP')
            self.turn(out)
        self.say('done')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=0.3)
    ap.add_argument('--secs', type=float, default=60.0)
    ap.add_argument('--loops', type=int, default=2)
    s = Shuttle(ap.parse_args())
    try:
        s.run()
    except KeyboardInterrupt:
        s.say('stopped')
    finally:
        s.stop()


if __name__ == '__main__':
    main()

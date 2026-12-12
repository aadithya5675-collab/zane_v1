#!/usr/bin/env python3
"""The bucket's two servos, straight from the Pi (excavator.py has the logic).

  /excavator/cmd    (String)  EXCAVATE | DUMP | IDLE   (bucket_routines.py;
                              drive as a Twist when drive_output)
                              STOW | CARRY | STOP
                              SET LIFT|TILT deg   (tuning: one servo)
                              POSE name lift tilt (tuning: change a pose)
                              RELAX               (stop pulses: servos go limp)
  /excavator/status (String)  "<state> <command> lift=.. tilt=.." at 5 Hz
                              replies to commands: "OK ..." / "ERR ..."

Nothing is sent to the servos until the first command, so the arms do not
jump at start-up. Pulses are lgpio's software servo pulses at 50 Hz: the
Pi 5's hardware PWM block does not start on this board (rover_params.yaml,
rover_motor_driver), so expect a few degrees of jitter at rest.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from rover_obstacle_avoidance.excavator import Excavator, Servo

try:
    import lgpio
except ImportError:          # the laptop / simulation: no GPIO
    lgpio = None


class ExcavatorNode(Node):
    def __init__(self):
        super().__init__('excavator')
        p = self.declare_parameter
        p('enable_output', True)
        p('gpio_lift', 18)
        p('gpio_tilt', 19)
        p('servo_range_deg', 270.0)
        p('servo_min_us', 500)
        p('servo_max_us', 2500)
        p('lift_limits_deg', [60.0, 250.0])
        p('tilt_limits_deg', [30.0, 200.0])
        p('speed_deg_s', 60.0)
        # Routines (bucket_routines.py): EXCAVATE / DUMP / IDLE. The drive they
        # need goes out as a Twist on drive_topic, only when drive_output.
        p('drive_output', False)
        p('drive_topic', '/cmd_vel_safe')
        p('relax_lift_at_idle', True)      # DC-motor lift holds without pulses
        p('relax_lift_after', 0.3)         # s still before its pulses stop
        # the tilt too, once still at IDLE -- its software pulses jittered
        # (operator 2026-12-11) -- except holding a scoop: EXCAVATE until DUMP
        p('relax_tilt_at_idle', True)
        p('relax_tilt_carrying', False)    # also between EXCAVATE and DUMP (no jitter; may tip sand)
        p('idle', [90.0, 90.0])
        p('dig_start', [0.0, 160.0])
        p('dig_end_tilt', 140.0)
        p('dig_speed', -1.2)               # + forward: scoops driving backward
        p('dig_time', 9.0)
        p('dump_tilt', 270.0)
        p('dump_speed', 0.12)
        p('dump_time', 4.0)
        p('dump_hold', 1.0)
        p('tilt_per_lift', 0.0)
        p('dig_shake', [0.0, 30.0, 2.5])   # +- lift deg, +- tilt deg, Hz while scooping
        p('dig_entry_speed', -0.12)        # m/s first, before the scoop
        p('dig_entry_time', 3.0)
        get = lambda n: self.get_parameter(n).value  # noqa: E731
        servo = lambda lim: Servo(get('servo_range_deg'), get('servo_min_us'),  # noqa: E731
                                  get('servo_max_us'), *lim)
        self.ex = Excavator(servo(get('lift_limits_deg')), servo(get('tilt_limits_deg')),
                            speed=get('speed_deg_s'))
        b = self.ex.bucket
        b.idle, b.dig_start = tuple(get('idle')), tuple(get('dig_start'))
        b.dig_shake = tuple(get('dig_shake'))
        for name in ('dig_end_tilt', 'dig_speed', 'dig_time', 'dig_entry_speed', 'dig_entry_time',
                     'dump_tilt', 'dump_speed',
                     'dump_time', 'dump_hold', 'tilt_per_lift'):
            setattr(b, name, float(get(name)))
        b.servo_speed = float(get('speed_deg_s'))
        self.drive_output = bool(get('drive_output'))
        self.relax_lift = bool(get('relax_lift_at_idle'))
        self.relax_after = float(get('relax_lift_after'))
        self.relax_tilt = bool(get('relax_tilt_at_idle'))
        self.relax_carrying = bool(get('relax_tilt_carrying'))
        self._tilt_was, self._tilt_still = None, 0.0
        self._lift_was, self._lift_still = None, 0.0
        self._driving = False
        if self.drive_output:
            from geometry_msgs.msg import Twist
            self._Twist = Twist
            self.drive_pub = self.create_publisher(Twist, str(get('drive_topic')), 10)
        self.pins = (int(get('gpio_lift')), int(get('gpio_tilt')))
        self.h = None
        # lgpio times every servo pulse in a thread of this process: real-time
        # priority keeps other work from stretching the pulses (the jitter).
        # Threads started after this inherit it. Needs an rtprio limit.
        try:
            import os
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(45))
        except (AttributeError, PermissionError, OSError) as err:
            self.get_logger().warn(f'no real-time priority ({err}): servos may jitter')
        if get('enable_output') and hasattr(lgpio, 'tx_servo'):  # not the sim's emulator
            for chip in (4, 0):              # RP1 on a Pi 5, else the first chip
                try:
                    self.h = lgpio.gpiochip_open(chip)
                    for pin in self.pins:
                        lgpio.gpio_claim_output(self.h, pin, 0)
                    break
                except Exception as err:     # noqa: BLE001 -- try the next chip
                    self.get_logger().warn(f'gpiochip {chip}: {err}')
                    self.h = None
        self.get_logger().info(
            f'excavator: lift GPIO {self.pins[0]}, tilt GPIO {self.pins[1]}, '
            + ('output ON' if self.h is not None else 'output OFF (no GPIO): dry run'))
        self.pub = self.create_publisher(String, '/excavator/status', 10)
        self.create_subscription(String, '/excavator/cmd', self.on_cmd, 10)
        self.dt = 0.02
        self.create_timer(self.dt, self.tick)
        self.create_timer(0.2, self.report)
        self._sent = None

    def say(self, text):
        self.pub.publish(String(data=text))
        self.get_logger().info(text)

    def on_cmd(self, msg):
        if msg.data.strip().upper() == 'RELAX':
            self.ex.handle('STOP')
            self.ex.angles = None
            self._write(None)
            self.say('OK RELAX')
            return
        self.say(self.ex.handle(msg.data))

    def tick(self):
        self.ex.step(self.dt)
        pulses = self.ex.pulses()
        # The DC-motor lift holds by itself and software pulses make it hunt
        # (2026-12-08): pulses only while its angle is changing, off after
        # relax_lift_after s still.
        lift = self.ex.angles[0] if self.ex.angles else None
        if lift != self._lift_was:
            self._lift_was, self._lift_still = lift, 0.0
        else:
            self._lift_still += self.dt
        if pulses and self.relax_lift and self._lift_still >= self.relax_after:
            pulses = (0, pulses[1])
        tilt = self.ex.angles[1] if self.ex.angles else None
        if tilt != self._tilt_was:
            self._tilt_was, self._tilt_still = tilt, 0.0
        else:
            self._tilt_still += self.dt
        if (pulses and self.relax_tilt and self.ex.state == 'IDLE'
                and (self.ex.command != 'EXCAVATE' or self.relax_carrying)
                and self._tilt_still >= self.relax_after):
            pulses = (pulses[0], 0)
        self._write(pulses)
        if self.drive_output and (self.ex.drive != 0.0 or self._driving):
            msg = self._Twist()
            msg.linear.x = float(self.ex.drive)
            self.drive_pub.publish(msg)                 # ends with one 0: stop
            self._driving = self.ex.drive != 0.0

    def _write(self, pulses):
        if pulses == self._sent or self.h is None:
            self._sent = pulses
            return
        sent = self._sent or (None, None)
        for pin, us, was in zip(self.pins, pulses or (0, 0), sent):
            if us == was:
                continue
            if us:
                lgpio.tx_servo(self.h, pin, int(us), 50)
            else:                                          # lgpio refuses 0 us
                lgpio.tx_pwm(self.h, pin, 50, 0)
        self._sent = pulses

    def report(self):
        a = self.ex.angles
        where = f'lift={a[0]:.0f} tilt={a[1]:.0f}' if a else 'lift=? tilt=? (relaxed)'
        self.pub.publish(String(data=f'{self.ex.state} {self.ex.command} {where}'))

    def destroy_node(self):
        if self.h is not None:
            for pin in self.pins:
                lgpio.tx_pwm(self.h, pin, 50, 0)
            lgpio.gpiochip_close(self.h)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ExcavatorNode()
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

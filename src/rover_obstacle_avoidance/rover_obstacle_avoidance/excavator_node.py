#!/usr/bin/env python3
"""The bucket's two servos, straight from the Pi (excavator.py has the logic).

  /excavator/cmd    (String)  STOW | CARRY | DIG [1-3] | DUMP | STOP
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
        get = lambda n: self.get_parameter(n).value  # noqa: E731
        servo = lambda lim: Servo(get('servo_range_deg'), get('servo_min_us'),  # noqa: E731
                                  get('servo_max_us'), *lim)
        self.ex = Excavator(servo(get('lift_limits_deg')), servo(get('tilt_limits_deg')),
                            speed=get('speed_deg_s'))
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
        self._write(self.ex.pulses())

    def _write(self, pulses):
        if pulses == self._sent or self.h is None:
            self._sent = pulses
            return
        for pin, us in zip(self.pins, pulses or (0, 0)):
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

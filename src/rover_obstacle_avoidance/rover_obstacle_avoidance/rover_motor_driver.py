#!/usr/bin/env python3
"""Module docstring."""
import math
import time
import os

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node

from rover_obstacle_avoidance.hardware_pwm import HardwarePwm, PwmUnavailable
from rover_obstacle_avoidance.motor_duty import DutyProfile

try:
    import lgpio
except ImportError:
    lgpio = None


class MotorDriverNode(Node):
    """Docstring for MotorDriverNode."""

    def __init__(self):
        """Docstring for __init__."""
        super().__init__('rover_motor_driver')

        self.declare_parameter('enable_motor_output', False)
        self.declare_parameter('pwm_frequency', 50.0)
        self.declare_parameter('neutral_duty', 7.5)
        # An ESC that drives forward BELOW neutral (2026-12-04 rover: <= 7.0
        # forward, >= 8.0 back): every duty is mirrored about neutral as it is
        # written, so the calibration below keeps "forward = above neutral".
        self.declare_parameter('invert_direction', False)
        self.declare_parameter('min_forward_duty', 7.6)
        self.declare_parameter('max_forward_duty', 8.0)
        self.declare_parameter('min_reverse_duty', 7.2)
        self.declare_parameter('max_reverse_duty', 7.0)
        self.declare_parameter('allow_reverse', False)
        # The same limits the arbiter enforces; the driver needs them to know
        # what a full-scale command is when turning velocity into duty.
        self.declare_parameter('max_linear', 0.25)
        self.declare_parameter('max_reverse_linear', 0.10)
        self.declare_parameter('max_angular', 1.0)
        self.declare_parameter('turn_mix', 0.5)
        # Measured wheel-speed model; see DutyProfile. Off by default here,
        # on in rover_params.yaml.
        self.declare_parameter('wheel_model', False)
        self.declare_parameter('track_effective', 1.54)
        self.declare_parameter('turn_breakaway', 0.28)
        self.declare_parameter('breakaway_ramp', 0.15)
        self.declare_parameter('forward_speeds', [0.07, 0.25, 0.40, 0.55])
        self.declare_parameter('forward_duties', [7.81, 7.85, 7.90, 8.00])
        self.declare_parameter('reverse_speeds', [0.29, 0.54, 0.62])
        self.declare_parameter('reverse_duties', [7.18, 7.15, 7.10])
        self.declare_parameter('wheel_stop_fraction', 0.5)
        self.declare_parameter('slew_rate_limit', 0.1)
        # Car-style ESC: the first reverse pulse after forward or neutral only
        # BRAKES; reverse runs after reverse -> neutral -> reverse. 2026-12-08
        # sun7/sun9: "backing off" left the camera's obstacles exactly where
        # they were, and pivots drove one side while the other only braked
        # (two wheels slipping). Seconds for each step of that double tap.
        self.declare_parameter('reverse_double_tap', 0.0)
        self.declare_parameter('left_trim', 0.0)
        self.declare_parameter('right_trim', 0.0)
        self.declare_parameter('motor_cmd_timeout', 0.3)
        # What to put on the pins when stopped. lgpio drives these pins with
        # software-timed PWM, whose pulse width wobbles by tens of microseconds
        # on a non-realtime kernel. This ESC's deadband is about +/-0.1% duty,
        # roughly +/-20us, so that noise reaches into the band where the motors
        # move and they twitch at a standstill. Holding the line low sends no
        # pulses at all, which is exactly the quiet state observed when the
        # driver is not running.
        self.declare_parameter('idle_output', 'off')
        # Whether to ask for SCHED_FIFO. See _request_realtime_scheduling:
        # combined with the launch file's single-core pinning this is a
        # suspect in the standstill jitter, so it has to be switchable to be
        # ruled in or out.
        self.declare_parameter('realtime_scheduling', True)
        # Prefer the RP1's hardware PWM. lgpio generates pulses in software, so
        # its timing wanders under load and the motors run unevenly; the width
        # is exact in hardware no matter what the CPU is doing.
        self.declare_parameter('use_hardware_pwm', True)
        # Diagnostic-only escape hatch. Production leaves this false: a
        # hardware PWM fault must refuse output, never revive jittery software
        # pulses behind the operator's back.
        self.declare_parameter('allow_software_pwm_fallback', False)
        self.declare_parameter('pwm_channel_right', 0)   # GPIO 12
        self.declare_parameter('pwm_channel_left', 1)    # GPIO 13
        # Which controller the overlay wires to these pins varies by board, so
        # the chip is probed. Name one here to try it first.
        self.declare_parameter('pwm_chip', '')

        self.enable_motor_output = self.get_parameter('enable_motor_output').value
        self.freq = self.get_parameter('pwm_frequency').value
        self.neutral = self.get_parameter('neutral_duty').value
        self.invert = bool(self.get_parameter('invert_direction').value)
        self.min_fwd = self.get_parameter('min_forward_duty').value
        self.max_fwd = self.get_parameter('max_forward_duty').value
        self.l_trim = self.get_parameter('left_trim').value
        self.r_trim = self.get_parameter('right_trim').value
        self.cmd_timeout = self.get_parameter('motor_cmd_timeout').value
        self.idle_output = str(self.get_parameter('idle_output').value).lower()
        if self.idle_output not in ('off', 'neutral'):
            raise ValueError(
                f"idle_output must be 'off' or 'neutral', not {self.idle_output!r}")

        # The duty mapping lives in a pure module so it can be tested without
        # hardware. Reverse is off unless explicitly enabled.
        self.profile = DutyProfile(
            neutral=self.neutral,
            min_forward=self.min_fwd,
            max_forward=self.max_fwd,
            min_reverse=self.get_parameter('min_reverse_duty').value,
            max_reverse=self.get_parameter('max_reverse_duty').value,
            left_trim=self.l_trim,
            right_trim=self.r_trim,
            allow_reverse=self.get_parameter('allow_reverse').value,
            max_linear=self.get_parameter('max_linear').value,
            max_reverse_linear=self.get_parameter('max_reverse_linear').value,
            max_angular=self.get_parameter('max_angular').value,
            turn_mix=float(self.get_parameter('turn_mix').value),
            wheel_model=bool(self.get_parameter('wheel_model').value),
            track_effective=float(
                self.get_parameter('track_effective').value),
            forward_curve=list(zip(
                self.get_parameter('forward_speeds').value,
                self.get_parameter('forward_duties').value)),
            reverse_curve=list(zip(
                self.get_parameter('reverse_speeds').value,
                self.get_parameter('reverse_duties').value)),
            stop_fraction=float(
                self.get_parameter('wheel_stop_fraction').value),
            turn_breakaway=float(self.get_parameter('turn_breakaway').value),
            breakaway_ramp=float(
                self.get_parameter('breakaway_ramp').value))
        if self.profile.allow_reverse:
            self.get_logger().warn(
                'REVERSE ENABLED: '
                f'{self.profile.min_reverse}-{self.profile.max_reverse} duty')

        # 1. Validate Timeout parameter
        if not (0.10 <= self.cmd_timeout <= 0.50):
            self.get_logger().fatal(
                f'Invalid motor_cmd_timeout: {self.cmd_timeout}. '
                'Must be between 0.10 and 0.50 s.')
            raise ValueError('Unsafe motor_cmd_timeout configuration.')

        self.last_cmd_time = self.get_clock().now()
        self._request_realtime_scheduling()
        self.pwm_active = False
        self.h = None
        # Last duty actually written to each pin. Re-issuing tx_pwm restarts
        # the PWM generator and truncates the pulse in flight, so repeating an
        # unchanged value at the command rate makes the ESC see a ragged train
        # and twitch. Only write on a real change.
        self._written = {12: None, 13: None}

        self.hardware_pwm = None
        if self.enable_motor_output and self.get_parameter('use_hardware_pwm').value:
            try:
                self.hardware_pwm = HardwarePwm(
                    {12: self.get_parameter('pwm_channel_right').value,
                     13: self.get_parameter('pwm_channel_left').value},
                    frequency=self.freq,
                    preferred=self.get_parameter('pwm_chip').value or None)
                self.pwm_active = True
                self.get_logger().warn(
                    f'MOTOR OUTPUT ACTIVE on hardware PWM ({self.hardware_pwm.chip}).')
            except (PwmUnavailable, OSError) as exc:
                if not self.get_parameter('allow_software_pwm_fallback').value:
                    self.get_logger().fatal(
                        f'hardware PWM unavailable; motor output refused: {exc}')
                    raise RuntimeError('hardware PWM unavailable; fail closed') from exc
                self.get_logger().error(
                    f'DIAGNOSTIC SOFTWARE PWM FALLBACK ACTIVE: {exc}')

        # 2. Strict initialization gate
        fallback = self.get_parameter('allow_software_pwm_fallback').value
        if self.enable_motor_output and self.hardware_pwm is None and fallback:
            if lgpio is None:
                self.get_logger().fatal('lgpio not found but motor output enabled!')
                raise RuntimeError('lgpio missing')
            try:
                self.h = lgpio.gpiochip_open(4)  # RP1 chip on Pi 5
                lgpio.gpio_claim_output(self.h, 12)
                lgpio.gpio_claim_output(self.h, 13)
                self.pwm_active = True
                self.get_logger().warn('MOTOR OUTPUT ACTIVATED ON GPIOCHIP 4 (RP1).')
            except Exception as e:
                try:
                    self.h = lgpio.gpiochip_open(0)  # Fallback
                    lgpio.gpio_claim_output(self.h, 12)
                    lgpio.gpio_claim_output(self.h, 13)
                    self.pwm_active = True
                    self.get_logger().warn('MOTOR OUTPUT ACTIVATED ON GPIOCHIP 0 (Fallback).')
                except Exception as fallback_e:
                    self.get_logger().fatal(f'Failed to open gpiochip: {e}, {fallback_e}')
                    raise
        elif not self.enable_motor_output:
            self.get_logger().warn(
                'MOTOR OUTPUT DISABLED. GPIO not initialized.')

        # Ensure we start in a safe state
        self.stop_motors()

        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel_safe',
            self.cmd_callback,
            10
        )

        # Watchdog Timer
        self.watchdog_timer = self.create_timer(0.1, self.watchdog_check)
        self.get_logger().info('Motor Driver Node initialized (Twist interface).')

    def _request_realtime_scheduling(self):
        """Ask for SCHED_FIFO so pulse edges are not delayed by other work.

        lgpio times every edge in a userspace thread. Whenever the scheduler
        preempts it the pulse width moves, and this ESC's deadband is only
        about 20 us, so ordinary scheduling latency under load is enough to
        make a standing motor twitch. Measured on the bench: standstill jitter
        grew as load on the Pi rose.

        This is a request, not a requirement. An unprivileged user needs an
        rtprio limit to be granted it, and a rover that runs slightly jittery
        is far better than one whose motor driver refuses to start. On failure
        it says so and carries on at normal priority.

        It can also be turned off, because it is not obviously a win. The
        threads lgpio spawns inherit this policy, and the launch file pins the
        whole node to one core, so the PWM thread and the ROS executor end up
        at equal real-time priority on a single CPU. A SCHED_FIFO thread runs
        until it blocks, so the executor can hold the core across a pulse edge
        -- and a pulse cut short is a *shorter* pulse, which an ESC reads as
        reverse. That matches a rover that buzzes and creeps backwards while
        being commanded to hold still, which a bare lgpio script on the same
        pins does not do.
        """
        if not self.get_parameter('realtime_scheduling').value:
            self.get_logger().warn(
                'SCHED_FIFO not requested (realtime_scheduling is false); '
                'running at normal priority')
            return
        try:
            priority = 40
            os.sched_setscheduler(
                0, os.SCHED_FIFO, os.sched_param(priority))
        except (AttributeError, OSError, PermissionError) as exc:
            self.get_logger().warn(
                'running at normal priority; pulse timing will wander under '
                f'load ({exc}). Grant an rtprio limit to fix: '
                'echo "zane - rtprio 50" > '
                '/etc/security/limits.d/99-zane-rtprio.conf, then re-login.')
            return
        self.get_logger().info(
            'motor driver running SCHED_FIFO at priority 40')

    def _write_duty(self, pin, duty, force=False):
        """Write a duty cycle, skipping a write that would change nothing.

        Skipping matters: tx_pwm restarts the waveform, so writing the same
        value at the command rate chops the pulse train and the ESC jitters
        even at a standstill.
        """
        if not self.pwm_active:
            return
        if self.invert:
            duty = 2.0 * self.neutral - duty
        if not force and self._written.get(pin) == duty:
            return
        if self.hardware_pwm is not None:
            self.hardware_pwm.set_percent(pin, duty)
        elif self.h is not None:
            lgpio.tx_pwm(self.h, pin, self.freq, duty)
        else:
            return
        self._written[pin] = duty

    def _arm_reverse(self, sides):
        """Double-tap reverse on the sides about to start reversing (pins
        whose last written duty was not reverse), all at once."""
        tap = float(self.get_parameter('reverse_double_tap').value)
        if tap <= 0.0:
            return
        starting = [(pin, duty) for pin, duty in sides
                    if duty < self.neutral and not self._reversing(pin)]
        if not starting:
            return
        for pin, duty in starting:
            self._write_duty(pin, duty)
        time.sleep(tap)
        for pin, _ in starting:
            self._write_duty(pin, self.neutral)
        time.sleep(tap)

    def _reversing(self, pin):
        written = self._written.get(pin)
        if written is None or written == 0.0:
            return False
        if self.invert:
            written = 2.0 * self.neutral - written
        return written < self.neutral

    @property
    def idle_duty(self):
        """Return the duty that means "stopped".

        Zero holds the line low so no pulses are sent at all. An ESC reads that
        as signal loss and holds its motor still, and unlike a transmitted
        neutral it cannot jitter, because there is no pulse whose width could
        wander.
        """
        return 0.0 if self.idle_output == 'off' else self.neutral

    def stop_motors(self, force=False):
        """Put both channels into the stopped state.

        ``force`` re-asserts it even when we believe it is already set; used on
        shutdown, where being certain matters more than smoothness.
        """
        try:
            self._write_duty(13, self.idle_duty, force)   # Left (Ch2)
            self._write_duty(12, self.idle_duty, force)   # Right (Ch1)
        except Exception as e:
            self.get_logger().error(f'Failed to stop motors! {e}')

    def watchdog_check(self):
        """Monitor the freshness of the /cmd_vel_safe topic."""
        time_since_last = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if time_since_last > self.cmd_timeout:
            self.stop_motors()

    def cmd_callback(self, msg: Twist):
        """Docstring for cmd_callback."""
        self.last_cmd_time = self.get_clock().now()

        if not self.pwm_active:
            return

        # 3. Guard against invalid inputs (NaN, Inf)
        if not (math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z)):
            self.get_logger().error('Received NaN/Inf in Twist. Stopping.')
            self.stop_motors()
            return

        # 4. Map the command to duty cycles. The profile refuses reverse
        # unless allow_reverse is set, in which case a negative demand becomes
        # neutral rather than being silently turned into forward motion.
        v = msg.linear.x
        w = msg.angular.z

        if v == 0.0 and w == 0.0:
            self.stop_motors()
            return

        left_duty, right_duty = self.profile.duties(v, w)

        try:
            if self.idle_output == 'off' and self._written.get(13) == 0.0:
                # Re-establish a valid pulse train before asking for motion, so
                # the ESC sees neutral rather than a step out of signal loss.
                self._write_duty(13, self.neutral)
                self._write_duty(12, self.neutral)
            self._arm_reverse(((13, left_duty), (12, right_duty)))
            self._write_duty(13, left_duty)
            self._write_duty(12, right_duty)
        except Exception as e:
            self.get_logger().error(f'PWM write failed: {e}')
            self.stop_motors(force=True)

    def destroy_node(self):
        """Docstring for destroy_node."""
        self.stop_motors(force=True)
        if self.hardware_pwm is not None:
            self.hardware_pwm.close()
        if self.h is not None:
            lgpio.gpiochip_close(self.h)
        super().destroy_node()


def main(args=None):
    """Docstring for main."""
    rclpy.init(args=args)
    node = MotorDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('KeyboardInterrupt received, stopping motors.')
    except Exception as e:
        node.get_logger().fatal(f'Unhandled exception: {e}')
    finally:
        node.destroy_node()
        # Fallback raw lgpio cleanup if everything else failed
        if getattr(node, 'pwm_active', False) and getattr(node, 'h', None) is not None:
            try:
                lgpio.tx_pwm(node.h, 12, node.freq, node.neutral)
                lgpio.tx_pwm(node.h, 13, node.freq, node.neutral)
                lgpio.gpiochip_close(node.h)
            except BaseException:
                pass
        rclpy.shutdown()


if __name__ == '__main__':
    main()

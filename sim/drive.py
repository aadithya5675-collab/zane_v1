"""From a Twist to wheel speed, through the rover's real duty mapping.

The simulated wheels are not driven by the Twist directly. They are driven
through ``motor_duty.DutyProfile`` -- the same code, with the same bench
calibration from rover_params.yaml, that turns /cmd_vel_safe into PWM on the
rover -- and then through a model of what the ESC does with a duty cycle.

That matters, because the mapping is not linear and the planner does not know
it. Any demand above the 0.01 deadband jumps straight to ``min_forward_duty``
(7.8 %), which is already a third of the calibrated top speed. So a small
command gives a surprisingly brisk crawl, and reverse -- normalised against
``max_reverse_linear`` 0.10 m/s -- runs several times faster than the
``reverse_speed`` the planner thinks it asked for. Both happen on the real
rover; driving the simulator any other way would hide them.

ESC MODEL (the one uncalibrated assumption, so it is a parameter):
  wheel surface speed = k * (duty - 7.6)   above the forward deadband
                      = k * (duty - 7.4)   below the reverse deadband
                      = 0                  in between
with k chosen so ``max_forward_duty`` (8.2 %) gives ``top_speed`` m/s. 7.4-7.6
is the ESC's own +/-20 us deadband around 1.5 ms. Measure the real top speed
with a tape and a stopwatch and pass it in; 0.25 m/s is the planner's own
max_linear, which is only a guess about the wheels.
"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PKG = os.path.join(ROOT, 'src', 'rover_obstacle_avoidance')
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from rover_obstacle_avoidance.motor_duty import DutyProfile  # noqa: E402

PARAMS = os.path.join(PKG, 'config', 'rover_params.yaml')


def load_params(path=PARAMS):
    """The rover's ROS parameters, as a flat dict."""
    with open(path) as handle:
        data = yaml.safe_load(handle)
    return dict(data['/**']['ros__parameters'])


def duty_profile(params=None):
    """The DutyProfile the motor driver would build from the same file."""
    p = params or load_params()
    return DutyProfile(
        neutral=p['neutral_duty'],
        min_forward=p['min_forward_duty'], max_forward=p['max_forward_duty'],
        min_reverse=p['min_reverse_duty'], max_reverse=p['max_reverse_duty'],
        left_trim=p.get('left_trim', 0.0), right_trim=p.get('right_trim', 0.0),
        allow_reverse=p['allow_reverse'],
        max_linear=p['max_linear'],
        max_reverse_linear=p['max_reverse_linear'],
        max_angular=p['max_angular'],
        turn_mix=p.get('turn_mix', 0.5))


class Esc:
    """Duty cycle to wheel surface speed, per side, with a motor lag."""

    def __init__(self, profile=None, top_speed=0.25, deadband=0.1,
                 tau=0.15, left_scale=1.0, right_scale=1.0):
        """``left_scale``/``right_scale`` model a mismatched pair of motors."""
        self.profile = profile or duty_profile()
        self.deadband = float(deadband)
        neutral = self.profile.neutral
        self._fwd_zero = neutral + self.deadband
        self._rev_zero = neutral - self.deadband
        self.gain = float(top_speed) / (self.profile.max_forward - self._fwd_zero)
        self.tau = float(tau)
        self.scale = (float(left_scale), float(right_scale))
        self.speed = [0.0, 0.0]            # current surface speed, m/s

    def duty_to_speed(self, duty):
        """Surface speed the ESC settles at for a given duty cycle."""
        if duty >= self._fwd_zero:
            return self.gain * (duty - self._fwd_zero)
        if duty <= self._rev_zero:
            return -self.gain * (self._rev_zero - duty)
        return 0.0

    def target(self, linear, angular):
        """(left, right) settled surface speeds for a Twist.

        A zero Twist is a stop, exactly as rover_motor_driver treats it.
        """
        if linear == 0.0 and angular == 0.0:
            return (0.0, 0.0)
        left_duty, right_duty = self.profile.duties(linear, angular)
        return (self.duty_to_speed(left_duty) * self.scale[0],
                self.duty_to_speed(right_duty) * self.scale[1])

    def update(self, linear, angular, dt):
        """Advance the motor lag by ``dt`` and return (left, right) m/s."""
        goal = self.target(linear, angular)
        alpha = 1.0 if self.tau <= 0 else min(1.0, dt / self.tau)
        self.speed = [s + alpha * (g - s) for s, g in zip(self.speed, goal)]
        return tuple(self.speed)

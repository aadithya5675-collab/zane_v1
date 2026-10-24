"""Mapping between differential-drive demand and ESC PWM duty cycle.

Pure and hardware-free, so the mapping can be tested without a rover and
without the GPIO.

All of the numbers this uses were measured on the bench with the wheels
raised, not derived by mirroring the forward side. On this ESC the reverse
deadband is noticeably wider than the forward one: forward runs from 0.1 below
neutral, while reverse jitters at 0.1 and 0.2 below neutral and only turns
cleanly from 0.3 below. Mirroring the forward numbers would have produced a
rover that shudders instead of reversing.

Duty falls as reverse effort rises, so ``max_reverse_duty`` is numerically
*lower* than ``min_reverse_duty``. The names describe effort, not magnitude.
"""

#: Demands smaller than this count as "stop" rather than a very slow crawl.
DEADBAND = 0.01


class DutyProfile:
    """The measured PWM calibration for one rover."""

    def __init__(self, neutral=7.5, min_forward=7.6, max_forward=8.0,
                 min_reverse=7.2, max_reverse=7.0,
                 left_trim=0.0, right_trim=0.0, allow_reverse=False,
                 max_linear=0.25, max_reverse_linear=0.10, max_angular=1.0,
                 turn_mix=0.5):
        if not max_forward >= min_forward > neutral:
            raise ValueError('forward duties must rise above neutral')
        if not max_reverse <= min_reverse < neutral:
            raise ValueError('reverse duties must fall below neutral')
        self.neutral = neutral
        self.min_forward = min_forward
        self.max_forward = max_forward
        self.min_reverse = min_reverse
        self.max_reverse = max_reverse
        self.left_trim = left_trim
        self.right_trim = right_trim
        self.allow_reverse = allow_reverse
        # Velocities are normalised against these before they become duty, so
        # the full calibrated band is reachable. Without it a command in m/s
        # was fed straight in as if it were already a 0..1 demand, and the top
        # of the band could never be reached: 0.25 m/s produced 7.70 of a
        # 7.6-8.0 range, leaving every speed bunched just above the deadband
        # where this ESC runs roughly.
        self.max_linear = max_linear
        self.max_reverse_linear = max_reverse_linear
        self.max_angular = max_angular
        # Share of the duty band each side gets for full angular demand.
        # 0.5 was the original: a pivot used half of each motor's band, so
        # turns ran at half the speed the motors could give. 1.0 doubles the
        # real turn rate for the same command (and tightens arcs the same
        # way). The IMU closes turns on measured heading either way.
        self.turn_mix = turn_mix

    def duty_for(self, demand, trim=0.0):
        """Map a demand in [-1, 1] to a PWM duty percentage."""
        if demand != demand:                       # NaN
            return self.neutral
        if abs(demand) <= DEADBAND:
            return self.neutral

        if demand > 0:
            span = self.max_forward - self.min_forward
            duty = self.min_forward + span * min(demand, 1.0) + trim
            # Forward can never fall below neutral, whatever the trim does.
            return _clamp(duty, self.neutral, self.max_forward)

        if not self.allow_reverse:
            # Reverse is refused rather than silently turned into forward.
            return self.neutral
        span = self.min_reverse - self.max_reverse
        duty = self.min_reverse - span * min(-demand, 1.0) + trim
        # Reverse can never rise above neutral, whatever the trim does.
        return _clamp(duty, self.max_reverse, self.neutral)

    def normalise(self, linear, angular):
        """Scale a velocity command to the -1..1 demand the duty map expects."""
        reference = self.max_linear if linear >= 0 else self.max_reverse_linear
        linear_demand = _clamp(linear / reference, -1.0, 1.0) if reference > 0 else 0.0
        angular_demand = (_clamp(angular / self.max_angular, -1.0, 1.0)
                          if self.max_angular > 0 else 0.0)
        return linear_demand, angular_demand

    def mix(self, linear, angular):
        """Differential mix; returns demands in [-1, 1] per side.

        With reverse enabled a pure rotation spins the wheels in opposite
        directions, so the rover turns about its own centre. Without it, the
        inner wheel is held at neutral and the rover pivots about that wheel
        instead -- a much wider arc, which is why turning on the spot needs
        reverse.
        """
        linear_demand, angular_demand = self.normalise(linear, angular)
        left = linear_demand - angular_demand * self.turn_mix
        right = linear_demand + angular_demand * self.turn_mix
        floor = -1.0 if self.allow_reverse else 0.0
        return _clamp(left, floor, 1.0), _clamp(right, floor, 1.0)

    def duties(self, linear, angular):
        """Map a Twist to ``(left_duty, right_duty)``."""
        left, right = self.mix(linear, angular)
        return (self.duty_for(left, self.left_trim),
                self.duty_for(right, self.right_trim))


def _clamp(value, low, high):
    return max(low, min(value, high))

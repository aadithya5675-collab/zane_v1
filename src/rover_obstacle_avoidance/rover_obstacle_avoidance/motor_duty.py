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

import math

#: Demands smaller than this count as "stop" rather than a very slow crawl.
DEADBAND = 0.01


class DutyProfile:
    """The measured PWM calibration for one rover."""

    def __init__(self, neutral=7.5, min_forward=7.6, max_forward=8.0,
                 min_reverse=7.2, max_reverse=7.0,
                 left_trim=0.0, right_trim=0.0, allow_reverse=False,
                 max_linear=0.25, max_reverse_linear=0.10, max_angular=1.0,
                 turn_mix=0.5, wheel_model=False, track_effective=1.54,
                 forward_curve=None, reverse_curve=None, stop_fraction=0.5,
                 turn_breakaway=0.28, breakaway_ramp=0.15, pivot_duty=None, arc_mix=False):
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
        # The measured wheel-speed model (``wheel_model``). Floor test on
        # 2026-10-24 found the old normalised map badly wrong on this ESC:
        # 0.12 m/s commanded drove at 0.45-0.55 m/s, the 0.025 m/s reverse at
        # 0.6 m/s, and arcs barely turned because the inner wheel could not
        # go slower than the ESC's minimum. Instead each side's real speed is
        # worked out -- v -/+ w * track_effective / 2 -- and turned into duty
        # through speed/duty pairs measured with the LiDAR on that floor.
        # Turning is not linear on a skid-steer: the tyres must be made to
        # slip before the body rotates at all. Pivot rates measured on the
        # floor -- 0.07 rad/s at 0.33 m/s per side, 0.4 at 0.6, 0.8 at 0.9 --
        # fit rate = (side_speed - turn_breakaway) * 2 / track_effective with
        # a 0.28 m/s breakaway and a 1.54 m effective track. So the turning
        # part of each side's speed is breakaway + |w| * track / 2: a
        # commanded rate then turns at that rate, instead of a 0.22 rad/s
        # turn creeping at 4 deg/s. Rates below ``breakaway_ramp`` cannot be
        # produced at all and are driven straight. A side asked
        # for less than ``stop_fraction`` of the slowest measured speed is
        # stopped rather than jumped up to that speed.
        self.wheel_model = bool(wheel_model)
        self.track_effective = float(track_effective)
        self.turn_breakaway = float(turn_breakaway)
        self.breakaway_ramp = float(breakaway_ramp)
        self.forward_curve = sorted(forward_curve or
                                    [(0.07, 7.81), (0.25, 7.85),
                                     (0.40, 7.90), (0.55, 8.00)])
        self.reverse_curve = sorted(reverse_curve or
                                    [(0.29, 7.18), (0.54, 7.15),
                                     (0.62, 7.10)])
        self.stop_fraction = float(stop_fraction)
        # Turning on the spot (no forward speed): both pairs the SAME distance
        # from neutral, opposite ways -- left pair -k, right pair +k for a left
        # turn (operator, 2026-12-08: "turning effortless"). The speed curves
        # gave the forward side 0.83 and the reverse side 0.67 for one rate.
        # (k at a slow turn, k at max_angular); None = the curves as before.
        self.pivot_duty = None if pivot_duty is None else tuple(float(k) for k in pivot_duty)
        # moving forward: plain v -/+ w * track / 2 (the breakaway was measured
        # on the spot; on the move it turned a gentle correction into a pivot)
        self.arc_mix = bool(arc_mix)

    def wheel_speeds(self, linear, angular):
        """Real (left, right) side speeds in m/s for a Twist."""
        magnitude = abs(angular)
        if self.arc_mix and abs(linear) > 0.02:
            half = angular * self.track_effective / 2.0
            return linear - half, linear + half
        if magnitude < self.breakaway_ramp:
            # Too gentle to rotate a skid-steer at all. Splitting it across
            # the sides only stops one of them, and one side alone does not
            # move the rover (floor run: 29 s stalled on a 0.07 rad/s arc).
            # Drive it straight; the gyro and the next plan correct course.
            return linear, linear
        half = (self.turn_breakaway
                + magnitude * self.track_effective / 2.0)
        half = math.copysign(half, angular)
        return linear - half, linear + half

    def duty_for_speed(self, speed, trim=0.0):
        """Duty for one side to move at ``speed`` m/s (wheel model)."""
        if speed != speed:                         # NaN
            return self.neutral
        if speed >= 0.0:
            curve = self.forward_curve
            if speed < curve[0][0] * self.stop_fraction:
                return self.neutral
            duty = _interpolate(speed, curve) + trim
            return _clamp(duty, self.neutral, self.max_forward)
        if not self.allow_reverse:
            return self.neutral
        curve = self.reverse_curve
        if -speed < curve[0][0] * self.stop_fraction:
            return self.neutral
        duty = _interpolate(-speed, curve) + trim
        return _clamp(duty, self.max_reverse, self.neutral)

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
        if self.pivot_duty is not None and abs(linear) < 1e-3 and angular != 0.0:
            low, high = self.pivot_duty
            k = low + (high - low) * min(abs(angular) / max(self.max_angular, 1e-6), 1.0)
            k = math.copysign(k, angular)
            return self.neutral - k + self.left_trim, self.neutral + k + self.right_trim
        if self.wheel_model:
            left, right = self.wheel_speeds(linear, angular)
            return (self.duty_for_speed(left, self.left_trim),
                    self.duty_for_speed(right, self.right_trim))
        left, right = self.mix(linear, angular)
        return (self.duty_for(left, self.left_trim),
                self.duty_for(right, self.right_trim))


def _interpolate(x, curve):
    """Piecewise-linear duty for speed ``x`` on sorted (speed, duty) pairs.

    Below the first point: the first duty (the slowest the ESC does
    reliably). Above the last: carried on along the last segment, and the
    caller clamps to the calibrated band.
    """
    if x <= curve[0][0] or len(curve) == 1:
        return curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = curve[-2], curve[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


def _clamp(value, low, high):
    return max(low, min(value, high))

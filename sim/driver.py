"""Hand driving that feels like the real rover: an RC transmitter's trigger
and wheel, feeding the rover's own calibrated duty map.

GTA-style keys, held rather than tapped:

    W / S       throttle; S brakes while rolling forward, then reverses
    A / D       steer -- the sides run apart (skid steering); standing still
                the rover pivots on the spot
    Shift       precision: half throttle, gentler steering
    Space       handbrake: both ESCs to neutral, whose drag brake stops it
    R / F       curl / tip the bucket while held
    1 / 2 / 3   bucket to dig / carry / dump

The keys make a demand per side in -1..1 that goes through the same
DutyProfile the rover's motor driver uses (rover_params.yaml: forward
7.8-8.2 % duty, reverse 7.2-6.8 %). Full W is the real rover's top speed and
every throttle position is a PWM the Pi would really write. What makes it
feel like driving rather than switching is only what a transmitter adds: the
trigger takes a moment to squeeze and snaps back when let go.
"""
import math

from arena3d import CARRY

DUMP = math.radians(-110.0)

MODES = ('neutral', 'drive', 'brake', 'reverse', 'handbrake', 'paused')


def _approach(value, target, step):
    if value < target:
        return min(value + step, target)
    return max(value - step, target)


class Driver:
    """Held keys -> (left duty, right duty, bucket target), every frame."""

    THROTTLE_RISE = 2.0          # per second: 0 to full trigger in 0.5 s
    THROTTLE_FALL = 6.0          # per second: the trigger springs back
    STEER_RATE = 3.5             # per second
    REVERSE_LIMIT = 0.7          # the ESC's reverse runs slower than forward
    BRAKE_ABOVE = 0.06           # m/s: faster than this, the opposite key brakes
    PRECISE = 0.5                # Shift scales throttle and steering by this
    BUCKET_RATE = math.radians(90.0)
    PRESETS = {1: 0.0, 2: CARRY, 3: DUMP}

    def __init__(self, profile, bucket=CARRY, limits=(-math.radians(135), math.radians(135))):
        """``profile`` is the rover's DutyProfile (arena.profile)."""
        self.profile = profile
        self.limits = limits
        self.throttle = 0.0      # the trigger, -1..1
        self.steer = 0.0         # the wheel, -1 (right) .. 1 (left)
        self.bucket = bucket
        self.mode = 'neutral'
        self.left = self.right = 0.0
        self.duty = (profile.neutral, profile.neutral)

    def preset(self, n):
        """Bucket to a pose: 1 dig, 2 carry, 3 dump."""
        if n in self.PRESETS:
            self.bucket = self.PRESETS[n]

    def nudge_bucket(self, degrees):
        """Step the bucket target (Insert/Delete)."""
        self.bucket = min(max(self.bucket + math.radians(degrees), self.limits[0]), self.limits[1])

    def update(self, dt, drive=0.0, steer=0.0, bucket=0.0, handbrake=False, precise=False,
               speed=0.0):
        """One frame of held keys (each -1..1) at the rover's forward
        ``speed`` (m/s). Returns (left duty %, right duty %, bucket rad)."""
        scale = self.PRECISE if precise else 1.0
        if handbrake:
            target, self.mode = 0.0, 'handbrake'
        elif drive > 0.0 and speed < -self.BRAKE_ABOVE:
            target, self.mode = 0.0, 'brake'
        elif drive < 0.0 and speed > self.BRAKE_ABOVE:
            target, self.mode = 0.0, 'brake'
        elif drive > 0.0:
            target, self.mode = drive * scale, 'drive'
        elif drive < 0.0:
            target, self.mode = drive * scale * self.REVERSE_LIMIT, 'reverse'
        else:
            target, self.mode = 0.0, 'neutral'
        squeezing = abs(target) > abs(self.throttle) and target * self.throttle >= 0.0
        rate = self.THROTTLE_RISE if squeezing else self.THROTTLE_FALL
        self.throttle = _approach(self.throttle, target, rate * dt)
        self.steer = _approach(self.steer, steer * scale, self.STEER_RATE * dt)

        # Tank mix, scaled so the larger side is at most full: at full lock
        # the inner side stops (its ESC's drag brake holds it) and the rover
        # carves about the inner wheels; standing still, the sides run
        # opposite and it pivots. Skid steering on sand shrugs off small
        # differences -- the tyres' lateral grip holds the line -- so it is
        # the ends of the stick that turn it. A always yaws the rover left,
        # forwards or backwards, as the production mixer does.
        turn = 0.0 if handbrake else self.steer
        left, right = self.throttle - turn, self.throttle + turn
        big = max(1.0, abs(left), abs(right))
        self.left, self.right = left / big, right / big
        p = self.profile
        self.duty = (p.duty_for(self.left, p.left_trim), p.duty_for(self.right, p.right_trim))

        self.bucket += bucket * self.BUCKET_RATE * dt
        self.bucket = min(max(self.bucket, self.limits[0]), self.limits[1])
        return self.duty[0], self.duty[1], self.bucket

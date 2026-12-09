"""The bucket: two 270-degree servos driven straight from the Pi (2026-12-04).

  lift  -- raises and lowers the two arms (servo on the deck, GPIO 18)
  tilt  -- tips the bucket on the arms' ends (servo at the bucket, GPIO 19)

Commands are named poses and short sequences of poses; every move is ramped
at ``speed`` degrees per second so the arms never slam, and every angle is
clamped to the servo's limits. The pose angles are placeholders until tuned
on the rover (wheels on the bench, no sand first).

Pure Python, no ROS or GPIO: unit-tested on its own. excavator_node.py turns
``Excavator.step`` into pulses.
"""
import math

# Pose = (lift deg, tilt deg). Placeholders: tune with `SET` / `POSE` commands.
POSES = {
    'stow':  (200.0, 160.0),   # arms up, bucket curled: driving
    'carry': (170.0, 150.0),   # arms a little lower, bucket level and closed
    'dig1':  (110.0, 100.0),   # bucket lip at the sand, shallow
    'dig2':  (100.0, 100.0),
    'dig3':  (90.0, 100.0),    # deepest
    'curl':  (120.0, 160.0),   # bucket rolled back to hold the sand
    'dump':  (230.0, 60.0),    # arms up high, bucket tipped forward
}

# A command is a list of (pose name, seconds to hold after reaching it).
SEQUENCES = {
    'STOW':  [('stow', 0.0)],
    'CARRY': [('carry', 0.0)],
    'DIG':   [('dig{d}', 0.5), ('curl', 0.3), ('carry', 0.0)],
    'DUMP':  [('dump', 1.5), ('carry', 0.0)],
}


class Servo:
    """A hobby servo: ``range_deg`` over ``min_us``..``max_us`` pulses."""

    def __init__(self, range_deg=270.0, min_us=500, max_us=2500, low=0.0, high=270.0):
        self.range_deg, self.min_us, self.max_us = float(range_deg), int(min_us), int(max_us)
        self.low, self.high = float(low), float(high)

    def clamp(self, deg):
        return min(self.high, max(self.low, float(deg)))

    def pulse(self, deg):
        """Pulse width (us) for an angle, after clamping."""
        deg = self.clamp(deg)
        return int(round(self.min_us + (self.max_us - self.min_us) * deg / self.range_deg))


class Excavator:
    """Where the two servos are, where they are going, and what is next."""

    def __init__(self, lift=None, tilt=None, speed=60.0, poses=None):
        self.lift, self.tilt = lift or Servo(), tilt or Servo()
        self.speed = float(speed)                 # deg/s, both servos
        self.poses = dict(POSES if poses is None else poses)
        self.angles = None                        # unknown until the first command
        self._queue = []                          # [(lift, tilt, hold s)]
        self._target = None
        self._hold = 0.0
        self.state = 'IDLE'                       # IDLE, MOVING, HOLDING, ROUTINE
        self.command = ''
        # bucket_routines: EXCAVATE / DUMP / IDLE; ``drive`` is the forward
        # speed the routine wants now (m/s), ``rest`` is True once a routine
        # has put the bucket at idle (the lift may then go without pulses).
        from rover_obstacle_avoidance.bucket_routines import BucketConfig
        self.bucket = BucketConfig()
        self._routine, self._t = None, 0.0
        self.drive = 0.0
        self.rest = False

    # ----------------------------------------------------------- commands
    def handle(self, text):
        """One command line; returns a reply. Unknown commands change nothing."""
        words = text.strip().split()
        if not words:
            return 'ERR empty'
        cmd = words[0].upper()
        self.rest = False
        try:
            if cmd in ('EXCAVATE', 'DUMP', 'IDLE'):
                from rover_obstacle_avoidance import bucket_routines as br
                start = self.angles or self.bucket.idle
                build = {'EXCAVATE': br.excavate, 'DUMP': br.dump}.get(cmd)
                self._routine = build(self.bucket, start) if build else br.go_idle(self.bucket, start)
                self._t, self._queue, self._target = 0.0, [], None
                self.state, self.command = 'ROUTINE', cmd
                return f'OK {cmd} {self._routine.duration:.1f}s'
            if cmd in SEQUENCES:
                depth = int(words[1]) if len(words) > 1 else 2
                if not 1 <= depth <= 3:
                    return 'ERR depth 1-3'
                steps = [(self.poses[name.format(d=depth)], hold)
                         for name, hold in SEQUENCES[cmd]]
                self._start(cmd, [(p[0], p[1], h) for p, h in steps])
            elif cmd == 'SET':                    # SET LIFT|TILT deg
                axis, deg = words[1].lower(), float(words[2])
                if axis not in ('lift', 'tilt'):
                    return 'ERR axis lift|tilt'
                lift, tilt = self.angles or self.poses['stow']
                if axis == 'lift':
                    lift = deg
                else:
                    tilt = deg
                self._start(cmd, [(lift, tilt, 0.0)])
            elif cmd == 'POSE':                   # POSE name lift tilt: tune a pose
                name = words[1].lower()
                if name not in self.poses:
                    return 'ERR pose ' + '|'.join(self.poses)
                self.poses[name] = (self.lift.clamp(words[2]), self.tilt.clamp(words[3]))
                return f'OK POSE {name} {self.poses[name][0]:.0f} {self.poses[name][1]:.0f}'
            elif cmd == 'CONFIG':                 # CONFIG name v [v ...]: tune a routine value
                name = words[1].lower()
                current = getattr(self.bucket, name, None)
                if name.startswith('_') or current is None:
                    return 'ERR config name'
                values = [float(w) for w in words[2:]]
                if isinstance(current, tuple):
                    if len(values) != len(current):
                        return f'ERR config {name} wants {len(current)} numbers'
                    setattr(self.bucket, name, tuple(values))
                else:
                    if len(values) != 1:
                        return f'ERR config {name} wants 1 number'
                    setattr(self.bucket, name, values[0])
                return f'OK CONFIG {name} {getattr(self.bucket, name)}'
            elif cmd == 'STOP':
                self._queue, self._target, self.state = [], None, 'IDLE'
                self._routine, self.drive = None, 0.0
            else:
                return f'ERR unknown {cmd}'
        except (IndexError, ValueError):
            return f'ERR usage {cmd}'
        return f'OK {cmd}'

    def _start(self, name, steps):
        self._routine, self.drive = None, 0.0
        self.command = name
        self._queue = [(self.lift.clamp(a), self.tilt.clamp(b), h) for a, b, h in steps]
        self._next()

    def _next(self):
        if self._queue:
            *self._target, self._hold = self._queue.pop(0)
            self.state = 'MOVING'
        else:
            self._target, self.state = None, 'IDLE'

    # --------------------------------------------------------------- tick
    def step(self, dt):
        """Advance by ``dt`` s; returns (lift deg, tilt deg) or None (no pulses yet)."""
        if self._routine is not None:
            self._t += dt
            lift, tilt, self.drive = self._routine.sample(self._t)
            self.angles = (self.lift.clamp(lift), self.tilt.clamp(tilt))
            if self._t >= self._routine.duration:
                self._routine, self.drive, self.state = None, 0.0, 'IDLE'
                self.rest = True
            return self.angles
        if self._target is None and self.state != 'HOLDING':
            return self.angles
        if self.angles is None:                   # first move: the servo jumps there
            self.angles = tuple(self._target)
        if self.state == 'MOVING':
            reach = self.speed * dt
            moved = []
            for now, goal in zip(self.angles, self._target):
                moved.append(goal if abs(goal - now) <= reach
                             else now + math.copysign(reach, goal - now))
            self.angles = tuple(moved)
            if list(self.angles) == list(self._target):
                self.state = 'HOLDING'
        elif self.state == 'HOLDING':
            self._hold -= dt
            if self._hold <= 0.0:
                self._next()
        return self.angles

    def pulses(self):
        """(lift us, tilt us) for the current angles, or None before any command."""
        if self.angles is None:
            return None
        return self.lift.pulse(self.angles[0]), self.tilt.pulse(self.angles[1])

    @property
    def busy(self):
        return self.state != 'IDLE'

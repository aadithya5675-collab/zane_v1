"""Excavate and dump as timed routines: bucket angles + drive speed over time.

Operator's sequences (2026-12-08):

  idle      lift 90, tilt 90 (tuned on sand 2026-12-09)
  excavate  tilt to 160, lift to dig_start (0), drive BACKWARD ``dig_speed`` for
            ``dig_time`` s while the tilt goes 160 -> 140, then back to idle
            without spilling
  dump      as idle, tilt to 270, drive FORWARD ``dump_speed`` for ``dump_time``
            s, back to idle

Without spilling ("inverse kinematics"): the tilt servo rides on the arms,
so the bucket's angle to the ground is phi = tilt + tilt_per_lift * lift.
Going home from a dig the bucket is first curled to its idle angle to the
ground with the arms still down, then the arms rise while the tilt makes up
for them (phi held), so the bucket never tips forward on the way up.
``tilt_per_lift`` (+1 or -1 for a tilt servo turning with the arms;
measure: raise the arms 30 deg and see which way the tilt must go to keep
the bucket level) -- a placeholder until measured.

Pure Python: Routine.sample(t) -> (lift, tilt, linear m/s); unit-tested.
excavator.py runs it; excavator_node.py turns it into pulses and a Twist.
"""
import math
from dataclasses import dataclass, field

IDLE = (90.0, 90.0)        # operator-tuned on sand 2026-12-09


@dataclass
class BucketConfig:
    idle: tuple = IDLE
    dig_start: tuple = (0.0, 160.0)     # lift, tilt at the start of the scoop
    dig_end_tilt: float = 140.0           # tilt when the drive ends
    # m/s, signed (+ forward): the bucket scoops driving backward and the rover
    # dumps driving forward (operator, 2026-12-08)
    dig_speed: float = -1.2               # while scooping
    dig_time: float = 9.0                 # s
    dump_tilt: float = 270.0
    dump_speed: float = 0.12              # while dumping (0.5 ran away, 2026-12-09)
    dump_time: float = 4.0                # s
    dump_hold: float = 1.0                # s tipped before backing off
    servo_speed: float = 60.0             # deg/s for repositioning moves
    tilt_per_lift: float = 0.0            # see the module notes; MEASURE
    # shaking while scooping loosens the sand so more gathers (operator,
    # 2026-12-09): +- lift deg, +- tilt deg, Hz
    dig_shake: tuple = (0.0, 30.0, 2.5)
    # first a slow entry: the bucket eases into the sand before the scoop
    # (operator 2026-12-09: back at 0.12 m/s for 3 s)
    dig_entry_speed: float = -0.12
    dig_entry_time: float = 3.0
    curl_share: float = 0.4               # of the way home spent curling first


@dataclass
class Segment:
    duration: float
    start: tuple                          # (lift, tilt)
    end: tuple
    linear: float = 0.0                   # m/s during the segment
    hold_phi: float = None                # keep the bucket's ground angle: tilt follows lift
    shake: tuple = None                   # (+- lift deg, +- tilt deg, Hz) on top of the path


@dataclass
class Routine:
    name: str
    segments: list = field(default_factory=list)

    @property
    def duration(self):
        return sum(s.duration for s in self.segments)

    def sample(self, t):
        """(lift, tilt, linear) at ``t`` s; after the end: the last pose, 0 m/s."""
        for seg in self.segments:
            if t < seg.duration:
                f = t / seg.duration if seg.duration > 0 else 1.0
                lift = seg.start[0] + (seg.end[0] - seg.start[0]) * f
                tilt = seg.start[1] + (seg.end[1] - seg.start[1]) * f
                if seg.hold_phi is not None:
                    tilt = seg.hold_phi[0] - seg.hold_phi[1] * lift
                if seg.shake:
                    a_lift, a_tilt, hz = seg.shake
                    w = math.sin(2 * math.pi * hz * t)
                    lift, tilt = lift + a_lift * w, tilt + a_tilt * w
                return lift, tilt, seg.linear
            t -= seg.duration
        last = self.segments[-1].end
        return last[0], last[1], 0.0


def _move(a, b, cfg, linear=0.0):
    """A plain move from pose a to b at the servo speed (both arrive together)."""
    span = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
    return Segment(max(span / cfg.servo_speed, 0.05), a, b, linear)


def home(start, cfg):
    """From ``start`` to idle without tipping the bucket forward: curl to the
    idle ground angle with the arms where they are, then raise the arms with
    the tilt making up for them."""
    k = cfg.tilt_per_lift
    idle = cfg.idle
    phi = idle[1] + k * idle[0]                       # the bucket's angle at idle
    curled = (start[0], phi - k * start[0])           # arms still, bucket at that angle
    lift_span = abs(idle[0] - start[0])
    up = Segment(max(lift_span / cfg.servo_speed, 0.05), curled, idle,
                 hold_phi=(phi, k))
    curl = _move(start, curled, cfg)
    return [curl, up]


def excavate(cfg, start=None):
    start = cfg.idle if start is None else start
    tilt_first = (start[0], cfg.dig_start[1])
    segs = [_move(start, tilt_first, cfg),                       # tilt to 160
            _move(tilt_first, cfg.dig_start, cfg),               # arms down to 210
            Segment(cfg.dig_entry_time, cfg.dig_start, cfg.dig_start,   # slow entry
                    cfg.dig_entry_speed),
            Segment(cfg.dig_time, cfg.dig_start,                 # scoop, shaking
                    (cfg.dig_start[0], cfg.dig_end_tilt), cfg.dig_speed,
                    shake=tuple(cfg.dig_shake) if cfg.dig_shake and cfg.dig_shake[2] > 0 else None)]
    segs += home((cfg.dig_start[0], cfg.dig_end_tilt), cfg)
    return Routine('EXCAVATE', segs)


def dump(cfg, start=None):
    start = cfg.idle if start is None else start
    tipped = (cfg.idle[0], cfg.dump_tilt)
    segs = [_move(start, cfg.idle, cfg),
            _move(cfg.idle, tipped, cfg),
            Segment(cfg.dump_hold, tipped, tipped),
            Segment(cfg.dump_time, tipped, tipped, cfg.dump_speed),
            _move(tipped, cfg.idle, cfg)]
    return Routine('DUMP', segs)


def go_idle(cfg, start):
    return Routine('IDLE', [_move(start, cfg.idle, cfg)])


def _self_check():
    shaking = excavate(BucketConfig())
    t_dig = sum(seg.duration for seg in shaking.segments[:3])
    tilts = [shaking.sample(t_dig + k * 0.05)[1] for k in range(20)]
    assert max(tilts) - min(tilts) > 20                      # the scoop shakes the sand loose
    cfg = BucketConfig(dig_shake=(0.0, 0.0, 0.0))
    r = excavate(cfg)
    assert r.sample(0.0)[:2] == IDLE
    lift, tilt, v = r.sample(r.duration + 1)
    assert (round(lift), round(tilt), v) == (round(cfg.idle[0]), round(cfg.idle[1]), 0.0)
    # the slow entry, then the scoop: arms at 210, tilt 160 -> 140
    t_in = r.segments[0].duration + r.segments[1].duration
    assert r.sample(t_in + 0.5)[2] == cfg.dig_entry_speed
    t0 = t_in + cfg.dig_entry_time
    a, b = r.sample(t0 + 0.01), r.sample(t0 + cfg.dig_time - 0.01)
    assert a[2] == b[2] == cfg.dig_speed and round(a[0]) == round(b[0]) == round(cfg.dig_start[0])
    assert abs(a[1] - 160) < 1 and abs(b[1] - 140) < 1
    # on the way up the bucket's ground angle is constant
    up = r.segments[-1]
    t_up = r.duration - up.duration
    phis = [r.sample(t_up + f * up.duration)[1] + cfg.tilt_per_lift * r.sample(t_up + f * up.duration)[0]
            for f in (0.1, 0.5, 0.9)]
    assert max(phis) - min(phis) < 1e-6
    assert all(s[2] == 0.0 for s in (r.sample(t_up + 0.1),))
    d = dump(cfg)
    tips = [d.sample(t) for t in (0.5 * d.duration,)]
    assert d.sample(d.duration + 1) == (cfg.idle[0], cfg.idle[1], 0.0)
    backing = [d.sample(t)[2] for t in [x * 0.1 for x in range(int(d.duration * 10))]]
    assert max(backing) == 0.12 and abs(sum(1 for v in backing if v > 0) * 0.1 - 4.0) < 0.2
    assert tips


if __name__ == '__main__':
    _self_check()
    print('self-check ok')

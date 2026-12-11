"""The autonomous mission as a list of steps (operator 2026-12-11), no ROS.

  go D H   drive D m from where the last step ended, H deg from the START
           heading (+ left, - right), round what blocks (the seek)
  dig      EXCAVATE (excavator_node); the navigator holds the wheels for it
  dump     DUMP
e.g. the default ``go 6 0; dig; go 4 -90; dump``. When the steps run out
it holds still (DONE).

Each leg's path is recorded relative to where that leg began (its pose and
heading), so a replay follows it whatever the bucket's own driving moved
the rover by. ``replay``: the saved legs as goal points (simplified), for a
run with the camera off -- the path it found round craters last time.
"""
import json
import math

DONE = 'DONE'


def to_leg(origin, p):
    """Point ``p`` (start frame) into the leg frame of ``origin`` (x, y, yaw)."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    dx, dy = p[0] - origin[0], p[1] - origin[1]
    return (c * dx + s * dy, -s * dx + c * dy)


def from_leg(origin, q):
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return (origin[0] + c * q[0] - s * q[1], origin[1] + s * q[0] + c * q[1])


def simplify(points, tolerance=0.15):
    """Ramer-Douglas-Peucker: the corners of a driven path, as goal points."""
    pts = [tuple(p) for p in points]
    if len(pts) < 3:
        return pts
    (ax, ay), (bx, by) = pts[0], pts[-1]
    span = math.hypot(bx - ax, by - ay) or 1e-9
    far, worst = 0, -1.0
    for i, (x, y) in enumerate(pts[1:-1], 1):
        d = abs((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / span
        if d > worst:
            far, worst = i, d
    if worst <= tolerance:
        return [pts[0], pts[-1]]
    return simplify(pts[:far + 1], tolerance)[:-1] + simplify(pts[far:], tolerance)


DEFAULT_STEPS = 'go 6 0; dig; go 4 -90; dump'


def parse(text):
    """'go 6 0; dig; go 4 -90; dump' -> [('go', 6.0, 0.0), ('dig',), ...]."""
    steps = []
    for part in text.replace('\n', ';').split(';'):
        words = part.split()
        if not words:
            continue
        kind = words[0].lower()
        if kind == 'go' and len(words) == 3:
            steps.append(('go', float(words[1]), float(words[2])))
        elif kind in ('dig', 'excavate') and len(words) == 1:
            steps.append(('dig',))
        elif kind == 'dump' and len(words) == 1:
            steps.append(('dump',))
        else:
            raise ValueError(f'mission step {part.strip()!r}: use "go METRES DEGREES", "dig" or "dump"')
    return steps


class Mission:
    def __init__(self, steps=DEFAULT_STEPS, replay=None, bucket_timeout=60.0, spacing=0.05):
        self.steps = parse(steps) if isinstance(steps, str) else list(steps)
        self.replay = replay                  # {'leg0': [...], ...} leg frames
        self.bucket_timeout = bucket_timeout
        self.spacing = spacing
        self.index = -1
        self.legs = {}
        self._origin = None
        self._start_yaw = None
        self._since = 0.0
        self._busy_seen = False

    @property
    def phase(self):
        if self.index < 0:
            return None
        if self.index >= len(self.steps):
            return DONE
        step = self.steps[self.index]
        return f'{self.index + 1}/{len(self.steps)} {" ".join(str(w) for w in step)}'

    def _next(self, pose):
        """Start the next step: (goals, command, hold)."""
        self.index += 1
        self._since, self._busy_seen = 0.0, False
        if self.index >= len(self.steps):
            return None, None, True
        step = self.steps[self.index]
        if step[0] == 'go':
            _, dist, deg = step
            self._origin = (pose[0], pose[1], self._start_yaw + math.radians(deg))
            name = f'leg{self.index}'
            self.legs[name] = []
            if self.replay and len(self.replay.get(name, [])) >= 2:
                pts = simplify(self.replay[name])[1:]      # its corners, not where it starts
                return [from_leg(self._origin, q) for q in pts], None, False
            return [from_leg(self._origin, (dist, 0.0))], None, False
        return None, 'EXCAVATE' if step[0] == 'dig' else 'DUMP', True

    def step(self, pose, arrived, bucket, dt):
        """One cycle. ``pose`` (x, y, yaw) start frame, ``arrived`` the seek's
        goal reached, ``bucket`` excavator state ('IDLE', 'ROUTINE', ...).
        Returns (goals or None, bucket command or None, hold the wheels)."""
        self._since += dt
        if self.index < 0:
            self._start_yaw = pose[2]
            return self._next(pose)
        if self.index >= len(self.steps):
            return None, None, True                      # DONE: hold
        kind = self.steps[self.index][0]
        if kind == 'go':
            path = self.legs[f'leg{self.index}']
            q = to_leg(self._origin, pose)
            if not path or math.hypot(q[0] - path[-1][0], q[1] - path[-1][1]) >= self.spacing:
                path.append(q)
            return self._next(pose) if arrived else (None, None, False)
        if bucket not in (None, 'IDLE'):
            self._busy_seen = True
        if (self._busy_seen and bucket == 'IDLE') or self._since > self.bucket_timeout:
            return self._next(pose)
        return None, None, True

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.legs, f)

    @staticmethod
    def load(path):
        with open(path) as f:
            return json.load(f)


def _self_check():
    m = Mission('go 6 0; dig; go 4 -90; dump')
    goals, cmd, hold = m.step((0.0, 0.0, 0.1), False, 'IDLE', 0.1)
    assert cmd is None and not hold and abs(goals[0][0] - 6 * math.cos(0.1)) < 1e-9
    for k in range(1, 61):                            # drives there, a bend round something
        m.step((k * 0.1, 0.3 * math.sin(k / 10), 0.1), False, 'IDLE', 0.1)
    assert m.step((6.0, 0.6, 0.1), True, 'IDLE', 0.1) == (None, 'EXCAVATE', True)
    assert m.step((6.0, 0.6, 0.1), False, 'IDLE', 0.1)[2]                  # not started yet: hold
    assert m.step((5.5, 0.6, 0.1), False, 'ROUTINE', 0.1)[2]               # digging: hold
    goals, cmd, hold = m.step((5.0, 0.6, 0.1), False, 'IDLE', 0.1)         # done: leg 2
    h = 0.1 - math.pi / 2                                                   # right of the START heading
    assert not hold and abs(goals[0][0] - (5.0 + 4 * math.cos(h))) < 1e-9
    m.step((5.0, -1.0, h), False, 'IDLE', 0.1)
    assert m.step((5.0, -3.4, h), True, 'IDLE', 0.1)[1] == 'DUMP'
    m.step((5.0, -3.4, h), False, 'ROUTINE', 0.1)
    m.step((5.0, -3.4, h), False, 'IDLE', 0.1)
    assert m.phase == DONE and m.step((5.0, -3.4, h), False, 'IDLE', 0.1)[2]
    # replay: leg 0's corners, from a start placed 0.2 m to the left
    r = Mission(replay=m.legs)
    goals, _, _ = r.step((0.0, 0.2, 0.1), False, 'IDLE', 0.1)
    end = from_leg((0.0, 0.2, 0.1), m.legs['leg0'][-1])
    assert len(goals) >= 2 and math.hypot(goals[-1][0] - end[0], goals[-1][1] - end[1]) < 1e-9
    line = [(x / 10, 0.0) for x in range(30)] + [(3.0, y / 10) for y in range(1, 20)]
    assert simplify(line) == [(0.0, 0.0), (2.9, 0.0), (3.0, 1.9)]
    assert parse('go 2 45;dump') == [('go', 2.0, 45.0), ('dump',)]
    try:
        parse('go left')
        raise AssertionError('bad step accepted')
    except ValueError:
        pass


if __name__ == '__main__':
    _self_check()
    print('self-check ok')

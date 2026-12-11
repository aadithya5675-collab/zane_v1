"""The dig-and-dump mission (operator 2026-12-11), without ROS.

  GO1   from where it is placed, ``out`` m along its start heading, round
        what blocks (the seek: goal points, right turns preferred)
  DIG   EXCAVATE (excavator_node); the navigator holds the wheels for it
  GO2   ``turn`` rad from the START heading (-pi/2: right), ``leg`` m
  DUMP  DUMP
  DONE

Each leg's path is recorded relative to where that leg began (its pose and
heading), so a replay follows it whatever the bucket's own driving moved
the rover by. ``replay``: the saved legs as goal points (simplified), for a
run with the camera off -- the path it found round craters last time.
"""
import json
import math

GO1, DIG, GO2, DUMP, DONE = 'GO1', 'DIG', 'GO2', 'DUMP', 'DONE'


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


class Mission:
    def __init__(self, out=6.0, turn=-math.pi / 2, leg=4.0, replay=None,
                 bucket_timeout=60.0, spacing=0.05):
        self.out, self.turn, self.leg = out, turn, leg
        self.replay = replay                  # {'leg1': [...], 'leg2': [...]} leg frames
        self.bucket_timeout = bucket_timeout
        self.spacing = spacing
        self.phase = None
        self.legs = {'leg1': [], 'leg2': []}
        self._origin = None
        self._start_yaw = None
        self._since = 0.0
        self._busy_seen = False

    def _goals(self, name, origin, length):
        if self.replay and len(self.replay.get(name, [])) >= 2:
            pts = simplify(self.replay[name])[1:]          # its corners, not where it starts
            return [from_leg(origin, q) for q in pts]
        return [from_leg(origin, (length, 0.0))]

    def step(self, pose, arrived, bucket, dt):
        """One cycle. ``pose`` (x, y, yaw) start frame, ``arrived`` the seek's
        goal reached, ``bucket`` excavator state ('IDLE', 'ROUTINE', ...).
        Returns (goals or None, bucket command or None, hold the wheels)."""
        self._since += dt
        if self.phase is None:
            self.phase, self._origin, self._start_yaw = GO1, tuple(pose), pose[2]
            return self._goals('leg1', self._origin, self.out), None, False
        if self.phase in (GO1, GO2):
            name = 'leg1' if self.phase == GO1 else 'leg2'
            q = to_leg(self._origin, pose)
            path = self.legs[name]
            if not path or math.hypot(q[0] - path[-1][0], q[1] - path[-1][1]) >= self.spacing:
                path.append(q)
            if arrived:
                self.phase = DIG if self.phase == GO1 else DUMP
                self._since, self._busy_seen = 0.0, False
                return None, 'EXCAVATE' if self.phase == DIG else 'DUMP', True
            return None, None, False
        if self.phase in (DIG, DUMP):
            if bucket not in (None, 'IDLE'):
                self._busy_seen = True
            done = (self._busy_seen and bucket == 'IDLE') or self._since > self.bucket_timeout
            if not done:
                return None, None, True
            if self.phase == DUMP:
                self.phase = DONE
                return None, None, True
            self.phase = GO2
            self._origin = (pose[0], pose[1], self._start_yaw + self.turn)
            return self._goals('leg2', self._origin, self.leg), None, False
        return None, None, True                      # DONE: hold

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.legs, f)

    @staticmethod
    def load(path):
        with open(path) as f:
            return json.load(f)


def _self_check():
    m = Mission(out=6.0, leg=4.0)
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
    # replay: leg 1's corners, from a start placed 0.2 m to the left
    r = Mission(replay=m.legs)
    goals, _, _ = r.step((0.0, 0.2, 0.1), False, 'IDLE', 0.1)
    end = from_leg((0.0, 0.2, 0.1), m.legs['leg1'][-1])
    assert len(goals) >= 2 and math.hypot(goals[-1][0] - end[0], goals[-1][1] - end[1]) < 1e-9
    line = [(x / 10, 0.0) for x in range(30)] + [(3.0, y / 10) for y in range(1, 20)]
    assert simplify(line) == [(0.0, 0.0), (2.9, 0.0), (3.0, 1.9)]


if __name__ == '__main__':
    _self_check()
    print('self-check ok')

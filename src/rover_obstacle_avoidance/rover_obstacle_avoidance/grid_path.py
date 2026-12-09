"""A path through what is around the rover: a grid A* in the body frame.

The seek's sidestep is one move -- turn, drive a leg, turn back -- and could
not get past a low rock on one side of the lane with a tall one beyond it on
the other (2026-12-09 fuse4: "no sidestep fits", then flailing): that needs
two legs, a slalom. Here every point (LiDAR + the camera's remembered low
obstacles and craters) marks a grid of ``cell`` m; each is grown by
``radius`` (half the body's width plus the margin) so the body's middle may
go anywhere left free; A* finds the shortest way to any cell ``goal`` m
along the goal bearing, a little pull back to that line (``line_cost``).
The path is cut to straight legs by line of sight. The seek drives only the
first leg, with its usual turn and lane checks, and plans again.

shortcut: a circle for the body (the 0.86 m length shows only through the
seek's lane and pivot checks on each leg); upgrade to oriented states (x, y,
heading) if legs keep being refused there.
"""
import heapq
import math

import numpy as np

_STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def plan(points, bearing, radius=0.38, goal=2.5, cell=0.05, back=1.0, side=2.0,
         line_cost=0.3, start_clear=0.25, min_progress=0.3):
    """Waypoints [(x, y), ...] in the body frame from the rover to ``goal`` m
    along ``bearing`` (rad, body frame). If no way reaches that far (a wall
    across, indoors), to the free cell farthest along the bearing, when that
    is at least ``min_progress`` m on (grid4: giving up there handed it back
    to the old fallbacks, which flailed). None if not even that."""
    c, s = math.cos(bearing), math.sin(bearing)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    # into the goal frame: +u along the bearing, +v to its left
    u = pts[:, 0] * c + pts[:, 1] * s
    v = -pts[:, 0] * s + pts[:, 1] * c
    nu, nv = int(round((goal + back + radius) / cell)) + 1, int(round(2 * side / cell)) + 1
    u0 = -back

    def cell_of(uu, vv):
        return int(round((uu - u0) / cell)), int(round((vv + side) / cell))

    occ = np.zeros((nu, nv), bool)
    iu = np.round((u - u0) / cell).astype(int)
    iv = np.round((v + side) / cell).astype(int)
    ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    occ[iu[ok], iv[ok]] = True
    # grow by the radius (a disc), the free space for the body's middle
    r = int(math.ceil(radius / cell))
    blocked = np.zeros_like(occ)
    ys, xs = np.nonzero(occ)
    disc = [(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if a * a + b * b <= r * r]
    for a, b in disc:
        ia, ib = ys + a, xs + b
        keep = (ia >= 0) & (ia < nu) & (ib >= 0) & (ib < nv)
        blocked[ia[keep], ib[keep]] = True
    # where it stands is free (it is there), and a little round it, to leave
    sa, sb = cell_of(0.0, 0.0)
    k = int(start_clear / cell)
    blocked[max(0, sa - k):sa + k + 1, max(0, sb - k):sb + k + 1] = False
    goal_row = cell_of(goal, 0.0)[0]
    centre = cell_of(0.0, 0.0)[1]

    def h(a, b):
        return max(0, goal_row - a) * cell

    best = {(sa, sb): 0.0}
    came = {}
    heap = [(h(sa, sb), 0.0, sa, sb)]
    end = None
    far = ((sa, -0.0), (sa, sb))            # (row, -cost), cell: the farthest reached
    while heap:
        _, g, a, b = heapq.heappop(heap)
        if g > best.get((a, b), 1e9) + 1e-9:
            continue
        if a >= goal_row:
            end = (a, b)
            break
        if (a, -g) > far[0]:
            far = ((a, -g), (a, b))
        for da, db in _STEPS:
            na, nb = a + da, b + db
            if not (0 <= na < nu and 0 <= nb < nv) or blocked[na, nb]:
                continue
            ng = g + cell * math.hypot(da, db) + line_cost * cell * abs(nb - centre) * cell
            if ng < best.get((na, nb), 1e9):
                best[(na, nb)] = ng
                came[(na, nb)] = (a, b)
                heapq.heappush(heap, (ng + h(na, nb), ng, na, nb))
    if end is None:
        if (far[1][0] - sa) * cell < min_progress:
            return None
        end = far[1]
    path = [end]
    while path[-1] in came:
        path.append(came[path[-1]])
    path.reverse()

    def free_line(p, q):
        n = max(abs(q[0] - p[0]), abs(q[1] - p[1]), 1)
        for t in np.linspace(0, 1, n + 1):
            a = int(round(p[0] + (q[0] - p[0]) * t))
            b = int(round(p[1] + (q[1] - p[1]) * t))
            if blocked[a, b]:
                return False
        return True

    legs, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not free_line(path[i], path[j]):
            j -= 1
        legs.append(path[j])
        i = j
    out = []
    for a, b in legs[1:]:
        uu, vv = u0 + a * cell, b * cell - side
        out.append((uu * c - vv * s, uu * s + vv * c))
    return out


def _self_check():
    # open ground: one straight leg along the bearing
    p = plan(np.empty((0, 2)), 0.0)
    assert len(p) == 1 and abs(p[0][1]) < 0.06 and p[0][0] >= 2.5 - 0.06
    # fuse4's scene: a low rock on the left of the lane at 0.9 m, a tall one
    # at 1.4 m a little right, a wall 0.65 m to the left -> two legs, the
    # first to the right of both
    rock = [(0.9, y) for y in np.arange(0.11, 0.40, 0.03)]
    tall = [(1.4, y) for y in np.arange(-0.30, -0.05, 0.03)]
    wall = [(x, 0.65) for x in np.arange(-0.5, 2.5, 0.05)]
    p = plan(np.array(rock + tall + wall), 0.0)
    assert p is not None and len(p) >= 2, p
    assert p[0][1] < -0.2                          # out to the right first
    # walled in on three sides
    box = ([(x, 0.5) for x in np.arange(-1, 3, 0.05)] + [(x, -0.5) for x in np.arange(-1, 3, 0.05)]
           + [(1.0, y) for y in np.arange(-0.5, 0.55, 0.05)])
    p = plan(np.array(box), 0.0)                     # a dead end: in no farther than it goes
    assert p is None or p[-1][0] <= 0.65, p
    # a wall across 1.6 m ahead: not to 2.5 m, but on as far as it goes
    wall2 = [(1.6, y) for y in np.arange(-2.0, 2.0, 0.05)]
    p = plan(np.array(wall2 + rock), 0.0)
    assert p is not None and 0.8 < p[-1][0] < 1.3, p


if __name__ == '__main__':
    _self_check()
    print('self-check ok')

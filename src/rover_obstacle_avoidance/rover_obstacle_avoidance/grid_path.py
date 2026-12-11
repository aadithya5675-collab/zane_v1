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
         line_cost=0.3, start_clear=0.25, min_progress=0.3, left_cost=1.0):
    """Waypoints [(x, y), ...] in the body frame from the rover to ``goal`` m
    along ``bearing`` (rad, body frame). If no way reaches that far (a wall
    across, indoors), to the free cell farthest along the bearing, when that
    is at least ``min_progress`` m on (grid4: giving up there handed it back
    to the old fallbacks, which flailed). None if not even that.
    ``left_cost`` scales the pull back to the line on its left: > 1 goes
    round on the right when both sides are open (operator 2026-12-11)."""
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
            off = (nb - centre) * cell
            ng = g + cell * math.hypot(da, db) + line_cost * cell * abs(off) * (left_cost if off > 0 else 1.0)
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


def _right_check():
    # a post dead ahead, open both ways: round it on the right when left costs more
    post = [(1.2, y) for y in np.linspace(-0.1, 0.1, 5)]
    right = plan(post, 0.0, goal=2.5, left_cost=3.0)
    assert right and min(y for _, y in right) < -0.2, right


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




def plan_oriented(points, bearing, front, rear, half_width, margin=0.12, turn_margin=0.06,
                  goal=2.5, cell=0.05, step=0.10, headings=32, back=1.2, side=1.8,
                  turn_cost=0.04, min_progress=0.3, start_clear=0.0, hard=0.04,
                  near_cost=0.4):
    """A path for the rover's real shape: states (x, y, heading), moves 'drive
    ``step`` straight' or 'turn on the spot by one heading step'. Free space
    per heading = the obstacles grown by the footprint at that heading (+
    ``margin`` to drive, ``turn_margin`` while turning on the spot, checked at
    every heading passed). The circle in ``plan`` fitted where the 86 cm body
    did not, its legs were refused and the old fallbacks flailed (map1/map2).

    ``margin`` is soft: closer than it costs ``near_cost`` per step, only
    ``hard`` (around the real outline) is never crossed -- with a thing 11 cm
    off the side every move broke a hard 12 cm margin and no path came back
    (ori1/ori2; the old fallbacks drove at a low rock). Turning on the spot
    keeps ``turn_margin`` hard.

    Returns [(turn rad, length m), ...] in the body frame -- turn to the
    heading, drive that far -- to ``goal`` m along ``bearing``, or to the
    farthest free state along it (>= ``min_progress`` m on); None if none.
    """
    import cv2
    c0, s0 = math.cos(bearing), math.sin(bearing)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    # nothing can be where the rover is: remembered camera points drift under
    # it (dead reckoning; a low rock's cut-off copies 13 cm ahead, then driven
    # onto) and left no first move -- no path at the first stop (ori1-3)
    inside = ((pts[:, 0] < front + hard) & (pts[:, 0] > -rear - hard)
              & (np.abs(pts[:, 1]) < half_width + hard))
    pts = pts[~inside]
    u = pts[:, 0] * c0 + pts[:, 1] * s0
    v = -pts[:, 0] * s0 + pts[:, 1] * c0
    nu, nv = int(round((goal + back + 1.0) / cell)) + 1, int(round(2 * side / cell)) + 1
    occ = np.zeros((nu, nv), np.uint8)
    iu = np.round((u + back) / cell).astype(int)
    iv = np.round((v + side) / cell).astype(int)
    ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    occ[iu[ok], iv[ok]] = 1
    angles = bearing * 0 + np.arange(headings) * 2 * math.pi / headings   # goal frame

    def kernel(theta, pad):
        # the footprint, grown by pad, at heading theta (goal frame), as a
        # dilation kernel over (u, v) cells
        corners = np.array([(front + pad, half_width + pad), (front + pad, -half_width - pad),
                            (-rear - pad, -half_width - pad), (-rear - pad, half_width + pad)])
        c, s = math.cos(theta), math.sin(theta)
        rot = corners @ np.array([[c, s], [-s, c]])
        r = int(math.ceil(np.abs(rot).max() / cell)) + 1
        k = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        poly = np.round(rot / cell).astype(np.int32) + r
        cv2.fillConvexPoly(k, poly[:, ::-1].copy(), 1)       # (row=u, col=v)
        return k

    drive_free = [cv2.dilate(occ, kernel(a, hard)) == 0 for a in angles]
    roomy = [cv2.dilate(occ, kernel(a, margin)) == 0 for a in angles]
    # turning on the spot sweeps the corners between headings: a turn step
    # into heading h is free only if every heading within a step either side
    # is (ori4: the exact pivot check refused a turn the end-headings allowed)
    dstep = 2 * math.pi / headings

    def swept(a, pad):
        ks = [kernel(a + f * dstep, pad) for f in (-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0)]
        r = max(k.shape[0] for k in ks) // 2
        out = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        for k in ks:
            o = r - k.shape[0] // 2
            out[o:o + k.shape[0], o:o + k.shape[1]] |= k
        return out

    turn_free = [cv2.dilate(occ, swept(a, max(turn_margin, hard))) == 0 for a in angles]
    su, sv = int(round(back / cell)), int(round(side / cell))
    k = max(1, int(round(step / cell)))
    goal_u = int(round((goal + back) / cell))
    start_h = int(round((-bearing) % (2 * math.pi) / (2 * math.pi / headings))) % headings
    # where it stands is taken as free (it is there) -- the scan's own body
    # returns and a near miss must not block every first move
    for grid in drive_free + roomy:      # not turn_free: its first turn is checked honestly
        grid[max(0, su - 1):su + 2, max(0, sv - 1):sv + 2] = True
    start = (su, sv, start_h)
    best = {start: 0.0}
    came = {}
    heap = [(0.0, 0.0, start)]
    end, far = None, ((su, 0.0), start)
    while heap:
        _, g, (a, b, h) = heapq.heappop(heap)
        if g > best.get((a, b, h), 1e9) + 1e-9:
            continue
        if a >= goal_u:
            end = (a, b, h)
            break
        if (a, -g) > far[0]:
            far = ((a, -g), (a, b, h))
        moves = []
        th = angles[h]
        na, nb = a + int(round(k * math.cos(th))), b + int(round(k * math.sin(th)))
        if 0 <= na < nu and 0 <= nb < nv and drive_free[h][na, nb]:
            moves.append(((na, nb, h), step + (0.0 if roomy[h][na, nb] else near_cost)))
        for dh in (1, -1):
            nh = (h + dh) % headings
            if turn_free[nh][a, b] and turn_free[h][a, b]:
                moves.append(((a, b, nh), turn_cost))
        for state, cost in moves:
            ng = g + cost
            if ng < best.get(state, 1e9):
                best[state] = ng
                came[state] = (a, b, h)
                hu = max(0, goal_u - state[0]) * cell
                heapq.heappush(heap, (ng + hu, ng, state))
    if end is None:
        if (far[1][0] - su) * cell < min_progress:
            return None
        end = far[1]
    chain = [end]
    while chain[-1] in came:
        chain.append(came[chain[-1]])
    chain.reverse()
    # to [(turn from the previous heading, straight length)], body frame
    out, h_prev, run, turn = [], start_h, 0.0, 0.0
    for (a0, b0, h0), (a1, b1, h1) in zip(chain, chain[1:]):
        if h1 != h0:
            if run > 0:
                out.append((turn, run))
                turn, run = 0.0, 0.0
            d = (h1 - h0 + headings // 2) % headings - headings // 2
            turn += d * 2 * math.pi / headings
        else:
            run += step
    if run > 0 or turn:
        out.append((turn, run))
    return out


def _oriented_check():
    fr, re_, hw = 0.319, 0.541, 0.2625
    p = plan_oriented(np.empty((0, 2)), 0.0, fr, re_, hw)
    assert p and abs(p[0][0]) < 1e-9 and p[0][1] >= 2.4, p          # straight on
    rock = [(0.9, y) for y in np.arange(0.11, 0.40, 0.03)]
    tall = [(1.4, y) for y in np.arange(-0.30, -0.05, 0.03)]
    wall = [(x, 0.75) for x in np.arange(-0.5, 2.5, 0.05)]
    p = plan_oriented(np.array(rock + tall + wall), 0.0, fr, re_, hw)
    assert p is not None and p[0][0] < -0.1, p                       # turns right first
    # ori1: a thing 11 cm off the left of the bucket end -- still a way out
    beside = [(-0.40, 0.38), (-0.42, 0.37), (-0.45, 0.38)]
    p = plan_oriented(np.array(rock + tall + beside), 0.0, fr, re_, hw)
    assert p is not None, p
    # remembered points under the rover itself do not trap it
    under = [(0.2, 0.1), (0.0, -0.1), (-0.3, 0.2)]
    p = plan_oriented(np.array(rock + tall + under), 0.0, fr, re_, hw)
    assert p is not None and p[0][0] < -0.1, p


if __name__ == '__main__':
    _right_check()
    _self_check()
    _oriented_check()
    print('self-check ok')

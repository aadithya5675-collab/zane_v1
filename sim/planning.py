"""Mapping and route planning: what the rules call "navigational planning
based on location and obstacles/traversable area".

The local planner is reactive: it sees the next few metres and steers for a
bearing. Given only the straight-line bearing to the goal it walks into
pockets -- in the diagram's layout it drove itself into the corner between
the rock in the unzoned strip, the west wall and the starting zone, and
spent four minutes there. So there is a layer above it:

  ObstacleMap  a 5 cm grid over the arena, in ARENA coordinates. Every LiDAR
               return is placed with the estimated pose and counted; a cell
               is an obstacle once it has been hit on several scans, so one
               noisy return does not wall off a route. Rocks do not move, so
               nothing is forgotten except by being seen through.
  plan_route   A* over that grid, with every obstacle inflated by the body's
               half-width plus margin, and a soft cost for passing close, so
               routes keep a berth rather than shaving rocks. The arena
               boundary comes from the known arena size -- never from sensing
               the wall.

The local planner then steers for a point about a metre along the route,
and still owns every safety decision: the route is a suggestion.
"""
import heapq
import math

import numpy as np

from arena import LENGTH, WIDTH


class ObstacleMap:
    """Hit counts on a grid over the arena."""

    def __init__(self, resolution=0.05, hits_to_occupy=3, max_range=4.0):
        """``hits_to_occupy`` scans must agree before a cell counts."""
        self.res = float(resolution)
        self.nx = int(round(LENGTH / self.res))
        self.ny = int(round(WIDTH / self.res))
        self.hits = np.zeros((self.nx, self.ny), dtype=np.int16)
        self.hits_to_occupy = int(hits_to_occupy)
        self.max_range = float(max_range)

    def add_scan(self, points_body, pose):
        """Fold one scan (body-frame points) in at the estimated ``pose``."""
        if points_body.size == 0:
            return
        near = np.hypot(points_body[:, 0], points_body[:, 1]) < self.max_range
        pts = points_body[near]
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * pts[:, 0] - s * pts[:, 1]
        wy = y + s * pts[:, 0] + c * pts[:, 1]
        ix = (wx / self.res).astype(int)
        iy = (wy / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        cells = np.unique(np.column_stack((ix[ok], iy[ok])), axis=0)
        if cells.size:
            np.add.at(self.hits, (cells[:, 0], cells[:, 1]), 1)
            np.minimum(self.hits, 1000, out=self.hits)

    @property
    def occupied(self):
        """Boolean grid of cells believed to hold an obstacle."""
        return self.hits >= self.hits_to_occupy

    def cell(self, x, y):
        """Grid index of an arena point, clamped inside."""
        return (min(self.nx - 1, max(0, int(x / self.res))),
                min(self.ny - 1, max(0, int(y / self.res))))

    def centre(self, i, j):
        """Arena point at the middle of a cell."""
        return ((i + 0.5) * self.res, (j + 0.5) * self.res)


def _dilate(mask, radius_cells):
    """Grow True cells by a disc of ``radius_cells``."""
    out = mask.copy()
    r = int(math.ceil(radius_cells))
    xs, ys = np.nonzero(mask)
    if xs.size == 0:
        return out
    offsets = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
               if dx * dx + dy * dy <= radius_cells * radius_cells]
    nx, ny = mask.shape
    for dx, dy in offsets:
        ax, ay = xs + dx, ys + dy
        ok = (ax >= 0) & (ax < nx) & (ay >= 0) & (ay < ny)
        out[ax[ok], ay[ok]] = True
    return out


def cost_grid(obstacles, res, inflate=0.33, berth=0.35, fence=0.30,
              berth_cost=6.0):
    """Blocked cells and per-cell extra cost.

    ``inflate`` is the half-width of the body plus margin -- a point outside
    it can be the rover's centre without the sides touching (pivots are the
    local planner's business). ``berth`` adds a falloff cost beyond that, so
    A* prefers the middle of a gap. ``fence`` keeps routes off the arena
    boundary, from its known size alone.
    """
    blocked = _dilate(obstacles, inflate / res)
    nx, ny = obstacles.shape
    edge = int(math.ceil(fence / res))
    blocked[:edge, :] = blocked[-edge:, :] = True
    blocked[:, :edge] = blocked[:, -edge:] = True
    extra = np.zeros(obstacles.shape, dtype=float)
    steps = int(math.ceil(berth / res))
    ring = blocked.copy()
    for k in range(1, steps + 1):
        grown = _dilate(ring, 1.0)
        new = grown & ~ring
        extra[new] = berth_cost * (1.0 - k / (steps + 1))
        ring = grown
    return blocked, extra


def plan_route(grid, start, goal, inflate=0.33):
    """A* from ``start`` to ``goal`` (arena points). Returns a list of arena
    points, or None if the goal is unreachable on what is known.

    If the start cell is itself inside the inflated zone -- the rover has
    brushed close to something -- the search starts from the nearest free
    cell instead of failing.
    """
    blocked, extra = cost_grid(grid.occupied, grid.res, inflate=inflate)
    s, g = grid.cell(*start), grid.cell(*goal)
    s = _nearest_free(blocked, s)
    g = _nearest_free(blocked, g)
    if s is None or g is None:
        return None
    nx, ny = blocked.shape
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    best = {s: 0.0}
    came = {}
    frontier = [(0.0, s)]
    while frontier:
        _, cur = heapq.heappop(frontier)
        if cur == g:
            break
        base = best[cur]
        for dx, dy, step in moves:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny) or blocked[nxt]:
                continue
            cost = base + step * (1.0 + extra[nxt])
            if cost < best.get(nxt, float('inf')):
                best[nxt] = cost
                came[nxt] = cur
                h = math.hypot(g[0] - nxt[0], g[1] - nxt[1])
                heapq.heappush(frontier, (cost + h, nxt))
    if g not in best:
        return None
    path = [g]
    while path[-1] != s:
        path.append(came[path[-1]])
    path.reverse()
    return [grid.centre(i, j) for i, j in path]


def _nearest_free(blocked, cell, limit=20):
    if not blocked[cell]:
        return cell
    nx, ny = blocked.shape
    for r in range(1, limit):
        for dx in range(-r, r + 1):
            for dy in (-r, r) if abs(dx) != r else range(-r, r + 1):
                c = (cell[0] + dx, cell[1] + dy)
                if 0 <= c[0] < nx and 0 <= c[1] < ny and not blocked[c]:
                    return c
    return None


def lookahead(route, pose, distance=1.0):
    """The point ``distance`` along the route beyond the rover's nearest
    point on it -- what the local planner steers for."""
    if not route:
        return None
    pts = np.asarray(route)
    d = np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])
    i = int(np.argmin(d))
    travelled = 0.0
    for j in range(i, len(pts) - 1):
        travelled += math.hypot(*(pts[j + 1] - pts[j]))
        if travelled >= distance:
            return tuple(pts[j + 1])
    return tuple(pts[-1])

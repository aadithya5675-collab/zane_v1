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
    """Hit evidence on a grid over the arena.

    Three things keep one bad moment from walling off a route, and keep a
    mistake from lasting the whole run. Each can be switched off.

    * Hits must be *independent*. At 10 Hz, three hits is 0.3 s of the same
      glint seen from the same spot, which proves nothing. A cell only gains
      a hit if ``min_hit_interval`` seconds have passed since its last one,
      or the rover has moved ``min_hit_move`` metres since then.
    * Optional: seeing through a cell clears it (``clear_rays``, OFF by
      default). Every return proves the ray up to it was empty, so cells
      along each ray lose ``free_decrement`` -- except cells next to anything
      hit on this scan, so a ray grazing a rock's edge does not erode it.
      Off because in the full mission simulation it made things worse: a
      20-40 cm rock is not in every beam's path at every range, rays passing
      over it erased it, and the legacy planner then hit walls 139 times on
      the diagram layout. Ray clearing on a 2-D LiDAR over low rocks is
      unsafe until the beam geometry says otherwise.
    * Optional decay (``decay_per_s``), off by default because rocks do not
      move; ray clearing is what removes errors.
    """

    def __init__(self, resolution=0.05, hits_to_occupy=3, max_range=4.0,
                 min_hit_interval=0.25, min_hit_move=0.10, clear_rays=False,
                 free_decrement=1.0, decay_per_s=0.0, max_hits=20.0):
        """``hits_to_occupy`` independent hits must agree before a cell counts."""
        self.res = float(resolution)
        self.nx = int(round(LENGTH / self.res))
        self.ny = int(round(WIDTH / self.res))
        self.hits = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.hits_to_occupy = float(hits_to_occupy)
        self.max_range = float(max_range)
        self.min_hit_interval = float(min_hit_interval)
        self.min_hit_move = float(min_hit_move)
        self.clear_rays = bool(clear_rays)
        self.free_decrement = float(free_decrement)
        self.decay_per_s = float(decay_per_s)
        self.max_hits = float(max_hits)
        self._last_t = np.full((self.nx, self.ny), -np.inf)
        self._last_x = np.zeros((self.nx, self.ny))
        self._last_y = np.zeros((self.nx, self.ny))
        self._clock = 0.0
        self._previous_t = None

    def add_scan(self, points_body, pose, t=None):
        """Fold one scan (body-frame points) in at the estimated ``pose``.

        ``t`` is the scan time in seconds. Without it, calls are taken to be
        0.1 s apart, the LiDAR's period.
        """
        if t is None:
            self._clock += 0.1
            t = self._clock
        t = float(t)
        if self.decay_per_s > 0.0 and self._previous_t is not None:
            self.hits -= self.decay_per_s * max(0.0, t - self._previous_t)
            np.maximum(self.hits, 0.0, out=self.hits)
        self._previous_t = t
        if points_body.size == 0:
            return
        near = np.hypot(points_body[:, 0], points_body[:, 1]) < self.max_range
        pts = points_body[near]
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * pts[:, 0] - s * pts[:, 1]
        wy = y + s * pts[:, 0] + c * pts[:, 1]
        ix = np.floor(wx / self.res).astype(int)
        iy = np.floor(wy / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        cells = np.unique(np.column_stack((ix[ok], iy[ok])), axis=0)

        if self.clear_rays and pts.shape[0]:
            self._clear_along(x, y, wx, wy, cells)

        if cells.size:
            ci, cj = cells[:, 0], cells[:, 1]
            fresh = ((t - self._last_t[ci, cj] >= self.min_hit_interval)
                     | (np.hypot(x - self._last_x[ci, cj],
                                 y - self._last_y[ci, cj])
                        >= self.min_hit_move))
            ci, cj = ci[fresh], cj[fresh]
            self.hits[ci, cj] = np.minimum(self.hits[ci, cj] + 1.0,
                                           self.max_hits)
            self._last_t[ci, cj] = t
            self._last_x[ci, cj] = x
            self._last_y[ci, cj] = y

    def _clear_along(self, x, y, wx, wy, hit_cells):
        """Lower the evidence in cells the rays passed through."""
        protect = np.zeros((self.nx, self.ny), dtype=bool)
        if hit_cells.size:
            protect[hit_cells[:, 0], hit_cells[:, 1]] = True
            protect = _dilate(protect, 1.5)
        lengths = np.hypot(wx - x, wy - y)
        steps = np.arange(0.0, float(lengths.max()) + self.res, self.res * 0.5)
        if steps.size == 0:
            return
        # (rays, samples) grid of points along each ray, stopping two cells
        # short of the return.
        frac = steps[None, :] / np.maximum(lengths[:, None], 1e-9)
        valid = steps[None, :] < (lengths[:, None] - 2.0 * self.res)
        sx = x + frac * (wx - x)[:, None]
        sy = y + frac * (wy - y)[:, None]
        ci = np.floor(sx[valid] / self.res).astype(int)
        cj = np.floor(sy[valid] / self.res).astype(int)
        ok = (ci >= 0) & (ci < self.nx) & (cj >= 0) & (cj < self.ny)
        free = np.unique(np.column_stack((ci[ok], cj[ok])), axis=0)
        if free.size == 0:
            return
        keep = ~protect[free[:, 0], free[:, 1]]
        free = free[keep]
        self.hits[free[:, 0], free[:, 1]] = np.maximum(
            self.hits[free[:, 0], free[:, 1]] - self.free_decrement, 0.0)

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

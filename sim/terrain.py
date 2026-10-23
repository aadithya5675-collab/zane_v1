"""Deformable sand: the arena floor as a heightmap that can be dug, filled,
rutted, and that slumps to its angle of repose.

MuJoCo cannot simulate a 9 x 5 m bed of grains, so the sand is modelled the
way terramechanics simulators do it: the bulk is a heightfield (a MuJoCo
hfield, so tyres, rocks and grains collide with it), and only the sand that is
actually moving -- in the bucket, pouring out of it -- exists as rigid grains.
The two are converted into each other with volume conserved:

  carve     the bucket's collision surface pushed below the sand surface
            removes that sand; the volume becomes grains in the bucket
  deposit   a grain that lands is absorbed back into the heightmap
  compact   loaded tyres press ruts into the loose tilled surface
  relax     any slope steeper than the angle of repose avalanches, so a dug
            face caves in and a dumped pile spreads into a cone

GRID. Heights are in metres, relative to the mean undisturbed sand surface
(z = 0 in the arena frame), on a 1/64 m (15.6 mm) grid covering the arena
floor exactly: column j is x = j * RES, row i is y = i * RES. MuJoCo's hfield
uses the same order (row 0 at the lowest y), so ``data()`` is a direct copy.

The bed is 0.30 m deep (the rules' 30 cm of tilled sand), so the floor under
it is the limit on digging.
"""
import math

import cv2

import numpy as np

from arena import LENGTH, WIDTH
from msand import MSAND

RES = 1.0 / 64.0
NCOL = int(round(LENGTH / RES)) + 1          # 577, along x
NROW = int(round(WIDTH / RES)) + 1           # 321, along y
CELL_AREA = RES * RES
#: What the tyres stand on is the bed averaged over a contact patch (6-8 cm),
#: not the grain-scale crests: loose sand's ridges give way under a tyre, and
#: its sinkage is the soil model's business. A rigid grid with every rake
#: furrow and grain bump in it holds a sunk tyre like a rail -- a pivot on the
#: raked bed stalled at 0.2 deg/s. So MuJoCo gets the bed smoothed with this
#: Gaussian (in cells, 2.3 cm); the renderer, the bucket and the particles
#: keep every detail.
PATCH_SIGMA = 1.5
_PATCH_PAD = 5

#: Elevation range the hfield can represent. The bottom is the concrete under
#: 30 cm of sand; the top leaves room for a dumped pile and a tall berm.
Z_FLOOR = -0.30
Z_TOP = 0.50

#: The arena's sand is M-sand (msand.py): angular grains stand at 38 deg.
REPOSE_DEG = MSAND.repose_deg
BULK_DENSITY = MSAND.bulk_density            # kg/m^3, loose


def _smooth_noise(rng, shape, cells, octaves=1, persistence=0.5):
    """Band-limited noise: random values on a coarse lattice, bicubic-ish
    upsampled. ``cells`` is the lattice pitch in grid cells."""
    rows, cols = shape
    out = np.zeros(shape)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        gr = rows // max(cells, 1) + 3
        gc = cols // max(cells, 1) + 3
        lattice = rng.standard_normal((gr, gc))
        yi = np.linspace(0, gr - 3, rows) + 1
        xi = np.linspace(0, gc - 3, cols) + 1
        y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
        fy, fx = yi - y0, xi - x0
        # smoothstep weights: C1-continuous, no lattice creases
        sy = fy * fy * (3 - 2 * fy)
        sx = fx * fx * (3 - 2 * fx)
        a = lattice[np.ix_(y0, x0)]
        b = lattice[np.ix_(y0, x0 + 1)]
        c = lattice[np.ix_(y0 + 1, x0)]
        d = lattice[np.ix_(y0 + 1, x0 + 1)]
        top = a + (b - a) * sx[None, :]
        bot = c + (d - c) * sx[None, :]
        out += amp * (top + (bot - top) * sy[:, None])
        total += amp
        amp *= persistence
        cells = max(1, cells // 2)
    return out / total


def tilled_bed(rng, furrow_amp=0.007, furrow_pitch=0.20, mound_amp=0.018,
               grain=0.0015):
    """The undisturbed arena floor: rake furrows, gentle mounds, fine grain.

    Tilled sand has all three scales. The furrows wander a little in phase so
    they read as raked by hand, not machined.
    """
    xs = np.arange(NCOL) * RES
    ys = np.arange(NROW) * RES
    X, Y = np.meshgrid(xs, ys)
    angle = rng.uniform(-0.25, 0.25) + rng.choice([0.0, math.pi / 2])
    along = X * math.cos(angle) + Y * math.sin(angle)
    wobble = 0.6 * _smooth_noise(rng, X.shape, 64)
    furrows = furrow_amp * np.sin(2 * math.pi * along / furrow_pitch + wobble)
    furrows *= 0.6 + 0.4 * _smooth_noise(rng, X.shape, 96)
    mounds = mound_amp * _smooth_noise(rng, X.shape, 48, octaves=3)
    fine = grain * _smooth_noise(rng, X.shape, 1)
    h = furrows + mounds + fine
    return h - h.mean()


def dumped_piles(rng, zone, count=None, keep_clear=()):
    """Heaps of loose sand tipped into the excavation zone, and their centres.

    Each is a cone at the angle of repose with a rounded crown and a lumpy
    surface, the shape a loader leaves. Overlapping heaps merge (max), as
    real ones do. Returns (added heights, [(x, y, radius, height), ...]).
    """
    count = int(rng.integers(2, 4)) if count is None else int(count)
    xs = np.arange(NCOL) * RES
    ys = np.arange(NROW) * RES
    X, Y = np.meshgrid(xs, ys)
    slope = math.tan(math.radians(REPOSE_DEG - 4.0))
    add = np.zeros_like(X)
    piles = []
    span = (zone.y_max - zone.y_min) / count
    for k in range(count):
        height = float(rng.uniform(0.18, 0.28))
        radius = height / slope
        cx = float(np.clip(rng.uniform(zone.x_min + 0.55, zone.x_max - 0.45),
                           zone.x_min + radius * 0.8, LENGTH - radius * 0.75))
        cy = float(zone.y_min + span * (k + 0.5) + rng.uniform(-0.25, 0.25) * span)
        cy = float(np.clip(cy, radius * 0.8, WIDTH - radius * 0.8))
        stretch = rng.uniform(1.0, 1.5)             # windrows are elongated
        theta = rng.uniform(0, math.pi)
        dx, dy = X - cx, Y - cy
        u = dx * math.cos(theta) + dy * math.sin(theta)
        v = -dx * math.sin(theta) + dy * math.cos(theta)
        r = np.hypot(u / stretch, v)
        # A cone whose tip is replaced by a tangent paraboloid of radius rc,
        # so the crown is rounded and the peak is exactly ``height``.
        rc = 0.35 * radius
        apex = height + slope * rc / 2
        cone = np.where(r >= rc, apex - slope * r,
                        apex - slope * rc / 2 - slope * r * r / (2 * rc))
        cone = np.maximum(cone, 0.0)
        add = np.maximum(add, cone)
        piles.append((cx, cy, radius * stretch, height))
    lumps = 0.006 * _smooth_noise(rng, X.shape, 4, octaves=2)
    add = np.where(add > 0.002, add + lumps * np.minimum(add / 0.03, 1.0), add)
    return np.maximum(add, 0.0), piles


class SandTerrain:
    """The heightmap, its bookkeeping, and the operations that change it."""

    def __init__(self, heights):
        """Take ownership of ``heights`` (NROW x NCOL, metres)."""
        self.h = np.ascontiguousarray(heights, dtype=np.float64)
        assert self.h.shape == (NROW, NCOL), self.h.shape
        np.clip(self.h, Z_FLOOR + 1e-3, Z_TOP - 1e-3, out=self.h)
        self.h0 = self.h.copy()                   # as laid, for volume sums
        self.compaction = np.zeros_like(self.h)   # ruts pressed per cell
        self.dirty = True                         # a renderer needs a new upload
        self._changed = []                        # windows not yet in the hfield
        self.carved = 0.0                         # m^3, lifetime totals
        self.deposited = 0.0
        self.talus = math.tan(math.radians(REPOSE_DEG)) * RES

    # ---------------------------------------------------------- queries
    @staticmethod
    def index(x, y):
        """Nearest (row, col) to arena point (x, y), clipped to the grid."""
        j = min(max(int(round(x / RES)), 0), NCOL - 1)
        i = min(max(int(round(y / RES)), 0), NROW - 1)
        return i, j

    def height_at(self, x, y):
        """Bilinear sand height at (x, y)."""
        fx = min(max(x / RES, 0.0), NCOL - 1.001)
        fy = min(max(y / RES, 0.0), NROW - 1.001)
        j, i = int(fx), int(fy)
        tx, ty = fx - j, fy - i
        h = self.h
        top = h[i, j] * (1 - tx) + h[i, j + 1] * tx
        bot = h[i + 1, j] * (1 - tx) + h[i + 1, j + 1] * tx
        return float(top * (1 - ty) + bot * ty)

    def heights_at(self, x, y):
        """Bilinear sand height at arrays of points."""
        fx = np.clip(np.asarray(x) / RES, 0, NCOL - 1.001)
        fy = np.clip(np.asarray(y) / RES, 0, NROW - 1.001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        h = self.h
        top = h[i, j] * (1 - tx) + h[i, j + 1] * tx
        bot = h[i + 1, j] * (1 - tx) + h[i + 1, j + 1] * tx
        return top * (1 - ty) + bot * ty

    def window(self, x0, x1, y0, y1, pad=0):
        """Row and column slices covering an arena rectangle (+pad cells)."""
        j0 = min(max(math.floor(x0 / RES) - pad, 0), NCOL - 1)
        j1 = min(max(math.ceil(x1 / RES) + pad + 1, 1), NCOL)
        i0 = min(max(math.floor(y0 / RES) - pad, 0), NROW - 1)
        i1 = min(max(math.ceil(y1 / RES) + pad + 1, 1), NROW)
        return slice(i0, i1), slice(j0, j1)

    def volume_above_laid(self, zone):
        """Net sand added to ``zone`` since it was laid, m^3 (a berm's volume)."""
        rows, cols = self.window(zone.x_min, zone.x_max, zone.y_min, zone.y_max)
        d = self.h[rows, cols] - self.h0[rows, cols]
        return float(np.clip(d, 0.0, None).sum() * CELL_AREA)

    def support(self, rows=slice(None), cols=slice(None)):
        """The surface a tyre stands on over ``rows``, ``cols`` (see
        PATCH_SIGMA), metres."""
        r0, r1, _ = rows.indices(NROW)
        c0, c1, _ = cols.indices(NCOL)
        a0, a1 = max(0, r0 - _PATCH_PAD), min(NROW, r1 + _PATCH_PAD)
        b0, b1 = max(0, c0 - _PATCH_PAD), min(NCOL, c1 + _PATCH_PAD)
        smooth = cv2.GaussianBlur(self.h[a0:a1, b0:b1], (0, 0), PATCH_SIGMA,
                                  borderType=cv2.BORDER_REFLECT)
        return smooth[r0 - a0:r1 - a0, c0 - b0:c1 - b0]

    def data(self):
        """What the hfield stores: the tyres' support surface, normalised
        to 0..1, row-major."""
        return ((self.support() - Z_FLOOR) / (Z_TOP - Z_FLOOR)).astype(np.float32).ravel()

    def flush(self, hfield_data):
        """Copy every changed window into a model's hfield (1-D view).

        Physics reads the hfield, so this must run whenever the sand changes;
        copying only the windows that changed keeps it cheap.
        """
        if not self._changed:
            return
        grid = hfield_data.reshape(NROW, NCOL)
        for rows, cols in self._changed:
            # the smoothing reaches a few cells past a change
            r0, r1, _ = rows.indices(NROW)
            c0, c1, _ = cols.indices(NCOL)
            rows = slice(max(0, r0 - 3), min(NROW, r1 + 3))
            cols = slice(max(0, c0 - 3), min(NCOL, c1 + 3))
            grid[rows, cols] = (self.support(rows, cols) - Z_FLOOR) / (Z_TOP - Z_FLOOR)
        self._changed = []
        self.dirty = True

    def _touch(self, rows, cols):
        self._changed.append((rows, cols))
        self.dirty = True

    # ---------------------------------------------------------- changes
    def lower_to(self, rows, cols, floor):
        """Cut every cell in the window down to ``floor`` (same shape, NaN =
        leave alone). Returns the volume removed, m^3."""
        view = self.h[rows, cols]
        cut = np.where(np.isfinite(floor),
                       np.clip(view - np.nan_to_num(floor, nan=np.inf), 0.0, None),
                       0.0)
        # The bed has a bottom.
        cut = np.minimum(cut, view - (Z_FLOOR + 1e-3))
        cut = np.clip(cut, 0.0, None)
        total = float(cut.sum() * CELL_AREA)
        if total > 0.0:
            view -= cut
            self.carved += total
            self._touch(rows, cols)
        return total

    def deposit(self, x, y, volume, spread=0.025):
        """Add ``volume`` m^3 of sand centred on (x, y), as a small mound."""
        if volume <= 0.0:
            return
        reach = max(1, int(math.ceil(2.0 * spread / RES)))
        i, j = self.index(x, y)
        rows = slice(max(0, i - reach), min(NROW, i + reach + 1))
        cols = slice(max(0, j - reach), min(NCOL, j + reach + 1))
        yy = np.arange(rows.start, rows.stop)[:, None] * RES - y
        xx = np.arange(cols.start, cols.stop)[None, :] * RES - x
        w = np.exp(-(xx * xx + yy * yy) / (2 * spread * spread))
        room = np.clip(Z_TOP - 1e-3 - self.h[rows, cols], 0.0, None)
        add = np.minimum(w / w.sum() * volume / CELL_AREA, room)
        self.h[rows, cols] += add
        self.deposited += float(add.sum() * CELL_AREA)
        self._touch(rows, cols)

    def deposit_many(self, xs, ys, volume):
        """Add ``volume`` m^3 at each of the points (xs, ys), splatted
        bilinearly onto the four surrounding cells; the next relax spreads
        it to the angle of repose. Returns the window touched, or None."""
        xs = np.clip(np.asarray(xs, float), 0.0, LENGTH)
        ys = np.clip(np.asarray(ys, float), 0.0, WIDTH)
        if xs.size == 0 or volume <= 0.0:
            return None
        fx = np.clip(xs / RES, 0, NCOL - 1.001)
        fy = np.clip(ys / RES, 0, NROW - 1.001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        dh = volume / CELL_AREA
        for di, dj, w in ((0, 0, (1 - tx) * (1 - ty)), (0, 1, tx * (1 - ty)),
                          (1, 0, (1 - tx) * ty), (1, 1, tx * ty)):
            np.add.at(self.h, (i + di, j + dj), w * dh)
        np.clip(self.h, Z_FLOOR + 1e-3, Z_TOP - 1e-3, out=self.h)
        self.deposited += volume * xs.size
        window = self.window(xs.min(), xs.max(), ys.min(), ys.max(), pad=2)
        self._touch(*window)
        return window

    def take(self, xs, ys, volume):
        """Remove ``volume`` m^3 at each of the points (xs, ys), bilinearly --
        the sand a spinning tyre throws up. Counted as carved, so the sand's
        volume balance holds. Returns the window touched, or None."""
        xs = np.clip(np.asarray(xs, float), 0.0, LENGTH)
        ys = np.clip(np.asarray(ys, float), 0.0, WIDTH)
        if xs.size == 0 or volume <= 0.0:
            return None
        fx = np.clip(xs / RES, 0, NCOL - 1.001)
        fy = np.clip(ys / RES, 0, NROW - 1.001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        dh = volume / CELL_AREA
        for di, dj, w in ((0, 0, (1 - tx) * (1 - ty)), (0, 1, tx * (1 - ty)),
                          (1, 0, (1 - tx) * ty), (1, 1, tx * ty)):
            np.add.at(self.h, (i + di, j + dj), -w * dh)
        self.carved += volume * xs.size
        window = self.window(xs.min(), xs.max(), ys.min(), ys.max(), pad=2)
        self._touch(*window)
        return window

    def compact(self, rows, cols, floor, limit=0.012):
        """Press ruts: lower cells toward ``floor`` by at most ``limit`` in
        total per cell. Tilled sand compacts; the volume is not conserved
        (the sand got denser), which is what a real rut is."""
        view = self.h[rows, cols]
        budget = limit - self.compaction[rows, cols]
        want = np.where(np.isfinite(floor),
                        view - np.nan_to_num(floor, nan=np.inf), 0.0)
        press = np.clip(np.minimum(want, budget), 0.0, None)
        if press.any():
            view -= press
            self.compaction[rows, cols] += press
            self._touch(rows, cols)

    def relax(self, rows, cols, iterations=12):
        """Avalanche anything steeper than the angle of repose, in a window.

        Explicit slope-limited diffusion ("thermal erosion"): wherever two
        neighbours differ by more than RES * tan(repose), part of the excess
        moves downhill. Sand only moves between cells inside the window, so
        the volume is exactly conserved.
        """
        h = self.h[rows, cols]
        if h.shape[0] < 2 or h.shape[1] < 2:
            return
        talus = self.talus
        for _ in range(iterations):
            moved = False
            for axis in (0, 1):
                if axis == 0:
                    d = h[1:, :] - h[:-1, :]
                else:
                    d = h[:, 1:] - h[:, :-1]
                excess = np.abs(d) - talus
                if not (excess > 1e-5).any():
                    continue
                flow = np.where(excess > 0, 0.2 * np.sign(d) * excess, 0.0)
                if axis == 0:
                    h[:-1, :] += flow
                    h[1:, :] -= flow
                else:
                    h[:, :-1] += flow
                    h[:, 1:] -= flow
                moved = True
            if not moved:
                break
        self._touch(rows, cols)

"""The competition arena, laid out from the rules' diagram.

ARENA FRAME. Origin at the bottom-left corner of the diagram (the outside
corner of the construction zone), +x along the 9 m length toward the
excavation zone, +y along the 5 m width toward the starting zone, z up.

ZONES, from the labelled dimensions (the drawing itself is not to scale --
the construction zone is drawn wider than the 5.5 m obstacle zone is long --
so only the printed numbers are used):

    starting zone      x 0.0-2.0   y 3.0-5.0   top-left, no rocks or craters
    construction zone  x 0.0-2.0   y 0.0-1.5   bottom-left, holds the berm
    obstacle zone      x 2.0-7.5   y 0.0-5.0   full width
    excavation zone    x 7.5-9.0   y 0.0-5.0   full width

The starting zone's height is not printed; 2 m is read off the drawing,
where it matches its printed 2 m width. The strip between the starting and
construction zones (x 0-2, y 1.5-3) is in no zone at all, and the diagram
puts a rock in it -- so the route home is not guaranteed clear either.

The berm target is a 1.25 x 0.9 m rectangle whose centre is given on the day
as X m across and Y m down from the marker in the starting zone's corner.

This SUPERSEDES the assumed layout in test_cases/mission/mission.py, which
put the construction zone in a band between the start and the obstacles.
"""
import math

import numpy as np

LENGTH = 9.0
WIDTH = 5.0
WALL_HEIGHT = 0.6

#: Rover-physical limits from the rules, for reference.
ROVER_MAX = dict(length=1.5, width=0.75, height=0.75, mass=80.0)


class Zone:
    """A named axis-aligned rectangle in the arena frame."""

    def __init__(self, name, x_min, x_max, y_min, y_max, rgba):
        """Define the rectangle and the colour it is drawn in."""
        self.name = name
        self.x_min, self.x_max = float(x_min), float(x_max)
        self.y_min, self.y_max = float(y_min), float(y_max)
        self.rgba = rgba

    def contains(self, x, y, margin=0.0):
        """Whether (x, y) is inside, shrunk by ``margin`` on every side."""
        return (self.x_min + margin <= x <= self.x_max - margin
                and self.y_min + margin <= y <= self.y_max - margin)

    @property
    def centre(self):
        """Middle of the zone."""
        return (0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max))

    @property
    def size(self):
        """(length, width) of the zone."""
        return (self.x_max - self.x_min, self.y_max - self.y_min)

    def __repr__(self):
        return (f'Zone({self.name}: x {self.x_min:.2f}-{self.x_max:.2f}, '
                f'y {self.y_min:.2f}-{self.y_max:.2f})')


class Layout:
    """Zone rectangles and the berm target."""

    def __init__(self, berm_x=1.0, berm_y_from_top=4.25):
        """``berm_x``/``berm_y_from_top`` are the X and Y announced on the day.

        They are measured from the corner marker at (0, 5): X to the right,
        Y downward. The default centres the berm in the construction zone.
        """
        self.start = Zone('start', 0.0, 2.0, 3.0, 5.0, (0.55, 0.85, 0.55, 1))
        self.construction = Zone('construction', 0.0, 2.0, 0.0, 1.5,
                                 (0.55, 0.65, 0.85, 1))
        self.obstacle = Zone('obstacle', 2.0, 7.5, 0.0, 5.0,
                             (0.93, 0.88, 0.76, 1))
        self.excavation = Zone('excavation', 7.5, 9.0, 0.0, 5.0,
                               (0.95, 0.75, 0.88, 1))
        cx, cy = float(berm_x), WIDTH - float(berm_y_from_top)
        self.berm = Zone('berm', cx - 0.625, cx + 0.625, cy - 0.45, cy + 0.45,
                         (0.2, 0.6, 0.2, 1))

    @property
    def zones(self):
        """Every scoring zone, in drawing order."""
        return [self.obstacle, self.excavation, self.start, self.construction]

    def zone_at(self, x, y):
        """Name of the zone containing (x, y), or 'none'."""
        for zone in (self.start, self.construction, self.excavation,
                     self.obstacle):
            if zone.contains(x, y):
                return zone.name
        return 'none'


class Boulder:
    """A rock: an ellipsoid sitting in the sand.

    ``height`` is how far it stands above the sand, which is what decides
    whether a planar LiDAR at ~0.15 m can see it at all. The rules only say
    "varying heights", so heights below the scan plane are a real case.
    """

    def __init__(self, x, y, diameter, height):
        """Place a rock of the given footprint diameter and visible height."""
        self.x, self.y = float(x), float(y)
        self.diameter = float(diameter)
        self.height = float(height)

    @property
    def radius(self):
        """Footprint radius."""
        return self.diameter / 2.0

    def __repr__(self):
        return (f'Boulder(({self.x:.2f}, {self.y:.2f}), d={self.diameter:.2f}, '
                f'h={self.height:.2f})')


class Marker:
    """An ArUco marker on a board, facing horizontally along ``normal``.

    ``normal`` is the direction the printed face looks toward, as an angle in
    the arena frame (0 = +x). The rules allow markers inside the starting
    zone and one on the starting zone's wall.
    """

    def __init__(self, marker_id, x, y, normal, z=0.35, size=0.25):
        """Place marker ``marker_id`` at (x, y, z), ``size`` m square."""
        self.id = int(marker_id)
        self.x, self.y, self.z = float(x), float(y), float(z)
        self.normal = float(normal)
        self.size = float(size)

    def corners(self):
        """World corners in ArUco order: top-left, top-right, bottom-right,
        bottom-left, as seen by someone standing in front of the marker."""
        n = np.array([math.cos(self.normal), math.sin(self.normal), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(-n, up)             # viewer looks along -n
        c = np.array([self.x, self.y, self.z])
        h = self.size / 2.0
        return np.array([c - right * h + up * h, c + right * h + up * h,
                         c + right * h - up * h, c - right * h - up * h])


def default_markers():
    """Exactly two markers, both on the (glass) walls, one per destination.

      0  excavation marker, on the east wall behind the excavation zone,
         facing back down the arena -- ahead of the rover on the way out
      1  dump marker, on the west wall behind the construction zone, facing
         into the arena -- ahead of the rover on the way home

    A front camera therefore always has one ahead of it while travelling,
    and the fix gets better the closer it gets to where precision matters.
    0.40 m square, so it is still ~20 px wide from 8 m away: a 0.25 m marker
    shrinks below what the detector can decode from the far end.

    CHECK AGAINST THE RULES: they restrict markers to the starting zone plus
    one on its wall. Placement is data -- move them here, nothing else changes.
    """
    return [
        Marker(0, LENGTH - 0.02, 2.5, math.pi, z=0.35, size=0.40),
        Marker(1, 0.02, 0.75, 0.0, z=0.35, size=0.40),
    ]


def marker_boards(markers):
    """Free-standing boards for any marker that is not on a wall.

    Wall markers are sheets on the glass and need no board. The LiDAR sees a
    board as an obstacle like any other.
    """
    boards = []
    for m in markers:
        on_wall = (m.x < 0.1 or m.x > LENGTH - 0.1
                   or m.y < 0.1 or m.y > WIDTH - 0.1)
        if not on_wall:
            boards.append((m.x, m.y, m.normal))
    return boards


def sand_heightfield(rng, resolution=0.03, pad=1.0, furrow_amp=0.008,
                     furrow_pitch=0.18, bump_amp=0.015, grain=0.002):
    """Heights (m) of tilled sand over the arena plus ``pad`` either side.

    Three scales, because tilled sand has all three: rake furrows a few
    millimetres deep, gentle mounds and dips over a metre or so, and fine
    grain. Returns (heights[rows, cols], half_x, half_y); rows run along y.
    """
    half_x, half_y = LENGTH / 2 + pad, WIDTH / 2 + pad
    cols = int(round(2 * half_x / resolution)) + 1
    rows = int(round(2 * half_y / resolution)) + 1
    xs = np.linspace(-half_x, half_x, cols)
    ys = np.linspace(-half_y, half_y, rows)
    X, Y = np.meshgrid(xs, ys)
    angle = rng.uniform(0, math.pi)
    along = X * math.cos(angle) + Y * math.sin(angle)
    heights = furrow_amp * np.sin(2 * math.pi * along / furrow_pitch
                                  + rng.uniform(0, 2 * math.pi))
    for _ in range(12):
        cx, cy = rng.uniform(-half_x, half_x), rng.uniform(-half_y, half_y)
        r = rng.uniform(0.5, 1.5)
        heights += (bump_amp * rng.uniform(-1, 1)
                    * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * r * r)))
    heights += rng.normal(0.0, grain, heights.shape)
    return heights - heights.mean(), half_x, half_y


def diagram_boulders():
    """The rocks exactly where the rules' reference drawing shows them.

    Converted zone by zone, because the drawing is not to scale. Heights are
    not given anywhere; these are chosen to be visible to a planar LiDAR so
    this layout tests navigation, not the blind spot.
    """
    spots = [(2.19, 4.19, 0.30), (3.53, 1.05, 0.36), (2.69, 0.62, 0.34),
             (6.25, 1.53, 0.38), (6.76, 4.60, 0.34),
             (0.27, 2.33, 0.34),                    # in the unzoned strip
             (8.06, 4.01, 0.30), (7.98, 0.54, 0.30), (8.80, 4.40, 0.30)]
    return [Boulder(x, y, d, 0.28) for x, y, d in spots]


def random_boulders(rng, count=None, min_height=0.20, max_height=0.40,
                    extra_excavation=True, keep_clear=None):
    """A rules-conformant random field.

    At least three 30-40 cm rocks in the obstacle zone (the rules' minimum;
    judges build more to force a slalom, so 3-7 here), spread so no two
    overlap, plus optionally a couple of smaller ones in the excavation zone.
    ``keep_clear`` is a list of (x, y, r) discs no rock may intrude on.
    """
    keep_clear = list(keep_clear or [])
    count = int(rng.integers(3, 8)) if count is None else int(count)
    rocks = []

    def fits(x, y, r):
        for b in rocks:
            if math.hypot(b.x - x, b.y - y) < b.radius + r + 0.15:
                return False
        return all(math.hypot(cx - x, cy - y) > cr + r for cx, cy, cr in keep_clear)

    tries = 0
    while len(rocks) < count and tries < 5000:
        tries += 1
        d = float(rng.uniform(0.30, 0.40))
        x = float(rng.uniform(2.0 + d / 2, 7.5 - d / 2))
        y = float(rng.uniform(d / 2 + 0.05, WIDTH - d / 2 - 0.05))
        if fits(x, y, d / 2):
            rocks.append(Boulder(x, y, d, rng.uniform(min_height, max_height)))

    if extra_excavation:
        for _ in range(int(rng.integers(0, 3))):
            for _ in range(200):
                d = float(rng.uniform(0.20, 0.35))
                x = float(rng.uniform(7.8, 8.8))
                y = float(rng.uniform(0.4, WIDTH - 0.4))
                if fits(x, y, d / 2):
                    rocks.append(Boulder(x, y, d,
                                         rng.uniform(min_height, max_height)))
                    break
    return rocks


def random_start(rng, layout, margin=0.45):
    """A random pose inside the starting zone, facing anywhere.

    The margin keeps the 0.51 x 0.475 m body (plus the spin circle) inside
    the zone.
    """
    zone = layout.start
    for _ in range(1000):
        x = float(rng.uniform(zone.x_min + margin, zone.x_max - margin))
        y = float(rng.uniform(zone.y_min + margin, zone.y_max - margin))
        return (x, y, float(rng.uniform(-math.pi, math.pi)))
    raise RuntimeError('could not place the rover in the starting zone')

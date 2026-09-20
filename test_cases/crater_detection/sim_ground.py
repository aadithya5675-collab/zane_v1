"""Synthesise what a tilted LiDAR sees over sand with holes and rocks in it.

Ray-casts each beam of a tilted scan against a ground surface built from a
flat plane plus craters (dish-shaped depressions) and boulders (domes), so
the classifier can be tested against ground truth before anyone tilts a real
scanner. Sand roughness is modelled too, because tilled sand is not a plane
and the thing most likely to break the classifier is calling every hump a
boulder.

What this proves and does not prove: it proves the geometry, the expected
range curve and the classification thresholds are self-consistent, and that
a crater of a given width and depth is detectable at a given tilt. It proves
nothing about how the real sensor behaves on real sand -- beam divergence,
grazing-angle dropouts and the sand's own reflectivity are all absent here.
Monday settles those.
"""
import math

import numpy as np


class Ground:
    """A patch of sand: flat, minus craters, plus boulders, plus roughness."""

    def __init__(self, roughness=0.0, seed=0):
        """Create flat ground with optional random height variation."""
        self.craters = []       # (cx, cy, radius, depth)
        self.boulders = []      # (cx, cy, radius, height)
        self.roughness = float(roughness)
        self._rng = np.random.default_rng(seed)
        # A fixed random field, so height(x, y) is repeatable rather than
        # re-rolled on every query -- a surface that changes between two
        # beams is not a surface.
        self._phase = self._rng.uniform(0.0, 2.0 * math.pi, 6)
        self._freq = self._rng.uniform(1.5, 7.0, 6)

    def add_crater(self, cx, cy, radius, depth):
        """Add a dish-shaped depression, deepest at its centre."""
        self.craters.append((float(cx), float(cy), float(radius), float(depth)))
        return self

    def add_boulder(self, cx, cy, radius, height):
        """Add a dome standing proud of the sand."""
        self.boulders.append((float(cx), float(cy), float(radius),
                              float(height)))
        return self

    def height(self, x, y):
        """Ground height at (x, y); zero is nominal grade, up is positive."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z = np.zeros(np.broadcast(x, y).shape, dtype=float)

        if self.roughness > 0.0:
            for phase, freq in zip(self._phase, self._freq):
                z = z + (self.roughness / len(self._phase)) * np.sin(
                    freq * x + phase) * np.cos(freq * y + phase * 0.7)

        for cx, cy, radius, depth in self.craters:
            r = np.hypot(x - cx, y - cy)
            inside = r < radius
            # A smooth dish: full depth at the middle, grade at the rim.
            profile = depth * np.cos(np.clip(r / radius, 0.0, 1.0)
                                     * (math.pi / 2.0)) ** 2
            z = np.where(inside, z - profile, z)

        for cx, cy, radius, height in self.boulders:
            r = np.hypot(x - cx, y - cy)
            inside = r < radius
            dome = height * np.sqrt(np.clip(1.0 - (r / radius) ** 2, 0.0, 1.0))
            z = np.where(inside, z + dome, z)
        return z


def cast_tilted_scan(ground, angles, height=0.15, tilt_deg=7.0,
                     max_range=8.0, noise=0.0, seed=1, step=0.01,
                     dropout_beyond=None):
    """Return the range each beam of a tilted LiDAR comes back with.

    Marches each beam forward until it goes below the ground surface, then
    refines by bisection. Slow next to an analytic solution, and it does not
    care what shape the ground is, which is the point.

    ``dropout_beyond`` drops returns past a range, standing in for a beam
    that dives into a hole and finds nothing to reflect from.
    """
    angles = np.asarray(angles, dtype=float)
    rng = np.random.default_rng(seed)
    tilt = math.radians(tilt_deg)
    ranges = np.full(angles.shape, np.inf)

    for index, phi in enumerate(angles):
        # Beam direction in the body frame, for a scanner pitched nose-down.
        dx = math.cos(tilt) * math.cos(phi)
        dy = math.sin(phi)
        dz = -math.sin(tilt) * math.cos(phi)

        previous = 0.0
        t = step
        hit = None
        while t < max_range:
            x, y, z = dx * t, dy * t, height + dz * t
            if z <= ground.height(x, y):
                low, high = previous, t
                for _ in range(24):
                    mid = 0.5 * (low + high)
                    xm, ym, zm = dx * mid, dy * mid, height + dz * mid
                    if zm <= ground.height(xm, ym):
                        high = mid
                    else:
                        low = mid
                hit = 0.5 * (low + high)
                break
            previous = t
            t += step
        if hit is not None:
            if noise > 0.0:
                hit += rng.normal(0.0, noise)
            if dropout_beyond is not None and hit > dropout_beyond:
                hit = math.inf
            ranges[index] = hit
    return ranges


def scan_angles(count=720, span_deg=360.0):
    """Beam bearings for one revolution, zero straight ahead."""
    span = math.radians(span_deg)
    return np.linspace(-span / 2.0, span / 2.0, count, endpoint=False)

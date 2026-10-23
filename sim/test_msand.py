"""Checks that the sand is M-sand as IS 383 defines it: crushed granite or
basalt, every grain under 4.75 mm, graded to Zone II.

    python -m pytest sim/test_msand.py -q
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arena import LENGTH, WIDTH  # noqa: E402
from granular import Sand  # noqa: E402
from msand import (MAX_GRAIN_MM, MSAND, MSAND_BASALT, SOILS, ZONE_II, ZONE_II_LIMITS,  # noqa: E402
                   d50_mm)


def test_the_grading_is_zone_ii_crushed_sand():
    for sieve, passing in zip(ZONE_II.sieves, ZONE_II.passing):
        low, high = ZONE_II_LIMITS[sieve]
        assert low <= passing <= high, sieve
    assert 2.3 < ZONE_II.fineness_modulus < 3.1
    assert 0.4 < d50_mm(ZONE_II) < 1.0
    shares = [m for _, _, m in ZONE_II.fractions()]
    assert sum(shares) == pytest.approx(1.0 - ZONE_II.passing[-1] / 100.0)   # the rest is fines


def test_every_grain_is_under_4_75_mm():
    rng = np.random.default_rng(0)
    for by in ('count', 'surface'):
        d = ZONE_II.sample(rng, 50000, d_min=0.3, by=by)
        assert d.max() < MAX_GRAIN_MM and d.min() >= 0.3
    count = ZONE_II.sample(rng, 50000, d_min=0.6, by='count')
    surface = ZONE_II.sample(rng, 50000, d_min=0.6, by='surface')
    assert np.median(count) < np.median(surface)       # fine grains outnumber coarse


def test_granite_and_basalt():
    assert set(SOILS) == {'granite', 'basalt'}
    assert MSAND.rock == 'granite' and MSAND_BASALT.rock == 'basalt'
    assert np.mean(MSAND_BASALT.colour) < 0.6 * np.mean(MSAND.colour)   # dark grey
    # basalt's denser grains make a heavier scoop of the same volume
    rover = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        'assets', 'rover_v2', 'rover.json')))
    g, b = (Sand(10, 0.004, rover, s, LENGTH, WIDTH) for s in (MSAND, MSAND_BASALT))
    assert b.mass > 1.05 * g.mass
    for soil in SOILS.values():
        cols = soil.grain_colours(np.random.default_rng(1), 500)
        assert cols.min() >= 0.0 and cols.max() <= 1.0
        assert 1000 < soil.grains_per_parcel(0.004) < 3000     # grains per solver particle

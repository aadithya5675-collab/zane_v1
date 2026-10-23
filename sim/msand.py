"""M-sand, and the terramechanics of driving and digging in it.

M-SAND (manufactured sand) is a fine aggregate made by mechanically crushing
hard stone -- granite or basalt -- into sand-sized grains, every one under
4.75 mm (IS 383:2016). Against river sand it matters in three ways: the
grains are ANGULAR, so they interlock -- a higher angle of repose and
internal friction, and a tyre has to shear more soil to slip; it carries
FINES (up to 15 % below 75 um is allowed for crushed sand), which give dry
M-sand a little apparent cohesion; and it is the COLOUR OF ITS ROCK --
salt-and-pepper grey-beige from granite, dark grey from basalt.

The size of the grains is the GRADING: the share by mass passing each sieve.
M-sand is usually graded to Zone II of IS 383 (fineness modulus ~2.6-2.9);
``ZONE_II`` below is a typical crushed-sand curve inside that zone.

The numbers below are typical published values for Zone II M-sand, loose
and dry, as it would be after the arena is tilled. None is measured on the
competition's own sand; every one is a parameter so a bench test can
replace it:

  repose      pour a cone from a funnel, measure its slope
  density     weigh a levelled 1 L jug of loosely poured sand
  kc, kphi, n push a plate (two sizes) into the sand, log force vs depth
  c, phi, K   drag a loaded plate, log force vs displacement (a shear box)

TERRAMECHANICS used here, all standard (Wong, "Theory of Ground Vehicles"):

  Bekker pressure-sinkage     p = (kc / b + kphi) z^n
  rigid-wheel sinkage         z0 from the wheel load, width and diameter
  compaction resistance       Rc, the rolling drag of making the rut
  Mohr-Coulomb shear limit    tau_max = c + sigma tan(phi)
  Janosi-Hanamoto             shear develops with slip: j = 1 - K/(iL)(1 - e^(-iL/K))
  McKyes-Ali / Reece          force to cut sand with a blade (the bucket)
"""
import math
from dataclasses import dataclass

import numpy as np

#: IS 383:2016 Table 9, Zone II: per cent passing each sieve (mm), min-max.
#: For crushed sand the 150 um limit is raised to 20 %, and up to 15 %
#: may pass 75 um.
ZONE_II_LIMITS = {4.75: (90, 100), 2.36: (75, 100), 1.18: (55, 90), 0.6: (35, 59),
                  0.3: (8, 30), 0.15: (0, 20), 0.075: (0, 15)}
MAX_GRAIN_MM = 4.75


@dataclass(frozen=True)
class Grading:
    """A sieve analysis: per cent by mass passing each sieve (mm, largest
    first). Nothing is coarser than MAX_GRAIN_MM."""

    sieves: tuple
    passing: tuple

    @property
    def fineness_modulus(self):
        """Sum of cumulative % retained on the standard sieves / 100."""
        retained = [100.0 - p for s, p in zip(self.sieves, self.passing) if s >= 0.15]
        return sum(retained) / 100.0

    def fractions(self, d_min=0.0):
        """[(d_lo, d_hi, mass share)] between sieves, above ``d_min`` mm.
        What the top sieve retains counts as at most MAX_GRAIN_MM."""
        sizes = (MAX_GRAIN_MM,) + tuple(self.sieves[1:])
        passing = (100.0,) + tuple(self.passing[1:])
        out = []
        for hi, lo, p_hi, p_lo in zip(sizes, sizes[1:], passing, passing[1:]):
            if hi <= d_min:
                continue
            share = (p_hi - p_lo) / 100.0
            if lo < d_min:
                # keep the part of the interval above d_min (log-uniform)
                share *= math.log(hi / d_min) / math.log(hi / lo)
                lo = d_min
            out.append((lo, hi, share))
        return out

    def sample(self, rng, n, d_min=0.3, by='count'):
        """``n`` grain diameters (mm), at least ``d_min``, from this grading's
        mass shares: by COUNT (a grain's mass goes as d^3, so fine grains far
        outnumber coarse) or by the SURFACE they cover (as d^2) -- what a
        surface of sand shows."""
        parts = self.fractions(d_min)
        power = 1.5 if by == 'count' else 1.0
        weights = np.array([m / ((lo * hi) ** power) for lo, hi, m in parts])
        pick = rng.choice(len(parts), size=n, p=weights / weights.sum())
        lo = np.array([parts[k][0] for k in pick])
        hi = np.array([parts[k][1] for k in pick])
        return np.exp(rng.uniform(np.log(lo), np.log(hi)))


#: Typical crushed M-sand, well inside Zone II: FM 2.67, 8 % fines.
ZONE_II = Grading(sieves=(4.75, 2.36, 1.18, 0.6, 0.3, 0.15, 0.075),
                  passing=(96, 86, 70, 47, 22, 12, 8))


@dataclass(frozen=True)
class Soil:
    """Bulk properties of a granular soil (SI units throughout)."""

    name: str
    bulk_density: float          # kg/m^3, loose
    particle_density: float      # kg/m^3, the grains themselves
    repose_deg: float            # angle a poured heap stands at
    phi_deg: float               # internal friction angle
    cohesion: float              # Pa
    n: float                     # Bekker sinkage exponent
    kc: float                    # N/m^(n+1), cohesive modulus
    kphi: float                  # N/m^(n+2), frictional modulus
    shear_k: float               # m, Janosi-Hanamoto shear deformation modulus
    rubber_friction: float       # tyre rubber on the grains, sliding
    steel_friction: float        # bucket (PLA/steel) on the grains, sliding
    colour: tuple                # RGB 0..1, mean albedo
    rock: str = 'granite'        # what was crushed
    grading: Grading = ZONE_II
    # the grains' minerals: ((RGB 0..1, share by count), ...)
    minerals: tuple = ()

    @property
    def weight(self):
        """Unit weight gamma, N/m^3."""
        return self.bulk_density * 9.81

    @property
    def tan_phi(self):
        """Internal friction coefficient."""
        return math.tan(math.radians(self.phi_deg))

    def grain_colours(self, rng, n):
        """``n`` grain colours drawn from the rock's minerals, each grain a
        little lighter or darker than its mineral's mean."""
        cols = np.array([c for c, _ in self.minerals], float)
        share = np.array([w for _, w in self.minerals], float)
        pick = rng.choice(len(cols), size=n, p=share / share.sum())
        return np.clip(cols[pick] * rng.uniform(0.82, 1.15, (n, 1)), 0.0, 1.0)

    def grains_per_parcel(self, radius):
        """How many real grains one solver particle of ``radius`` stands for:
        its share of loose sand's solids over the mass-median grain."""
        loose = 4.0 / 3.0 * math.pi * radius ** 3 / 0.6
        solid = loose * self.bulk_density / self.particle_density
        d50 = d50_mm(self.grading) / 1000.0
        return int(solid / (math.pi / 6.0 * d50 ** 3))


def d50_mm(grading):
    """Mass-median grain size, mm (log-interpolated between sieves)."""
    pts = [(MAX_GRAIN_MM, 100.0)] + list(zip(grading.sieves[1:], grading.passing[1:]))
    for (d_hi, p_hi), (d_lo, p_lo) in zip(pts, pts[1:]):
        if p_lo <= 50.0 <= p_hi:
            t = (50.0 - p_lo) / max(p_hi - p_lo, 1e-9)
            return math.exp(math.log(d_lo) + t * (math.log(d_hi) - math.log(d_lo)))
    return grading.sieves[-1]


#: Loose, dry Zone II M-sand crushed from granite, freshly tilled. Angular
#: grains: repose 38 deg and phi 40 deg, against ~33 and ~30 for rounded
#: river sand. The Bekker moduli are those of dry sand (Land Locomotion Lab),
#: softened for a tilled bed; the small cohesion is what the fines give it.
#: Granite crushes to a salt-and-pepper grey: grey feldspar-quartz matrix,
#: white feldspar, glassy quartz, black biotite and hornblende, and the odd
#: pink K-feldspar.
MSAND = Soil(
    name='M-sand (crushed granite, Zone II, loose, dry)',
    bulk_density=1550.0,
    particle_density=2650.0,
    repose_deg=38.0,
    phi_deg=40.0,
    cohesion=700.0,
    n=1.1,
    kc=990.0,
    kphi=1.1e6,
    shear_k=0.012,
    rubber_friction=0.62,
    steel_friction=0.50,
    colour=(0.64, 0.61, 0.56),
    rock='granite',
    minerals=(((0.62, 0.60, 0.56), 0.50), ((0.86, 0.83, 0.77), 0.18),
              ((0.74, 0.74, 0.72), 0.12), ((0.17, 0.16, 0.15), 0.12),
              ((0.80, 0.62, 0.55), 0.08)),
)

#: The same, crushed from basalt: denser grains (2.9 against 2.65), so a
#: heavier scoop for the same volume, a touch more friction from the sharper
#: fracture, and dark grey -- near-black grains with some weathered brown
#: and a few paler ones.
MSAND_BASALT = Soil(
    name='M-sand (crushed basalt, Zone II, loose, dry)',
    bulk_density=1680.0,
    particle_density=2900.0,
    repose_deg=38.0,
    phi_deg=41.0,
    cohesion=650.0,
    n=1.1,
    kc=990.0,
    kphi=1.15e6,
    shear_k=0.012,
    rubber_friction=0.63,
    steel_friction=0.52,
    colour=(0.33, 0.32, 0.31),
    rock='basalt',
    minerals=(((0.31, 0.30, 0.29), 0.62), ((0.17, 0.17, 0.17), 0.20),
              ((0.42, 0.37, 0.32), 0.12), ((0.55, 0.55, 0.53), 0.06)),
)

SOILS = {'granite': MSAND, 'basalt': MSAND_BASALT}


# ================================================================ wheels
def contact_length(radius, sinkage):
    """Length of a rigid wheel's contact patch at a given sinkage, m."""
    z = min(max(sinkage, 1e-5), radius)
    return radius * math.acos(1.0 - z / radius)


def wheel_sinkage(load, width, diameter, soil=MSAND):
    """Static sinkage of a rigid wheel under ``load`` newtons (Bekker), m."""
    if load <= 0.0:
        return 0.0
    n = soil.n
    k = soil.kc + width * soil.kphi
    base = 3.0 * load / ((3.0 - n) * k * math.sqrt(diameter))
    return base ** (2.0 / (2.0 * n + 1.0))


def compaction_resistance(load, width, diameter, soil=MSAND):
    """Rolling drag of pressing the rut (Bekker), N."""
    if load <= 0.0:
        return 0.0
    n = soil.n
    k = soil.kc + width * soil.kphi
    e = (2.0 * n + 2.0) / (2.0 * n + 1.0)
    return ((3.0 * load / math.sqrt(diameter)) ** e
            / ((3.0 - n) ** e * (n + 1.0) * k ** (1.0 / (2.0 * n + 1.0))))


def janosi(slip, length, soil=MSAND):
    """Fraction of the full shear strength mobilised at ``slip`` (0..1).

    A tyre has to slip to push: the soil under it shears progressively over
    the contact length, so traction builds with slip rather than being there
    at once, which is why a rover in sand always slips a little.
    """
    x = abs(slip) * max(length, 1e-4) / soil.shear_k
    if x < 1e-6:
        return 0.0
    return 1.0 - (1.0 - math.exp(-x)) / x


def wheel_state(load, speed, surface_speed, radius, width, soil=MSAND,
                slip_floor=0.05):
    """Everything the soil does to one wheel, as friction parameters.

    ``speed`` is the ground speed of the axle along the wheel's heading and
    ``surface_speed`` the tyre's own r * omega. Returns a dict with the
    sinkage, the slip, the sliding friction coefficient the soil can offer
    at that slip (Mohr-Coulomb x Janosi, capped by rubber on grains), and
    the rolling-resistance lever arm (compaction drag x radius / load) that
    MuJoCo's rolling friction takes.
    """
    diameter = 2.0 * radius
    z = wheel_sinkage(load, width, diameter, soil)
    # slip-sinkage: a spinning tyre digs itself in (Lyasko's observation)
    slip = (surface_speed - speed) / max(abs(surface_speed), abs(speed), slip_floor)
    slip = max(-1.0, min(1.0, slip))
    z *= 1.0 + 0.6 * abs(slip)
    length = contact_length(radius, z)
    area = width * length
    shear_limit = soil.cohesion * area / max(load, 1e-3) + soil.tan_phi
    # a parked tyre still has its patch pre-sheared: keep 45 % in hand
    mobilised = 0.45 + 0.55 * janosi(slip, length, soil)
    mu = min(shear_limit * mobilised, soil.rubber_friction * 1.25)
    drag = compaction_resistance(load, width, diameter, soil)
    return {
        'sinkage': z,
        'slip': slip,
        'mu': mu,
        'roll_arm': drag * radius / max(load, 1e-3),
        'drag': drag,
        'patch': length,
        'spin_arm': mu * (width + length) / 6.0,
    }


# ================================================================ cutting
def cutting_force(depth, width, speed, soil=MSAND, rake_deg=55.0):
    """Horizontal force to cut a layer ``depth`` deep and ``width`` wide, N.

    The Reece form F = w (gamma d^2 Ng + c d Nc + gamma v^2 / g d Na): a
    weight term, a cohesion term, and the inertia of the sand the blade
    accelerates. The N factors rise steeply with phi, which is why angular
    M-sand is hard work for a small bucket.

    The factors are simple smooth fits, not McKyes-Ali's full wedge
    solution: for phi ~40 deg and a ~55 deg rake they give Ng ~3 and Nc ~3.5,
    the magnitude McKyes' charts give there. A measured drag (pull the bucket
    through the sand on a spring scale) should replace them.
    """
    if depth <= 0.0 or width <= 0.0:
        return 0.0
    phi = math.radians(soil.phi_deg)
    rake = math.radians(rake_deg)
    n_gamma = 0.5 * (1.0 + math.tan(phi) ** 2) / math.tan(0.5 * (rake + phi)) * 4.0
    n_c = 1.0 + 2.5 * math.tan(phi) + 0.5 / math.tan(rake)
    n_a = math.tan(phi) + 1.0 / math.tan(rake)
    g = soil.weight
    return width * (g * depth * depth * n_gamma
                    + soil.cohesion * depth * n_c
                    + g * speed * speed / 9.81 * depth * n_a)

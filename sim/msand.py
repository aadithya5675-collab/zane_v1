"""M-sand, and the terramechanics of driving and digging in it.

M-SAND (manufactured sand) is crushed granite screened to 0-4.75 mm. Against
river sand it matters in three ways: the grains are ANGULAR, so they
interlock -- a higher angle of repose and internal friction, and a tyre
has to shear more soil to slip; it carries FINES (up to ~15 % below 75 um),
which give dry M-sand a little apparent cohesion; and it is GREY-BEIGE, the
colour of the rock it was crushed from.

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

    @property
    def weight(self):
        """Unit weight gamma, N/m^3."""
        return self.bulk_density * 9.81

    @property
    def tan_phi(self):
        """Internal friction coefficient."""
        return math.tan(math.radians(self.phi_deg))


#: Loose, dry Zone II M-sand, freshly tilled. Angular grains: repose 38 deg
#: and phi 40 deg, against ~33 and ~30 for rounded river sand. The Bekker
#: moduli are those of dry sand (Land Locomotion Lab), softened for a tilled
#: bed; the small cohesion is what the fines give it.
MSAND = Soil(
    name='M-sand (Zone II, loose, dry)',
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
)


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

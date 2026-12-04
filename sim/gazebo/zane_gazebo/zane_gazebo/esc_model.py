"""The rover's ESC and drive motors, as Gazebo needs them. No ROS, no gz.

The ESC turns each 50 Hz pulse into a motor voltage, and each OG555
gearmotor turns voltage and wheel speed into torque. Gazebo's JointController
in force mode applies ``p_gain * (target - omega)`` at every physics step,
and that is the DC motor's own law::

    tau = kt * (V - ke * omega) / R  =  (kt * ke / R) * (V / ke - omega)

So ``p_gain`` is the motor's stiffness ``kt * ke / R`` and the target is its
no-load speed ``V / ke`` at the voltage the ESC is putting out. The torque
then falls as the wheel speeds up and rises as it is held back -- in a
pivot, against the tyres' scrub -- exactly as the real motor's does. The
gearbox's friction is the wheel joint's Coulomb friction in the model and
the ESC's current limit is the controller's ``cmd_max``.

The motor constants are the ones sim/powertrain.py derives from the OG555's
rated point (12 V, 500 rpm, 45.8 N-cm, 4.05 A, 20:1).

What the ESC does with a pulse is not on any datasheet, and on this rover it
is far from linear: 7.81 % drives at 0.07 m/s and 7.85 % at 0.25. So it is
measured, not modelled: config/esc_calibration.yaml holds the voltage at
each duty the floor test of 2026-10-24 timed (rover_params.yaml's
forward/reverse speed pairs), fitted by tools/calibrate.py until the
simulated rover drives those speeds.
"""
import math

import yaml

WHEEL_RADIUS = 0.1325           # m, the 265 mm tyre (2026-12-04 rover); was 0.0655
NEUTRAL = 7.5                   # % at 50 Hz: 1.5 ms
PERIOD_50HZ = 0.020             # s, the pulse period every duty here refers to
BATTERY = 22.2                  # V, 6S nominal: the most the ESC can put out


def motor_constants(v_rated=12.0, rpm_rated=500.0, torque_rated=0.458,
                    current_rated=4.05, current_no_load=0.40,
                    rated_fraction=0.80, rotor_inertia=2.0e-6,
                    gear_ratio=20.0, current_limit=10.0):
    """The OG555 at its output shaft, as sim/powertrain.DcMotor derives it.

    ``current_limit`` is per motor: the ESC limits each channel to 20 A and
    two motors share a channel.
    """
    w_rated = rpm_rated * 2.0 * math.pi / 60.0
    w_no_load = w_rated / rated_fraction
    torque_stall = torque_rated / (1.0 - rated_fraction)
    kt = torque_rated / (current_rated - current_no_load)
    current_stall = current_no_load + torque_stall / kt
    r = v_rated / current_stall
    ke = (v_rated - current_no_load * r) / w_no_load
    return {
        'kt': kt, 'ke': ke, 'r': r,
        'stiffness': kt * ke / r,                    # N m s/rad: p_gain
        'friction': kt * current_no_load,            # N m, gearbox Coulomb
        'armature': rotor_inertia * gear_ratio ** 2,  # kg m^2 at the wheel
        'torque_limit': kt * current_limit,          # N m: cmd_max
    }


MOTOR = motor_constants()


def pulse_duty(frequency, duty):
    """A pulse train as the duty it would be at 50 Hz: the ESC reads width."""
    if frequency <= 0.0 or duty <= 0.0:
        return 0.0
    width = duty / 100.0 / frequency
    return width / PERIOD_50HZ * 100.0


class Esc:
    """One channel of the brushed ESC: pulse in, motor volts out.

    ``forward`` and ``reverse`` are (duty, volts) pairs, both listed from the
    edge of the deadband outwards with volts as magnitudes; the first pair of
    each is the edge, at 0 V. Between pairs the voltage is interpolated;
    past the last it carries on along the last segment, up to the battery.
    With no pulses at all -- the line held low, or the program that drove it
    gone -- the ESC holds its motors at 0 V, which with the terminals
    shorted is a brake.
    """

    def __init__(self, forward, reverse, battery=BATTERY):
        self.forward = sorted((float(d), float(v)) for d, v in forward)
        self.reverse = sorted(((float(d), float(v)) for d, v in reverse),
                              reverse=True)
        if self.forward[0][1] != 0.0 or self.reverse[0][1] != 0.0:
            raise ValueError('the first forward and reverse pairs are the '
                             'deadband edges and must be 0 V')
        if not self.reverse[0][0] < NEUTRAL < self.forward[0][0]:
            raise ValueError('the deadband must contain neutral')
        self.battery = float(battery)

    @classmethod
    def from_yaml(cls, path):
        with open(path) as handle:
            data = yaml.safe_load(handle)
        return cls(data['forward'], data['reverse'],
                   data.get('battery', BATTERY))

    def volts(self, pulse):
        """Signed motor voltage for a pulse train ``(frequency, duty)``.

        ``pulse`` is None when there are no pulses.
        """
        if pulse is None:
            return 0.0
        duty = pulse_duty(*pulse)
        if duty <= 0.0:
            return 0.0
        if duty > self.forward[0][0]:
            return min(_along(duty, self.forward), self.battery)
        if duty < self.reverse[0][0]:
            return -min(_along(-duty, [(-d, v) for d, v in self.reverse]),
                        self.battery)
        return 0.0

    def target(self, pulse):
        """The wheel's no-load speed in rad/s: the JointController target."""
        return self.volts(pulse) / MOTOR['ke']


def straight_volts(speed, rolling=0.0):
    """A first guess at the volts that drive ``speed`` m/s on the level.

    Back-EMF at that wheel speed plus the drop the gearbox friction (and any
    rolling resistance, N m per wheel) costs. tools/calibrate.py starts from
    this and corrects it against the simulation.
    """
    omega = speed / WHEEL_RADIUS
    load = MOTOR['friction'] + rolling
    return MOTOR['ke'] * omega + MOTOR['r'] * load / MOTOR['kt']


def _along(x, curve):
    """Piecewise-linear y at ``x`` on ascending (x, y) pairs, extrapolated."""
    if x <= curve[0][0]:
        return curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = curve[-2], curve[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)

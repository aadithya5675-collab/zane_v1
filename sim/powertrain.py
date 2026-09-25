"""Battery, ESC, drive motors and the bucket servo, as electrical machines.

Nothing here is a velocity target. The Pi writes a PWM duty to each ESC
channel (exactly what rover_motor_driver writes, through the production
DutyProfile), the ESC chops the battery voltage, each gearmotor turns volts
and wheel speed into torque and current, and the current comes out of a
battery whose voltage sags under load and runs down. So the rover slows on a
slope, in a rut and when the bucket bites, exactly as the real one will, and
every run ends with the watt-hours it cost -- which the berm score divides by.

PARTS

  Battery   LiPo 3500 mAh. 6S is assumed (the project notes say the Pi's buck
            runs off a 6S pack); pass cells=3 if the drive pack is 3S.
  ESC       two-channel brushed, RC pulse input: 1.5 ms neutral, 2.0 ms full,
            a +/-0.02 ms deadband (the bench found forward starting at 7.6 %
            duty, i.e. 1.52 ms). Neutral shorts the motor (drag brake).
  Motors    Orange OG555, 12 V, 500 RPM, 45.8 N-cm rated, 4.05 A at rated
            load, 20:1 gearbox (Robu.in / the maker's drawing). Stall figures
            are not published; they are derived below from the rated point
            assuming it sits at 80 % of no-load speed, as it does for this
            motor family. Measure a stall current to replace the guess.
  Servo     60 kg-cm (5.88 N m), 270 deg travel, ~0.15 s/60 deg, on a 7.4 V
            BEC. Its own position loop, limited by its motor's torque-speed
            line.

All motor quantities are at the OUTPUT shaft (after the gearbox), so Kt is
smaller than Ke by the gearbox efficiency (~70 %).
"""
import math
from dataclasses import dataclass, field

#: The design payload per scoop. The servo is sized for it; the HUD and
#: tests measure a scoop against it.
PAYLOAD_TARGET_KG = 1.0


# ================================================================ battery
_OCV = [(0.00, 3.30), (0.05, 3.55), (0.10, 3.63), (0.20, 3.70), (0.40, 3.77),
        (0.60, 3.86), (0.80, 3.98), (0.90, 4.07), (1.00, 4.20)]


@dataclass
class Battery:
    """A LiPo pack: open-circuit voltage by state of charge, internal
    resistance, coulomb counting, and an energy meter."""

    cells: int = 6
    capacity_ah: float = 3.5
    r_cell: float = 0.011            # ohm per cell, a 3500 mAh 30C pack
    soc: float = 1.0
    used_wh: float = 0.0
    used_ah: float = 0.0
    current: float = 0.0

    def ocv(self):
        """Open-circuit pack voltage at the present charge."""
        s = min(max(self.soc, 0.0), 1.0)
        for (s0, v0), (s1, v1) in zip(_OCV[:-1], _OCV[1:]):
            if s <= s1:
                return self.cells * (v0 + (v1 - v0) * (s - s0) / (s1 - s0))
        return self.cells * _OCV[-1][1]

    @property
    def resistance(self):
        """Pack internal resistance, ohm."""
        return self.cells * self.r_cell

    def voltage(self, current=None):
        """Terminal voltage while delivering ``current`` amps."""
        i = self.current if current is None else current
        return self.ocv() - i * self.resistance

    def draw(self, power, dt):
        """Deliver ``power`` watts for ``dt`` s; returns the terminal voltage."""
        ocv, r = self.ocv(), self.resistance
        # P = (ocv - i r) i  ->  the smaller root is the physical one
        disc = ocv * ocv - 4.0 * r * power
        i = (ocv - math.sqrt(max(disc, 0.0))) / (2.0 * r)
        self.current = i
        self.soc -= i * dt / (self.capacity_ah * 3600.0)
        self.used_ah += i * dt / 3600.0
        self.used_wh += power * dt / 3600.0
        return ocv - i * r


# ================================================================ ESC
@dataclass
class Esc:
    """One channel of a brushed RC ESC: pulse width in, volts out."""

    neutral_ms: float = 1.5
    full_ms: float = 2.0
    deadband_ms: float = 0.02
    current_limit: float = 20.0     # A per channel (two motors share it)
    efficiency: float = 0.95

    def throttle(self, duty_percent, period_ms=20.0):
        """Signed throttle 0..1 for a PWM duty (percent of a 50 Hz period)."""
        pulse = duty_percent / 100.0 * period_ms
        span = self.full_ms - self.neutral_ms - self.deadband_ms
        off = pulse - self.neutral_ms
        if abs(off) <= self.deadband_ms:
            return 0.0
        mag = min((abs(off) - self.deadband_ms) / span, 1.0)
        return math.copysign(mag, off)


# ================================================================ motors
@dataclass
class DcMotor:
    """A brushed gearmotor at its output shaft: V and omega in, torque out."""

    v_rated: float = 12.0
    rpm_rated: float = 500.0
    torque_rated: float = 0.458          # N m (45.8 N-cm)
    current_rated: float = 4.05          # A
    current_no_load: float = 0.40        # A, typical for a 555 (assumed)
    rated_fraction: float = 0.80         # rated speed / no-load speed (assumed)
    rotor_inertia: float = 2.0e-6        # kg m^2 at the motor (a 555, assumed)
    gear_ratio: float = 20.0
    current: float = 0.0
    torque: float = 0.0

    def __post_init__(self):
        """Derive Kt, Ke, R and stall from the rated point."""
        w_rated = self.rpm_rated * 2 * math.pi / 60
        self.w_no_load = w_rated / self.rated_fraction
        self.torque_stall = self.torque_rated / (1.0 - self.rated_fraction)
        self.kt = self.torque_rated / (self.current_rated - self.current_no_load)
        self.current_stall = self.current_no_load + self.torque_stall / self.kt
        self.r = self.v_rated / self.current_stall
        self.ke = (self.v_rated - self.current_no_load * self.r) / self.w_no_load
        self.friction = self.kt * self.current_no_load

    @property
    def armature(self):
        """Rotor inertia seen at the output shaft, kg m^2."""
        return self.rotor_inertia * self.gear_ratio ** 2

    def step(self, volts, omega, current_limit=None):
        """Torque at the shaft for terminal ``volts`` at shaft speed ``omega``.

        Back-EMF makes this a damper as well as a source: at neutral the ESC
        shorts the terminals and the motor brakes itself.
        """
        i = (volts - self.ke * omega) / self.r
        if current_limit is not None:
            i = max(-current_limit, min(current_limit, i))
        self.current = i
        self.torque = self.kt * i - self.friction * math.tanh(omega / 0.5)
        return self.torque

    def electrical_power(self, volts):
        """Power flowing into the motor terminals, W (negative = regen)."""
        return volts * self.current


# ================================================================ servo
@dataclass
class Servo:
    """A hobby servo: its own position loop, limited by its motor."""

    torque_stall: float = 5.88               # N m (60 kg-cm)
    speed_no_load: float = math.radians(60) / 0.15
    travel: float = math.radians(270.0)
    volts: float = 7.4
    current_stall: float = 5.5               # A
    current_idle: float = 0.15
    kp: float = 110.0                        # N m / rad: full torque at ~3 deg
    kd: float = 1.2
    bec_efficiency: float = 0.85
    target: float = 0.0
    torque: float = 0.0
    current: float = 0.0
    peak_torque: float = field(default=0.0)

    @property
    def limits(self):
        """(low, high) joint angle, rad, centred on the CAD pose."""
        return (-self.travel / 2, self.travel / 2)

    def command(self, angle):
        """Set the target angle, clamped to the servo's travel."""
        low, high = self.limits
        self.target = min(max(angle, low), high)

    def step(self, angle, omega):
        """Torque the servo applies at ``angle``, ``omega``."""
        want = self.kp * (self.target - angle) - self.kd * omega
        # Its motor's torque-speed line: less torque available the faster it
        # already turns the same way; braking torque is not so limited.
        if want * omega > 0:
            avail = self.torque_stall * max(0.0, 1.0 - abs(omega) / self.speed_no_load)
        else:
            avail = self.torque_stall
        self.torque = max(-avail, min(avail, want))
        kt = self.torque_stall / (self.current_stall - self.current_idle)
        self.current = self.current_idle + abs(self.torque) / kt
        self.peak_torque = max(self.peak_torque, abs(self.torque))
        return self.torque

    def battery_power(self):
        """What the servo costs the battery through its BEC, W."""
        return self.volts * self.current / self.bec_efficiency


#: The Pi 5 (4 GB, busy), the A1 LiDAR, the webcam and the ESC logic, through
#: the 5 A buck at ~90 %: about 10 W off the pack whatever the rover does.
ELECTRONICS_W = 10.0

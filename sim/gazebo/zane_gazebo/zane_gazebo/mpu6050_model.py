"""An MPU6050's registers and gyro, as the rover's driver sees them. No ROS.

The chip is modelled at its I2C interface -- the register file and how it
answers transfers -- so the rover's own driver (mpu6050.MPU6050) runs
against it unchanged: the reset it polls for, waking it, the accelerometer
standby it reads back, the range and low-pass it selects, and the six-byte
burst it reads the gyro with.

What the gyro reports is Gazebo's true body rate made into what this part
measures:

* a zero-rate offset per axis -- the rover's GY-521 reads 1-3 deg/s
  standing still, which is why the driver calibrates before every run --
  that also wanders slowly (a random walk);
* white noise at the datasheet's 0.005 deg/s/sqrt(Hz);
* the digital low-pass CONFIG selects (the driver picks 21 Hz);
* saturation at the selected range and 16-bit quantisation.

Reset behaves as measured on the rover's unit (mpu6050.py): the chip does
not acknowledge anything for about 120 ms after DEVICE_RESET, and comes back
asleep. One documented trap is kept too: clocking it from the X-gyro PLL
while that gyro is in standby hangs it until power is removed.
"""
import math
import random
import struct
import time

PWR_MGMT_1 = 0x6B
PWR_MGMT_2 = 0x6C
SMPLRT_DIV = 0x19
CONFIG = 0x1A
GYRO_CONFIG = 0x1B
TEMP_OUT_H = 0x41
GYRO_XOUT_H = 0x43
WHO_AM_I = 0x75

#: LSB per deg/s for GYRO_CONFIG's FS_SEL 0..3.
GYRO_LSB = (131.0, 65.5, 32.8, 16.4)
#: Gyro bandwidth (Hz) for CONFIG's DLPF_CFG 0..7 (datasheet table).
DLPF_HZ = (256.0, 188.0, 98.0, 42.0, 20.0, 10.0, 5.0, 256.0)


class Nak(Exception):
    """The chip did not acknowledge: the bus reports EREMOTEIO."""


class Mpu6050:
    """One MPU6050 at one I2C address."""

    def __init__(self, bias_dps=(0.6, -0.4, 1.8), noise_density=0.005,
                 bias_walk=0.002, temperature=31.0, reset_time=0.12,
                 seed=None, clock=time.monotonic):
        """``bias_dps`` is the zero-rate offset (deg/s) of x, y, z;
        ``bias_walk`` how far it wanders, deg/s per sqrt(s); ``clock`` is
        wall time, which the chip's reset runs on.
        """
        self.bias = [math.radians(b) for b in bias_dps]
        self.noise_density = math.radians(noise_density)
        self.bias_walk = math.radians(bias_walk)
        self.temperature = float(temperature)
        self.reset_time = float(reset_time)
        self._random = random.Random(seed)
        self._clock = clock
        self._filtered = [0.0, 0.0, 0.0]
        self._last_t = None
        self.hung = False
        self.samples = 0
        self._power_on()

    # ------------------------------------------------------------ registers
    def _power_on(self):
        self.regs = bytearray(128)
        self.regs[PWR_MGMT_1] = 0x40          # asleep after power-up
        self.regs[WHO_AM_I] = 0x68
        self._pointer = 0
        self._busy_until = 0.0
        self._write_temperature()

    def _write_temperature(self):
        raw = int(round((self.temperature - 36.53) * 340.0))
        self.regs[TEMP_OUT_H:TEMP_OUT_H + 2] = struct.pack('>h', raw)

    @property
    def asleep(self):
        return bool(self.regs[PWR_MGMT_1] & 0x40)

    def transfer(self, operations):
        """Run one I2C transaction: a list of ``('w', bytes)`` / ``('r', n)``.

        Returns the bytes of each read, in order. Raises :class:`Nak` when
        the chip does not answer.
        """
        if self.hung or self._clock() < self._busy_until:
            raise Nak()
        reads = []
        for kind, payload in operations:
            if kind == 'w':
                data = bytes(payload)
                if not data:
                    continue
                self._pointer = data[0] & 0x7F
                for value in data[1:]:
                    self._write(self._pointer, value)
                    self._pointer = (self._pointer + 1) & 0x7F
            else:
                out = []
                for _ in range(int(payload)):
                    out.append(self.regs[self._pointer])
                    self._pointer = (self._pointer + 1) & 0x7F
                reads.append(out)
        return reads

    def _write(self, register, value):
        if register == WHO_AM_I or 0x3B <= register <= 0x48:
            return                                 # read-only
        if register == PWR_MGMT_1 and value & 0x80:
            self._power_on()                       # DEVICE_RESET
            self._busy_until = self._clock() + self.reset_time
            self._filtered = [0.0, 0.0, 0.0]
            return
        # The X-gyro PLL needs the X gyro running. Selecting it while the
        # chip is still asleep (straight after reset) or with that gyro in
        # standby leaves the chip on a clock that never starts.
        gyro_was_off = self.asleep or self.regs[PWR_MGMT_2] & 0x04
        self.regs[register] = value & 0xFF
        x_gyro_off = self.regs[PWR_MGMT_2] & 0x04
        if (register in (PWR_MGMT_1, PWR_MGMT_2)
                and self.regs[PWR_MGMT_1] & 0x07 == 1
                and (x_gyro_off or (register == PWR_MGMT_1 and gyro_was_off))):
            self.hung = True

    # -------------------------------------------------------------- the gyro
    @property
    def bandwidth(self):
        return DLPF_HZ[self.regs[CONFIG] & 0x07]

    @property
    def lsb_per_dps(self):
        return GYRO_LSB[(self.regs[GYRO_CONFIG] >> 3) & 0x03]

    def update(self, rate, t):
        """Take one true body rate sample ``(x, y, z)`` rad/s at sim time t."""
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        if dt <= 0.0 or dt > 0.5:
            dt = 0.0
        if dt > 0.0 and self.bias_walk > 0.0:
            step = self.bias_walk * math.sqrt(dt)
            self.bias = [b + self._random.gauss(0.0, step) for b in self.bias]
        if self.asleep or self.hung:
            return
        standby = self.regs[PWR_MGMT_2]
        sigma = (self.noise_density * math.sqrt(0.5 / dt) if dt > 0.0
                 else 0.0)
        alpha = (1.0 - math.exp(-2.0 * math.pi * self.bandwidth * dt)
                 if dt > 0.0 else 1.0)
        full_scale = 32767.0 / self.lsb_per_dps
        raw = []
        for axis in range(3):
            if standby & (0x04 >> axis):
                raw.append(0)
                continue
            measured = (rate[axis] + self.bias[axis]
                        + (self._random.gauss(0.0, sigma) if sigma else 0.0))
            self._filtered[axis] += alpha * (measured - self._filtered[axis])
            dps = max(-full_scale, min(full_scale,
                                       math.degrees(self._filtered[axis])))
            raw.append(int(round(dps * self.lsb_per_dps)))
        self.regs[GYRO_XOUT_H:GYRO_XOUT_H + 6] = struct.pack('>hhh', *raw)
        self.samples += 1

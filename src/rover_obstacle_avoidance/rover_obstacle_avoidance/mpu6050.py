"""MPU6050 (GY-521) driver and yaw tracking. No ROS, no I2C in the maths.

Two pieces, deliberately separated:

:class:`MPU6050` talks to the chip over I2C and returns SI units. It is the
part that cannot be tested without hardware.

:class:`YawTracker` turns a stream of gyro-Z samples into a heading, and is
pure arithmetic, so the part that actually decides where the rover thinks it
is pointing can be tested on a laptop.

The chip is configured to match the settings already proven on this rover's
Arduino code: +/-500 deg/s on the gyro, +/-8 g on the accelerometer, and the
21 Hz filter. Those are not arbitrary -- 500 deg/s comfortably covers a pivot
at 0.6 rad/s (34 deg/s) with resolution to spare, and the low-pass keeps motor
vibration out of the integral.

What this cannot do is know true north, and it will drift: a gyro integrated
open-loop always does. Two things keep that honest. The bias is measured
before the run rather than assumed, because an uncalibrated MPU6050 walks off
at degrees per second and will ruin a turn inside ten seconds. And the bias is
re-estimated whenever the rover is provably still, which is most of the time
it spends stopped in front of an obstacle.
"""
import math
import time

# Register map, from the MPU-6000/6050 register document.
_PWR_MGMT_1 = 0x6B
_SMPLRT_DIV = 0x19
_CONFIG = 0x1A
_GYRO_CONFIG = 0x1B
_ACCEL_CONFIG = 0x1C
_ACCEL_XOUT_H = 0x3B
_WHO_AM_I = 0x75

#: Full-scale selections, as (register value, LSB per unit).
_GYRO_RANGES = {250: (0x00, 131.0), 500: (0x08, 65.5),
                1000: (0x10, 32.8), 2000: (0x18, 16.4)}
_ACCEL_RANGES = {2: (0x00, 16384.0), 4: (0x08, 8192.0),
                 8: (0x10, 4096.0), 16: (0x18, 2048.0)}

#: Digital low-pass settings, as {gyro bandwidth in Hz: register value}. With
#: any of these enabled the gyro output rate is 1 kHz, which is what
#: ``sample_rate`` is divided down from.
_DLPF = {260: 0, 184: 1, 94: 2, 44: 3, 21: 4, 10: 5, 5: 6}

_GRAVITY = 9.80665


class MPU6050:
    """An MPU6050 on an I2C bus, returning SI units.

    ``address`` is 0x68 with AD0 tied low (the usual GY-521 wiring) and 0x69
    with AD0 high, which is the escape route if something else on the bus
    already answers to 0x68.
    """

    def __init__(self, bus=1, address=0x68, gyro_range=500, accel_range=8,
                 bandwidth=21, sample_rate=200, retries=4):
        """Open the bus and configure the chip; raises if it does not answer."""
        try:
            from smbus2 import SMBus, i2c_msg
        except ImportError as exc:                      # pragma: no cover
            raise RuntimeError(
                'smbus2 is needed to talk to the MPU6050: '
                'pip install smbus2 (or apt install python3-smbus2)') from exc
        self._i2c_msg = i2c_msg

        if gyro_range not in _GYRO_RANGES:
            raise ValueError(f'gyro_range must be one of {sorted(_GYRO_RANGES)}')
        if accel_range not in _ACCEL_RANGES:
            raise ValueError(f'accel_range must be one of '
                             f'{sorted(_ACCEL_RANGES)}')
        if bandwidth not in _DLPF:
            raise ValueError(f'bandwidth must be one of {sorted(_DLPF)}')

        self.address = address
        self.retries = max(1, int(retries))
        self._bus = SMBus(bus)

        who = self._read(_WHO_AM_I, 1)[0]
        # Genuine parts report 0x68; several clones report 0x70, 0x72 or 0x98
        # and are otherwise identical. Refusing them would fail on hardware
        # that works, so this only checks that something plausible answered.
        if who == 0x00 or who == 0xFF:
            raise RuntimeError(
                f'no MPU6050 at 0x{address:02x} (WHO_AM_I read back '
                f'0x{who:02x}). Check wiring and i2cdetect -y {bus}.')
        self.who_am_i = who

        # Reset, then wake on the internal 8 MHz oscillator (CLKSEL 0).
        #
        # NOT the X-gyro PLL, which is what this driver tried first and what
        # cost most of a bench session. CLKSEL 1 clocks the chip from a PLL
        # locked to the X gyro -- but immediately after a reset the gyro is in
        # standby, so that reference does not exist yet. The chip is then
        # running from a clock that never starts, and it stops answering I2C
        # completely and permanently: no NAK recovery, no timeout, nothing but
        # removing its power brings it back.
        #
        # The failure is brutally misleading. i2cdetect still shows the device
        # -- the address phase is handled without the internal clock -- while
        # every transfer fails with EREMOTEIO, which looks exactly like a
        # broken SDA line. It sent us to change jumper wires and lower the bus
        # speed, and the "fixes" appeared to work only because unplugging
        # things cut the module's power and cleared the hang.
        #
        # The internal oscillator is always available, which is the entire
        # point. Its ~1 percent accuracy costs nothing here: the heading is
        # integrated against dt measured on the host, so the chip's own
        # timebase is never used for anything.
        self._write(_PWR_MGMT_1, 0x80)
        self._wait_for_reset()
        self._write(_PWR_MGMT_1, 0x00)
        time.sleep(0.05)
        awake = self._read(_PWR_MGMT_1, 1)[0]
        if awake & 0x40:
            raise RuntimeError(
                f'MPU6050 at 0x{self.address:02x} is still asleep after being '
                f'woken (PWR_MGMT_1=0x{awake:02x})')

        self._write(_CONFIG, _DLPF[bandwidth])
        gyro_bits, self._gyro_lsb = _GYRO_RANGES[gyro_range]
        accel_bits, self._accel_lsb = _ACCEL_RANGES[accel_range]
        self._write(_GYRO_CONFIG, gyro_bits)
        self._write(_ACCEL_CONFIG, accel_bits)

        divider = max(0, min(255, int(round(1000.0 / sample_rate)) - 1))
        self._write(_SMPLRT_DIV, divider)
        self.sample_rate = 1000.0 / (divider + 1)
        time.sleep(0.05)

    def read(self):
        """Return ``(accel, gyro, temperature)`` in m/s^2, rad/s and degrees C.

        One 14-byte burst, so the accelerometer and gyro samples belong to the
        same instant. Reading them separately lets the chip update in between,
        which matters when the stillness test compares the two.
        """
        raw = self._read(_ACCEL_XOUT_H, 14)
        values = [self._signed(raw[i], raw[i + 1]) for i in range(0, 14, 2)]
        accel = tuple(v / self._accel_lsb * _GRAVITY for v in values[0:3])
        temperature = values[3] / 340.0 + 36.53
        gyro = tuple(math.radians(v / self._gyro_lsb) for v in values[4:7])
        return accel, gyro, temperature

    def _wait_for_reset(self, timeout=1.0, interval=0.02):
        """Wait until the chip has finished resetting and will talk again.

        A fixed sleep was wrong. While DEVICE_RESET is in progress the chip
        does not acknowledge its address at all, and the next write fails with
        EREMOTEIO -- which looks exactly like a wiring fault and sent a good
        half hour after one. Measured on this unit: it NAKs at 50 ms and at
        100 ms, and answers by 150 ms with the reset bit already clear. The
        old code waited 100 ms, so it failed here every time and would have
        passed on a slightly quicker part, which is the worst kind of bug.

        Polling instead of guessing means it works on whichever clone is
        fitted, and takes only as long as that part actually needs.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(interval)
            try:
                if not self._read(_PWR_MGMT_1, 1)[0] & 0x80:
                    return
            except OSError:
                # Expected while it is still in reset: it is not answering.
                continue
        raise RuntimeError(
            f'MPU6050 at 0x{self.address:02x} did not come out of reset '
            f'within {timeout:.1f}s')

    def _read(self, register, count):
        """Read ``count`` bytes starting at ``register``.

        Raw I2C transactions rather than the SMBus helpers, and that is not a
        style preference. On the Pi 5 the RP1's controller acknowledges the
        address -- i2cdetect finds the chip perfectly -- and then fails every
        SMBus read_byte_data with EREMOTEIO, while the identical exchange
        expressed as an I2C_RDWR transaction works. The bus was fine, the
        chip was fine, and the driver was using the one path that does not
        work on this hardware. I2C_RDWR is supported by every Linux adapter
        worth the name, so there is nothing to fall back to and no reason to.

        Write-then-read is sent as a single transaction, so the register
        pointer cannot be disturbed between setting it and reading from it.
        """
        def once():
            write = self._i2c_msg.write(self.address, [register])
            read = self._i2c_msg.read(self.address, count)
            self._bus.i2c_rdwr(write, read)
            return list(read)
        return self._retry(once)

    def _write(self, register, value):
        """Write one byte to ``register``."""
        self._retry(lambda: self._bus.i2c_rdwr(
            self._i2c_msg.write(self.address, [register, value & 0xFF])))

    def _retry(self, operation):
        """Run one bus operation, tolerating a couple of transient failures.

        Not a way of living with bad wiring -- a link that needs this to work
        is broken, and the retries will not hide that, because a real fault
        fails every attempt and still raises. This is for the genuine
        transients: the rover powers the module, the LiDAR, both ESCs and the
        Pi from one battery and switches all of it at once, and the IMU node
        starts in the middle of that. Measured here, the chip refused its
        first two reads immediately after power-up and then ran 3627 of 3627
        burst reads without a single failure. Aborting the node on the first
        of those two would be a self-inflicted outage.
        """
        last = None
        for attempt in range(self.retries):
            try:
                return operation()
            except OSError as error:
                last = error
                time.sleep(0.005 * (attempt + 1))
        raise last

    def close(self):
        """Release the bus."""
        try:
            self._bus.close()
        except Exception:                               # pragma: no cover
            pass

    @staticmethod
    def _signed(high, low):
        """Combine two bytes into a signed 16-bit value."""
        value = (high << 8) | low
        return value - 65536 if value & 0x8000 else value


class YawTracker:
    """Integrate gyro-Z into a heading, and keep the bias honest.

    Pure arithmetic: feed it samples, ask it for a heading. The rover's whole
    idea of which way it is pointing rests on this, so it is kept where it can
    be tested.
    """

    def __init__(self, invert=False, still_rate=0.02, still_gravity=0.6,
                 still_time=0.75, bias_gain=0.05):
        """Configure the drift handling.

        ``invert`` flips the sign, for an IMU mounted upside down. Everything
        downstream is REP-103: z up, yaw positive to the left.

        ``still_rate`` (rad/s) and ``still_gravity`` (m/s^2 away from 1 g) are
        how "not moving" is recognised; ``still_time`` is how long that must
        hold before the bias is touched, and ``bias_gain`` how sharply it is
        pulled towards the reading then. Small on purpose -- correcting the
        bias during a slow deliberate turn would teach it that turning is
        standing still.
        """
        self.invert = bool(invert)
        self.still_rate = float(still_rate)
        self.still_gravity = float(still_gravity)
        self.still_time = float(still_time)
        self.bias_gain = float(bias_gain)
        self.bias = 0.0
        self.yaw = 0.0
        self.calibrated = False
        self._still_for = 0.0

    def calibrate(self, samples):
        """Average stationary gyro-Z samples (rad/s) into the bias estimate.

        The rover must be still and on the ground for this. It is the single
        most important thing in the file: a raw MPU6050 typically reads one to
        three degrees a second with nothing moving, which is twenty degrees of
        invented turn in the time it takes to plan a way past a chair.
        """
        samples = [float(s) for s in samples]
        if not samples:
            raise ValueError('calibrate needs at least one sample')
        spread = max(samples) - min(samples)
        self.bias = sum(samples) / len(samples)
        self.calibrated = True
        self.yaw = 0.0
        self._still_for = 0.0
        return self.bias, spread

    def update(self, gyro_z, dt, gravity=None):
        """Integrate one sample and return the new heading in radians.

        ``gravity`` is the magnitude of the measured acceleration, used only
        to corroborate stillness. Pass ``None`` to judge stillness on the gyro
        alone.
        """
        dt = float(dt)
        if dt <= 0.0 or dt > 1.0:
            # A stalled or wildly late sample says nothing about the heading,
            # and integrating it would invent a turn out of scheduler jitter.
            return self.yaw
        rate = -float(gyro_z) if self.invert else float(gyro_z)
        corrected = rate - self.bias

        still = abs(corrected) < self.still_rate
        if still and gravity is not None:
            still = abs(gravity - _GRAVITY) < self.still_gravity
        if still:
            self._still_for += dt
            if self._still_for >= self.still_time:
                # Leaky, not a reset: the bias walks with temperature over a
                # run, and this follows it without ever jumping.
                self.bias += self.bias_gain * corrected
        else:
            self._still_for = 0.0

        self.yaw = normalise(self.yaw + corrected * dt)
        return self.yaw

    @property
    def stationary(self):
        """Report whether the tracker currently believes nothing is moving."""
        return self._still_for >= self.still_time


def normalise(angle):
    """Wrap an angle into [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi

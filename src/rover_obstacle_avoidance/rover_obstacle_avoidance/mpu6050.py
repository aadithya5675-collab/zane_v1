"""MPU6050 (GY-521) driver and yaw tracking. No ROS, no I2C in the maths.

Two pieces, deliberately separated:

:class:`MPU6050` talks to the chip over I2C and returns SI units. It is the
part that cannot be tested without hardware.

:class:`YawTracker` turns a stream of gyro-Z samples into a heading, and is
pure arithmetic, so the part that actually decides where the rover thinks it
is pointing can be tested on a laptop.

**Gyroscope only.** The accelerometer is not read, and is not merely ignored:
its three axes are put into standby before the chip is ever woken, so the
analog front end never powers up at all. That is an operator decision and it
is also the right one here. A planar rover on a floor gets nothing from
accelerometer data that the gyro does not already give -- tilt correction
matters on something that pitches and rolls -- and integrating noisy
accelerations would only add error to a heading. It also cuts the chip's
supply current, which on this rover is not a small consideration.

The gyro range and filter match the settings already proven on this rover's
Arduino code: +/-500 deg/s and the 21 Hz low-pass. Those are not arbitrary --
500 deg/s comfortably covers a pivot at 0.6 rad/s (34 deg/s) with resolution
to spare, and the low-pass keeps motor vibration out of the integral.

What this cannot do is know true north, and it will drift: a gyro integrated
open-loop always does. Two things keep that honest. The bias is measured
before the run rather than assumed, because an uncalibrated MPU6050 walks off
at degrees per second and will ruin a turn inside ten seconds. And the bias is
re-estimated whenever the rover is known to be standing still.
"""
import math
import time

# Register map, from the MPU-6000/6050 register document.
_PWR_MGMT_1 = 0x6B
_PWR_MGMT_2 = 0x6C
_SMPLRT_DIV = 0x19
_CONFIG = 0x1A
_GYRO_CONFIG = 0x1B
_GYRO_XOUT_H = 0x43
_WHO_AM_I = 0x75

#: Put all three accelerometer axes in standby and leave all three gyro axes
#: running. Written before the chip is woken, so the accelerometer never draws
#: power.
_ACCEL_STANDBY = 0x38

#: Full-scale gyro selections, as (register value, LSB per deg/s).
_GYRO_RANGES = {250: (0x00, 131.0), 500: (0x08, 65.5),
                1000: (0x10, 32.8), 2000: (0x18, 16.4)}

#: Digital low-pass settings, as {gyro bandwidth in Hz: register value}. With
#: any of these enabled the gyro output rate is 1 kHz, which is what
#: ``sample_rate`` is divided down from.
_DLPF = {260: 0, 184: 1, 94: 2, 44: 3, 21: 4, 10: 5, 5: 6}


class MPU6050:
    """An MPU6050 on an I2C bus, reporting angular rate in rad/s.

    ``address`` is 0x68 with AD0 tied low (the usual GY-521 wiring) and 0x69
    with AD0 high, which is the escape route if something else on the bus
    already answers to 0x68.
    """

    def __init__(self, bus=1, address=0x68, gyro_range=500, bandwidth=21,
                 sample_rate=200, retries=4):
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

        self._write(_PWR_MGMT_1, 0x80)
        self._wait_for_reset()

        # Accelerometer axes to standby BEFORE waking, so its analog front end
        # never powers up even momentarily.
        self._write(_PWR_MGMT_2, _ACCEL_STANDBY)

        # Wake on the internal 8 MHz oscillator (CLKSEL 0).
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
        # broken SDA line.
        #
        # The internal oscillator is always available, which is the entire
        # point. Its ~1 percent accuracy costs nothing here: the heading is
        # integrated against dt measured on the host, so the chip's own
        # timebase is never used for anything.
        self._write(_PWR_MGMT_1, 0x00)
        time.sleep(0.05)
        awake = self._read(_PWR_MGMT_1, 1)[0]
        if awake & 0x40:
            raise RuntimeError(
                f'MPU6050 at 0x{self.address:02x} is still asleep after being '
                f'woken (PWR_MGMT_1=0x{awake:02x})')

        self._write(_CONFIG, _DLPF[bandwidth])
        gyro_bits, self._gyro_lsb = _GYRO_RANGES[gyro_range]
        self._write(_GYRO_CONFIG, gyro_bits)

        divider = max(0, min(255, int(round(1000.0 / sample_rate)) - 1))
        self._write(_SMPLRT_DIV, divider)
        self.sample_rate = 1000.0 / (divider + 1)
        time.sleep(0.05)

        # Prove the accelerometer really is down, rather than trusting the
        # write. If a clone ignores PWR_MGMT_2 the rover still runs correctly
        # -- nothing reads the accelerometer either way -- but the operator
        # asked for it off and is entitled to know if it is not.
        self.accel_standby = bool(
            self._read(_PWR_MGMT_2, 1)[0] & _ACCEL_STANDBY == _ACCEL_STANDBY)

    def read_gyro(self):
        """Return angular rate as ``(x, y, z)`` in rad/s, right-handed, z up.

        Six bytes in one burst starting at GYRO_XOUT_H. The accelerometer
        registers sit below these and are simply never addressed.
        """
        raw = self._read(_GYRO_XOUT_H, 6)
        values = [self._signed(raw[i], raw[i + 1]) for i in range(0, 6, 2)]
        return tuple(math.radians(v / self._gyro_lsb) for v in values)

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

        Raw I2C transactions rather than the SMBus helpers. Write-then-read is
        sent as a single transaction, so the register pointer cannot be
        disturbed between setting it and reading from it.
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
        starts in the middle of that.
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

    def __init__(self, invert=False, still_rate=0.02, still_time=0.75,
                 bias_gain=0.05):
        """Configure the drift handling.

        ``invert`` flips the sign, for an IMU mounted upside down. Everything
        downstream is REP-103: z up, yaw positive to the left.

        ``still_rate`` (rad/s) is the rate below which the rover might be
        standing still, ``still_time`` how long that must hold before the bias
        is touched, and ``bias_gain`` how sharply it is pulled towards the
        reading then. Deliberately gentle: correcting the bias during a slow
        deliberate turn would teach it that turning is standing still.
        """
        self.invert = bool(invert)
        self.still_rate = float(still_rate)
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

    def update(self, gyro_z, dt, moving=None):
        """Integrate one sample and return the new heading in radians.

        ``moving`` is what the rover has been *told* to do -- True when a
        non-zero twist is being commanded. It is the veto on re-learning the
        bias, and it replaces the accelerometer that used to corroborate
        stillness. It is a better witness than the accelerometer ever was: a
        rover being pushed across a floor at constant speed reads exactly 1 g,
        so the accelerometer called that standing still, while the command
        stream knows perfectly well the wheels are turning. Pass ``None`` when
        no command is known and stillness is judged on the gyro alone.
        """
        dt = float(dt)
        if dt <= 0.0 or dt > 1.0:
            # A stalled or wildly late sample says nothing about the heading,
            # and integrating it would invent a turn out of scheduler jitter.
            return self.yaw
        rate = -float(gyro_z) if self.invert else float(gyro_z)
        corrected = rate - self.bias

        still = abs(corrected) < self.still_rate and not moving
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


def paced_samples(read, count, period, clock=time.monotonic, sleep=time.sleep):
    """Call ``read`` ``count`` times, no faster than once per ``period``.

    Each read is scheduled against a fixed timetable rather than slept for a
    fixed time after the last one, so slow I2C transactions do not stretch
    the calibration window. ``clock`` and ``sleep`` are injectable so this
    can be tested without waiting.
    """
    samples = []
    start = clock()
    for index in range(int(count)):
        wait = start + index * period - clock()
        if wait > 0.0:
            sleep(wait)
        samples.append(read())
    return samples


def window_drift(samples, windows=5):
    """How much the average rate wanders across ``windows`` equal slices.

    The test for "was the rover still while calibrating". Peak-to-peak
    spread is the wrong one on this rover: with the motor output enabled the
    ESCs twitch at neutral and the gyro sees several deg/s of fast,
    zero-mean vibration (measured 2026-10-24: 1.7 to 13 deg/s peak-to-peak
    standing still, 0.3 with the motors off), which rejects every
    calibration although the mean -- the bias -- is unaffected. Vibration
    averages out within a slice; being picked up or pushed does not, so the
    slice averages disagree.
    """
    samples = [float(s) for s in samples]
    if len(samples) < windows:
        return max(samples) - min(samples) if samples else 0.0
    size = len(samples) // windows
    means = [sum(samples[i * size:(i + 1) * size]) / size
             for i in range(windows)]
    return max(means) - min(means)


def normalise(angle):
    """Wrap an angle into [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi

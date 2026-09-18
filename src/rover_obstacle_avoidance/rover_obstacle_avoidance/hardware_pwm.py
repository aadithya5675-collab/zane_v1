"""Hardware PWM through the kernel's sysfs interface.

lgpio generates PWM in software. Its thread competes with everything else on
the Pi, so under load -- Cartographer, the LiDAR, the telemetry stream -- the
pulse width wanders by tens of microseconds. This ESC's deadband is about
+/-20 us, so that wander is enough to make the motors run unevenly. It is why
a single duty set by an otherwise idle calibration script felt smooth while
the same duty driven by the full stack did not.

The kernel's PWM controller generates these pulses in hardware instead, so the
width is exact regardless of what the CPU is doing.

A Pi exposes more than one PWM controller and only the one the overlay wires to
these pins can actually be configured; the others reject every write with
EINVAL. Which is which varies by board, so the chip is probed rather than
assumed.

This module deliberately does no ROS and no motor logic: it is a thin, testable
wrapper over the sysfs files, with the root directory injectable so the whole
protocol can be exercised against a temporary directory.
"""
import os
import time

DEFAULT_ROOT = '/sys/class/pwm'
NANOSECONDS = 1_000_000_000


class PwmUnavailable(RuntimeError):
    """Raised when sysfs PWM cannot be used; the caller should fall back."""


def _write(path, value):
    with open(path, 'w') as handle:
        handle.write(str(value))


def _read(path):
    with open(path) as handle:
        return handle.read().strip()


def channel_works(chip, channel, period_ns):
    """Can this channel actually be configured?

    A Pi exposes more than one PWM controller, and only the one the overlay
    wires to these pins accepts a period; the others reject every write with
    EINVAL because they have no pinmux. Which controller that is varies by
    board and overlay, so probe rather than hardcode a number.
    """
    path = os.path.join(chip, f'pwm{channel}')
    if not os.path.isdir(path):
        try:
            _write(os.path.join(chip, 'export'), channel)
        except OSError:
            return False
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not os.path.isdir(path):
            time.sleep(0.02)
    try:
        _write(os.path.join(path, 'period'), period_ns)
        return int(_read(os.path.join(path, 'period'))) == period_ns
    except (OSError, ValueError):
        return False


def find_chip(root=DEFAULT_ROOT, required_channels=2, frequency=50.0,
              preferred=None):
    """Return a pwmchip whose channels can actually be driven.

    ``preferred`` names a chip directory to try first, for a board where the
    probe would otherwise pick a working-but-wrong controller.
    """
    if not os.path.isdir(root):
        raise PwmUnavailable(f'{root} does not exist; no hardware PWM overlay')
    period_ns = int(round(NANOSECONDS / frequency))
    names = sorted(name for name in os.listdir(root) if name.startswith('pwmchip'))
    if preferred:
        names = ([preferred] + [n for n in names if n != preferred]
                 if preferred in names else names)
    problems = []
    for name in names:
        path = os.path.join(root, name)
        try:
            channels = int(_read(os.path.join(path, 'npwm')))
        except (OSError, ValueError) as exc:
            problems.append(f'{name}: {exc}')
            continue
        if channels < required_channels:
            problems.append(f'{name}: only {channels} channels')
            continue
        if not os.access(os.path.join(path, 'export'), os.W_OK):
            problems.append(f'{name}: export is not writable')
            continue
        if not all(channel_works(path, channel, period_ns)
                   for channel in range(required_channels)):
            problems.append(f'{name}: channels reject configuration (no pinmux)')
            continue
        return path
    raise PwmUnavailable('no usable pwmchip: ' + '; '.join(problems or ['none found']))


class PwmChannel:
    """One hardware PWM channel, driven as a percentage duty cycle."""

    def __init__(self, chip, channel, frequency=50.0, export_timeout=2.0):
        if frequency <= 0:
            raise ValueError('frequency must be positive')
        self.chip = chip
        self.channel = channel
        self.frequency = frequency
        self.period_ns = int(round(NANOSECONDS / frequency))
        self.path = os.path.join(chip, f'pwm{channel}')
        self._export(export_timeout)
        self._configure()
        self._duty_ns = None
        self._enabled = None

    def _export(self, timeout):
        if os.path.isdir(self.path):
            return
        try:
            _write(os.path.join(self.chip, 'export'), self.channel)
        except OSError as exc:
            raise PwmUnavailable(f'could not export channel {self.channel}: {exc}')
        # udev applies permissions asynchronously, so the directory and its
        # files may appear a moment after the write returns.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if os.path.isdir(self.path) and os.access(
                    os.path.join(self.path, 'period'), os.W_OK):
                return
            time.sleep(0.02)
        raise PwmUnavailable(
            f'channel {self.channel} did not become writable within {timeout}s')

    def _configure(self):
        try:
            # Order matters. A fresh channel has period 0, and writing enable or
            # duty_cycle before a period is rejected; an already-running channel
            # rejects a period smaller than its current duty. Clearing duty
            # first, when it is allowed, satisfies both.
            try:
                _write(os.path.join(self.path, 'duty_cycle'), 0)
            except OSError:
                pass
            _write(os.path.join(self.path, 'period'), self.period_ns)
            _write(os.path.join(self.path, 'enable'), 0)
        except OSError as exc:
            raise PwmUnavailable(f'could not configure channel {self.channel}: {exc}')

    def duty_ns_for(self, percent):
        fraction = max(0.0, min(float(percent), 100.0)) / 100.0
        return int(round(self.period_ns * fraction))

    def set_percent(self, percent):
        """Set the duty cycle. Zero disables output, so no pulses are sent."""
        duty_ns = self.duty_ns_for(percent)
        if duty_ns == self._duty_ns and self._enabled == bool(duty_ns):
            return False
        if duty_ns == 0:
            self._set_enabled(False)
            _write(os.path.join(self.path, 'duty_cycle'), 0)
        else:
            _write(os.path.join(self.path, 'duty_cycle'), duty_ns)
            self._set_enabled(True)
        self._duty_ns = duty_ns
        return True

    def _set_enabled(self, enabled):
        if self._enabled == enabled:
            return
        _write(os.path.join(self.path, 'enable'), 1 if enabled else 0)
        self._enabled = enabled

    def close(self):
        try:
            self._set_enabled(False)
            _write(os.path.join(self.path, 'duty_cycle'), 0)
        except OSError:
            pass


class HardwarePwm:
    """The pair of channels that drive the rover's two motor controllers."""

    def __init__(self, pins_to_channels, frequency=50.0, root=DEFAULT_ROOT,
                 preferred=None):
        chip = find_chip(root, required_channels=max(pins_to_channels.values()) + 1,
                         frequency=frequency, preferred=preferred)
        self.chip = chip
        self.channels = {
            pin: PwmChannel(chip, channel, frequency)
            for pin, channel in pins_to_channels.items()
        }

    def set_percent(self, pin, percent):
        channel = self.channels.get(pin)
        if channel is None:
            raise KeyError(f'no PWM channel configured for pin {pin}')
        return channel.set_percent(percent)

    def close(self):
        for channel in self.channels.values():
            channel.close()

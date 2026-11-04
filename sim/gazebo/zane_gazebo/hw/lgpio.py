"""lgpio, as far as rover_motor_driver uses it, wired to the simulated rover.

On the Pi, ``lgpio.tx_pwm`` puts a pulse train on a GPIO pin and the ESC
turns the pulse width into motor voltage. Here each pin is a file,
``/dev/shm/zane_sim/gpiochip<N>/gpio<pin>``, saying what the line is doing::

    pwm <frequency Hz> <duty %> <pid>      pulses
    low 0 0 <pid>                          held low: no pulses
    high 0 0 <pid>                         held high: no pulses

zane_gazebo's esc_sim reads it every 20 ms of simulated time -- once per
pulse, as the ESC does -- and drives the wheels in Gazebo. The gpiochip
directory exists only while esc_sim runs, so without it this fails to open
the chip exactly as lgpio does on a machine without one.

This module is on PYTHONPATH only inside the simulation (sim.launch.py puts
it there), so the motor driver imports it instead of the real lgpio without
a line of its code changing. Only the calls the driver makes exist, and they
fail the way lgpio's do, by raising ``lgpio.error``. Software PWM belongs to
the process that generates it, so each line names its owner; if that
process dies, the ESC stops seeing pulses, as it would on the rover.
"""
import os

ROOT = os.environ.get('ZANE_SIM_ROOT', '/dev/shm/zane_sim')

_chips = {}           # handle -> chip directory
_claimed = set()      # (handle, gpio)
_next_handle = [0]


class error(Exception):  # noqa: N801 -- lgpio's own name
    """What lgpio raises when a call fails."""


def gpiochip_open(gpiochip):
    """Open ``/dev/gpiochip<gpiochip>``; returns a handle."""
    path = os.path.join(ROOT, f'gpiochip{int(gpiochip)}')
    if not os.path.isdir(path):
        raise error("can't open gpiochip")
    handle = _next_handle[0]
    _next_handle[0] += 1
    _chips[handle] = path
    return handle


def gpiochip_close(handle):
    """Release the chip and every line claimed through it."""
    path = _chip(handle)
    for key in [k for k in _claimed if k[0] == handle]:
        _set_line(path, key[1], 'low', 0.0, 0.0)
        _claimed.discard(key)
    del _chips[handle]
    return 0


def gpio_claim_output(handle, gpio, level=0, lFlags=0):  # noqa: N803
    """Claim a line as an output at ``level``."""
    path = _chip(handle)
    _claimed.add((handle, int(gpio)))
    _set_line(path, gpio, 'high' if level else 'low', 0.0, 0.0)
    return 0


def gpio_write(handle, gpio, level):
    """Drive a claimed line high or low, stopping any PWM on it."""
    path = _claimed_line(handle, gpio)
    _set_line(path, gpio, 'high' if level else 'low', 0.0, 0.0)
    return 0


def tx_pwm(handle, gpio, pwm_frequency, pwm_duty_cycle, pulse_offset=0,
           pulse_cycles=0):
    """Start, change or stop (frequency or duty 0) PWM on a claimed line."""
    path = _claimed_line(handle, gpio)
    frequency = float(pwm_frequency)
    duty = float(pwm_duty_cycle)
    if not 0.0 <= duty <= 100.0:
        raise error('bad PWM dutycycle')
    if frequency != 0.0 and not 0.1 <= frequency <= 10000.0:
        raise error('bad PWM frequency')
    if frequency == 0.0 or duty == 0.0:
        _set_line(path, gpio, 'low', 0.0, 0.0)
    else:
        _set_line(path, gpio, 'pwm', frequency, duty)
    return 0


def _chip(handle):
    try:
        return _chips[handle]
    except KeyError:
        raise error('unknown handle') from None


def _claimed_line(handle, gpio):
    path = _chip(handle)
    if (handle, int(gpio)) not in _claimed:
        raise error('GPIO not allocated')
    return path


def _set_line(path, gpio, mode, frequency, duty):
    """Write the line's state in one step, so a reader never sees half."""
    line = os.path.join(path, f'gpio{int(gpio)}')
    temporary = f'{line}.{os.getpid()}'
    with open(temporary, 'w') as handle:
        handle.write(f'{mode} {frequency:.6g} {duty:.6g} {os.getpid()}\n')
    os.replace(temporary, line)

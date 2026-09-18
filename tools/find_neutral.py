#!/usr/bin/env python3
"""Measure what this ESC actually does, duty by duty. WHEELS OFF THE GROUND.

The rover's duty numbers were measured once on a bench. If the ESC's true
neutral has drifted even a tenth of a percent, the "stopped" duty sits just
inside the reverse band, and software PWM jitter -- lgpio times its pulses in
a userspace thread, so the width wanders by tens of microseconds on a
non-realtime kernel -- pushes it over the edge. The motors then buzz at a
standstill and creep backwards on a command of zero, which is exactly what
the rover was doing.

This sweeps a range of duties, holding each one long enough to see what the
wheels do, and prints what it is applying. You watch the wheels and note
three things per side:

  * the duty at which it stops completely and sits silent  -> neutral_duty
  * the lowest duty above that which turns forward cleanly -> min_forward_duty
  * the highest duty below that which turns back cleanly   -> min_reverse_duty

Put those in config/rover_params.yaml.

PUT THE ROVER ON A BOX FIRST, with both wheels clear of the ground. This
drives the motors. On the floor it will drive away from you.

  python3 find_neutral.py                 # sweep around neutral, both sides
  python3 find_neutral.py --from 7.2 --to 7.8 --step 0.05
  python3 find_neutral.py --channel left  # one side at a time
  python3 find_neutral.py --hold 7.5 --seconds 30   # watch one duty for jitter
"""
import argparse
import sys
import time

try:
    import lgpio
except ImportError:
    lgpio = None

#: GPIO pins, matching rover_motor_driver.
PINS = {'right': 12, 'left': 13}
FREQUENCY = 50.0


def open_chip():
    """Open the GPIO chip the RP1 exposes, falling back to chip 0."""
    if lgpio is None:
        print('lgpio is not installed; cannot drive the pins.', file=sys.stderr)
        raise SystemExit(1)
    for number in (4, 0):
        try:
            return lgpio.gpiochip_open(number)
        except Exception:
            continue
    print('could not open any gpiochip', file=sys.stderr)
    raise SystemExit(1)


def apply(handle, pins, duty):
    """Put ``duty`` on every pin in ``pins``."""
    for pin in pins:
        lgpio.tx_pwm(handle, pin, FREQUENCY, duty)


def stop(handle, neutral):
    """Return every channel to neutral and release nothing else."""
    for pin in PINS.values():
        try:
            lgpio.tx_pwm(handle, pin, FREQUENCY, neutral)
        except Exception:
            pass


def sweep(handle, pins, start, end, step, seconds, neutral):
    """Walk the duty range, pausing at each step for the wheels to be judged."""
    print()
    print(f'Sweeping {start:.2f}% to {end:.2f}% in steps of {step:.2f}, '
          f'{seconds:.1f}s each.')
    print('Watch the wheels. Note where they STOP, and where they first turn '
          'cleanly each way.')
    print('Ctrl-C at any point returns the channels to neutral.')
    print()
    duty = start
    # Counting steps rather than accumulating avoids the float drift that
    # would otherwise make the last step land slightly past the end.
    steps = int(round((end - start) / step)) + 1
    for index in range(steps):
        duty = start + index * step
        marker = '  <-- configured neutral' if abs(duty - neutral) < 1e-9 else ''
        print(f'  {duty:5.2f}% {marker}', flush=True)
        apply(handle, pins, duty)
        time.sleep(seconds)
    print()
    print('Sweep finished; returning to neutral.')


def hold(handle, pins, duty, seconds):
    """Sit on one duty, for judging standstill jitter."""
    print()
    print(f'Holding {duty:.2f}% for {seconds:.0f}s on '
          f'{", ".join(str(p) for p in pins)}.')
    print('Listen: a clean neutral is silent and still. Buzzing, twitching or '
          'slow creep means the pulse is wandering across the deadband.')
    time.sleep(1.0)
    apply(handle, pins, duty)
    time.sleep(seconds)


def main():
    """Drive the sweep or the hold, and always finish at neutral."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--channel', choices=('left', 'right', 'both'),
                        default='both')
    parser.add_argument('--from', dest='start', type=float, default=7.20)
    parser.add_argument('--to', dest='end', type=float, default=7.80)
    parser.add_argument('--step', type=float, default=0.05)
    parser.add_argument('--seconds', type=float, default=2.5,
                        help='how long to hold each step')
    parser.add_argument('--neutral', type=float, default=7.5,
                        help='the currently configured neutral, marked in the '
                             'output for reference')
    parser.add_argument('--hold', type=float, default=None,
                        help='hold this one duty instead of sweeping')
    args = parser.parse_args()

    if not 5.0 <= args.start <= 10.0 or not 5.0 <= args.end <= 10.0:
        print('Duties outside 5-10% are not sane for a 50 Hz RC ESC.',
              file=sys.stderr)
        return 1
    if args.step <= 0.0:
        print('step must be positive', file=sys.stderr)
        return 1

    pins = ([PINS[args.channel]] if args.channel != 'both'
            else list(PINS.values()))

    print('=' * 68)
    print(' WHEELS OFF THE GROUND. This drives the motors.')
    print(' If the rover is on the floor it will drive away from you.')
    print('=' * 68)
    try:
        input('Press Enter once the wheels are clear, or Ctrl-C to abort... ')
    except KeyboardInterrupt:
        print('\naborted')
        return 1

    handle = open_chip()
    try:
        # Start from neutral and give the ESC a moment to arm: this one was
        # observed needing a few seconds of steady neutral before it would
        # respond to anything at all.
        apply(handle, list(PINS.values()), args.neutral)
        print(f'Arming at {args.neutral:.2f}% for 4s...')
        time.sleep(4.0)

        if args.hold is not None:
            hold(handle, pins, args.hold, args.seconds)
        else:
            sweep(handle, pins, args.start, args.end, args.step,
                  args.seconds, args.neutral)
    except KeyboardInterrupt:
        print('\ninterrupted')
    finally:
        stop(handle, args.neutral)
        time.sleep(0.5)
        try:
            lgpio.gpiochip_close(handle)
        except Exception:
            pass
        print('Motors returned to neutral, GPIO released.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

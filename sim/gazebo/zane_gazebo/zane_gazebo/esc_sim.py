"""The rover's ESC: reads the motor driver's GPIO lines, drives Gazebo's wheels.

  rover_motor_driver --lgpio (hw/lgpio.py)--> /dev/shm/zane_sim/gpiochip4/gpio12,13
        --> this process, once per 20 ms pulse of simulated time
        --> /zane/esc/left|right (gz.msgs.Double, the motors' no-load speed)
        --> four JointControllers (force mode), one per gearmotor

GPIO 12 is the right channel and 13 the left, as wired on the rover
(rover_params.yaml: pwm_channel_right 0 = GPIO 12, pwm_channel_left 1 =
GPIO 13). Both motors of a side hang off one channel, so they get the same
voltage and each makes its own torque from its own wheel's speed.

This is the ESC and nothing else: no ROS. It creates the gpiochip on start,
so the motor driver can only open it once there is an ESC to drive.
"""
import argparse
import os
import signal
import sys
import threading

from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.double_pb2 import Double
from gz.transport13 import Node

from zane_gazebo.esc_model import Esc

ROOT = os.environ.get('ZANE_SIM_ROOT', '/dev/shm/zane_sim')
CHANNELS = {'right': 12, 'left': 13}
REFRESH = 0.5     # s: resend an unchanged target this often


def read_line(chip, gpio):
    """The pulse train on a line, ``(frequency, duty)``, or None for none."""
    path = os.path.join(chip, f'gpio{gpio}')
    try:
        with open(path) as handle:
            mode, frequency, duty, pid = handle.read().split()
    except (OSError, ValueError):
        return None
    if mode != 'pwm' or not _alive(int(pid)):
        return None
    return float(frequency), float(duty)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class EscSim:
    """Sample both lines once per pulse period and publish wheel targets."""

    def __init__(self, world, chip, calibration, period=0.020):
        self.chip = chip
        self.esc = Esc.from_yaml(calibration)
        self.period = period
        self.node = Node()
        self.publishers = {side: self.node.advertise(f'/zane/esc/{side}',
                                                      Double)
                           for side in CHANNELS}
        self._lock = threading.Lock()
        self._next = None
        self._sent = {side: (None, -1.0) for side in CHANNELS}
        self._seen = {side: 'none' for side in CHANNELS}
        if not self.node.subscribe(Clock, f'/world/{world}/clock',
                                   self._clock_cb):
            raise RuntimeError(f'cannot subscribe to /world/{world}/clock')

    def _clock_cb(self, msg):
        now = msg.sim.sec + msg.sim.nsec * 1e-9
        with self._lock:
            # Not yet the next pulse -- unless the clock went back (a reset).
            if (self._next is not None
                    and self._next - 2.0 * self.period <= now < self._next):
                return
            self._next = (int(now / self.period) + 1) * self.period
            for side, gpio in CHANNELS.items():
                self._update(side, read_line(self.chip, gpio), now)

    def _update(self, side, pulse, now):
        target = self.esc.target(pulse)
        last, sent_at = self._sent[side]
        if target != last or now - sent_at >= REFRESH or now < sent_at:
            self.publishers[side].publish(Double(data=target))
            self._sent[side] = (target, now)
        seen = 'none' if pulse is None else f'{pulse[1]:.3f}%'
        if seen != self._seen[side]:
            self._seen[side] = seen
            print(f'[esc] {side}: {seen} -> {self.esc.volts(pulse):+.2f} V '
                  f'(no-load {target:+.1f} rad/s)', flush=True)

    def stop(self):
        for side in CHANNELS:
            self.publishers[side].publish(Double(data=0.0))


def prepare_chip(chip):
    """Create the gpiochip and clear lines left by programs that are gone."""
    os.makedirs(chip, exist_ok=True)
    for name in os.listdir(chip):
        path = os.path.join(chip, name)
        try:
            with open(path) as handle:
                pid = int(handle.read().split()[3])
        except (OSError, ValueError, IndexError):
            pid = None
        if pid is None or not _alive(pid):
            try:
                os.remove(path)
            except OSError:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--world', default='marker_course')
    parser.add_argument('--gpiochip', type=int, default=4,
                        help='the Pi 5 drives its header from gpiochip4 (RP1)')
    parser.add_argument('--calibration', required=True,
                        help='config/esc_calibration.yaml')
    args, _ = parser.parse_known_args(argv)
    chip = os.path.join(ROOT, f'gpiochip{args.gpiochip}')
    prepare_chip(chip)
    sim = EscSim(args.world, chip, args.calibration)
    print(f'[esc] powered: {chip} (right GPIO 12, left GPIO 13), world '
          f'{args.world}', flush=True)
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: done.set())
    done.wait()
    sim.stop()
    return 0


if __name__ == '__main__':
    sys.exit(main())

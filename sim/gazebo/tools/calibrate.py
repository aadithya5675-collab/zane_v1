#!/usr/bin/env python3
"""Fit the simulated ESC and tyres to what the rover did on the floor.

    source ~/zane_sim/tools/env.sh
    python3 ~/zane_sim/tools/calibrate.py --measure      # compare only
    python3 ~/zane_sim/tools/calibrate.py --write <esc_calibration.yaml>

Everything is driven the way the rover drives itself: a Twist goes through
the rover's own DutyProfile (motor_duty.py, with rover_params.yaml's
settings) to two duties, the duties through the same Esc model esc_sim uses
to wheel targets, and Gazebo's ground truth says what the rover did. The
world is worlds/flat_floor.sdf (the rover alone, no sensors), run headless
as fast as the machine allows; the rover stops and settles between tests.

What the floor measured, and what is fitted to it:

* Straight runs timed with the LiDAR (2026-10-24, rover_params.yaml
  forward_/reverse_speeds and duties). Each duty's ESC voltage is moved
  until the simulated rover drives that speed.
* Turning on the spot, drive 11's turn table: rate ~ (cmd - 0.27) * 1.6 rad/s
  for a commanded rate cmd (0.22 crawled at 2-4 deg/s, 0.6 turned 30 deg/s).
  The tyre's sideways friction sets where turning starts; how much it slips
  along its rolling direction under load (Gazebo's WheelSlip: slip =
  compliance * F/N of the rolling speed) how steeply the rate rises after.
  A rigid tyre, which cannot slip, turns 2.2-2.6 times too fast. An older pivot table (0.07 / 0.4
  / 0.8 rad/s at 0.33 / 0.6 / 0.9 m/s a side) is shown for comparison.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_models  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from gz.msgs10.clock_pb2 import Clock  # noqa: E402
from gz.msgs10.double_pb2 import Double  # noqa: E402
from gz.msgs10.odometry_pb2 import Odometry  # noqa: E402
from gz.transport13 import Node  # noqa: E402
from rover_obstacle_avoidance.motor_duty import DutyProfile  # noqa: E402
from zane_gazebo.esc_model import (MOTOR, WHEEL_RADIUS, Esc,  # noqa: E402
                                   straight_volts)

WORLD = 'flat_floor'
FORWARD = [(7.81, 0.07), (7.85, 0.25), (7.90, 0.40), (8.00, 0.55)]
REVERSE = [(7.18, 0.29), (7.15, 0.54), (7.10, 0.62)]
TURNS = [0.30, 0.38, 0.45, 0.60, 0.80]          # commanded rad/s
#: The older pivot table: each side driven at (m/s, through the speed
#: curves), measured rad/s. Shown, not fitted.
SIDES = [(0.33, 0.07), (0.60, 0.40), (0.90, 0.80)]


def turn_table(cmd):
    """Drive 11's measured turn rate for a commanded rate (rad/s)."""
    return max(0.0, (cmd - 0.27) * 1.6)


def duty_profile():
    share = get_package_share_directory('rover_obstacle_avoidance')
    with open(os.path.join(share, 'config', 'rover_params.yaml')) as handle:
        p = yaml.safe_load(handle)['/**']['ros__parameters']
    return DutyProfile(
        neutral=p['neutral_duty'], min_forward=p['min_forward_duty'],
        max_forward=p['max_forward_duty'], min_reverse=p['min_reverse_duty'],
        max_reverse=p['max_reverse_duty'], left_trim=p['left_trim'],
        right_trim=p['right_trim'], allow_reverse=p['allow_reverse'],
        max_linear=p['max_linear'], max_reverse_linear=p['max_reverse_linear'],
        max_angular=p['max_angular'], turn_mix=p['turn_mix'],
        wheel_model=p['wheel_model'], track_effective=p['track_effective'],
        forward_curve=list(zip(p['forward_speeds'], p['forward_duties'])),
        reverse_curve=list(zip(p['reverse_speeds'], p['reverse_duties'])),
        stop_fraction=p['wheel_stop_fraction'],
        turn_breakaway=p['turn_breakaway'], breakaway_ramp=p['breakaway_ramp'])


class Sim:
    """A headless Gazebo with the rover on a flat floor."""

    def __init__(self, tyre, rate=20000):
        share = get_package_share_directory('zane_gazebo')
        self.tmp = tempfile.mkdtemp(prefix='zane_calib_')
        model = os.path.join(self.tmp, 'zane_rover')
        os.makedirs(model)
        os.symlink(os.path.join(share, 'models', 'zane_rover', 'meshes'),
                   os.path.join(model, 'meshes'))
        shutil.copy(os.path.join(share, 'models', 'zane_rover', 'model.config'),
                    model)
        with open(os.path.join(model, 'model.sdf'), 'w') as out:
            out.write(gen_models.rover_sdf(tyre))
        env = dict(os.environ)
        env['GZ_SIM_RESOURCE_PATH'] = os.pathsep.join(
            [self.tmp, os.path.join(share, 'models')])
        self.proc = subprocess.Popen(
            ['gz', 'sim', '-s', '-r', '-z', str(rate), '-v', '1',
             os.path.join(share, 'worlds', f'{WORLD}.sdf')],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.node = Node()
        self.pub = {side: self.node.advertise(f'/zane/esc/{side}', Double)
                    for side in ('left', 'right')}
        self.lock = threading.Lock()
        self.t = 0.0
        self.odom = []
        self.node.subscribe(Clock, f'/world/{WORLD}/clock', self._clock)
        self.node.subscribe(Odometry, '/zane/ground_truth', self._odom)
        deadline = time.monotonic() + 60.0
        while self.t < 0.5:
            if time.monotonic() > deadline:
                raise RuntimeError('Gazebo did not start')
            time.sleep(0.1)

    def _clock(self, msg):
        with self.lock:
            self.t = msg.sim.sec + msg.sim.nsec * 1e-9

    def _odom(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.odom.append((t, msg.pose.position.x, msg.pose.position.y,
                              yaw))

    def wait(self, duration):
        with self.lock:
            end = self.t + duration
        while True:
            with self.lock:
                if self.t >= end:
                    return
            time.sleep(0.005)

    def drive(self, left, right):
        self.pub['left'].publish(Double(data=left))
        self.pub['right'].publish(Double(data=right))

    def stop(self):
        # Not a world reset: after one, Gazebo 8's JointControllers no
        # longer drive their joints. The floor is 40 m across; tests just
        # carry on from wherever the last one left the rover.
        self.drive(0.0, 0.0)
        self.wait(1.0)
        with self.lock:
            self.odom = []

    def run(self, left, right, settle, measure):
        """Hold wheel targets; (speed along the heading, yaw rate) averaged
        over the last ``measure`` seconds, from the ground-truth pose."""
        self.stop()
        self.drive(left, right)
        self.wait(settle)
        with self.lock:
            start = self.t
        self.wait(measure)
        with self.lock:
            window = [o for o in self.odom if o[0] >= start]
        self.drive(0.0, 0.0)
        if len(window) < 2:
            return float('nan'), float('nan')
        (t0, x0, y0, a0), (t1, x1, y1, _) = window[0], window[-1]
        turned = sum(math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
                     for a, b in zip(window, window[1:]))
        heading = a0 + turned / 2.0
        along = (x1 - x0) * math.cos(heading) + (y1 - y0) * math.sin(heading)
        return along / (t1 - t0), turned / (t1 - t0)

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


def straight(sim, esc, duty, direction):
    target = esc.target((50.0, duty))
    speed, _ = sim.run(target, target, 2.5, 1.5)
    return direction * speed


def pivot(sim, esc, profile, cmd):
    left, right = profile.duties(0.0, cmd)
    rate = sim.run(esc.target((50.0, left)), esc.target((50.0, right)),
                   2.5, 2.0)[1]
    return rate, (left, right)


def measure(sim, esc, profile, show=True, straights=True):
    rows = []
    for duty, floor in (FORWARD if straights else []):
        rows.append(('forward', duty, floor, straight(sim, esc, duty, 1)))
    for duty, floor in (REVERSE if straights else []):
        rows.append(('reverse', duty, floor, straight(sim, esc, duty, -1)))
    turns = []
    for cmd in TURNS:
        rate, duties = pivot(sim, esc, profile, cmd)
        turns.append((cmd, turn_table(cmd), rate, duties))
    sides = []
    for side, floor in SIDES:
        left = profile.duty_for_speed(-side, profile.left_trim)
        right = profile.duty_for_speed(side, profile.right_trim)
        rate = sim.run(esc.target((50.0, left)), esc.target((50.0, right)),
                       2.5, 2.0)[1]
        sides.append((side, floor, rate, (left, right)))
    if show:
        print('  straight   duty   floor m/s   sim m/s')
        for kind, duty, floor, got in rows:
            print(f'  {kind:8s} {duty:6.2f}   {floor:8.3f}   {got:8.3f}')
        print('  turn cmd   duties (L, R)    floor rad/s   sim rad/s')
        for cmd, floor, got, (l, r) in turns:
            print(f'  {cmd:8.2f}   {l:5.2f} {r:5.2f}     {floor:8.3f}   '
                  f'{got:8.3f}')
        print('  side m/s   duties (L, R)    old table     sim rad/s')
        for side, floor, got, (l, r) in sides:
            print(f'  {side:8.2f}   {l:5.2f} {r:5.2f}     {floor:8.3f}   '
                  f'{got:8.3f}')
    return rows, turns, sides


def fit_straight(tyre, calibration, profile, rounds=3):
    """Move each measured duty's voltage until the sim drives that speed."""
    for k in range(rounds):
        esc = Esc(calibration['forward'], calibration['reverse'])
        sim = Sim(tyre)
        try:
            worst = 0.0
            for curve, points, direction in (
                    ('forward', FORWARD, 1), ('reverse', REVERSE, -1)):
                for duty, floor in points:
                    got = straight(sim, esc, duty, direction)
                    error = floor - got
                    worst = max(worst, abs(error))
                    pairs = calibration[curve]
                    index = [round(d, 3) for d, _ in pairs].index(round(duty, 3))
                    volts = pairs[index][1] + MOTOR['ke'] * error / WHEEL_RADIUS
                    pairs[index] = [duty, round(max(volts, 0.0), 4)]
        finally:
            sim.close()
        print(f'  straight round {k + 1}: worst speed error {worst:.3f} m/s')
        if worst < 0.006:
            break
    return calibration


def turn_error(tyre, calibration, profile):
    esc = Esc(calibration['forward'], calibration['reverse'])
    sim = Sim(tyre)
    try:
        turns = [(cmd, turn_table(cmd), pivot(sim, esc, profile, cmd)[0])
                 for cmd in TURNS]
    finally:
        sim.close()
    return sum((got - floor) ** 2 for _, floor, got in turns), turns


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--measure', action='store_true',
                        help='compare the current calibration; change nothing')
    parser.add_argument('--calibration', default=os.path.join(
        get_package_share_directory('zane_gazebo'), 'config',
        'esc_calibration.yaml'))
    parser.add_argument('--write', help='where to write the fitted file')
    parser.add_argument('--mu', type=float, nargs='*',
                        help='sideways friction values to try')
    parser.add_argument('--slip', type=float, nargs='*',
                        help='longitudinal slip compliance values to try')
    parser.add_argument('--turns-only', action='store_true',
                        help='with --measure: only the turn table')
    args = parser.parse_args()

    with open(args.calibration) as handle:
        calibration = yaml.safe_load(handle)
    profile = duty_profile()
    tyre = dict(calibration['tyre'])

    if args.mu:
        tyre['mu_lateral'] = args.mu[0]
    if args.slip:
        tyre['slip_longitudinal'] = args.slip[0]

    if args.measure:
        print(f'tyre: {tyre}')
        sim = Sim(tyre)
        try:
            measure(sim, Esc(calibration['forward'], calibration['reverse']),
                    profile, straights=not args.turns_only)
        finally:
            sim.close()
        return 0

    # The straight runs barely load the tyres, so the ESC is fitted once,
    # from back-EMF plus gearbox friction, and checked again at the end.
    for curve, points in (('forward', FORWARD), ('reverse', REVERSE)):
        calibration[curve] = [calibration[curve][0]] + [
            [d, round(straight_volts(v), 4)] for d, v in points]
    calibration = fit_straight(tyre, calibration, profile)

    best = None
    for slip in (args.slip or [tyre.get('slip_longitudinal', 0.0)]):
        for mu in (args.mu or [tyre['mu_lateral']]):
            trial = dict(tyre, mu_lateral=mu, slip_longitudinal=slip)
            error, turns = turn_error(trial, calibration, profile)
            print(f'mu {mu:.3f} slip {slip:.3f}: '
                  + ', '.join(f'{c:.2f}->{g:.3f} ({f:.3f})'
                              for c, f, g in turns)
                  + f'; squared error {error:.4f}', flush=True)
            if best is None or error < best[0]:
                best = (error, trial)
    tyre = best[1]
    calibration = fit_straight(tyre, calibration, profile)
    calibration['tyre'] = {k: float(v) for k, v in tyre.items()}

    sim = Sim(tyre)
    try:
        rows, turns, sides = measure(sim, Esc(calibration['forward'],
                                              calibration['reverse']), profile)
    finally:
        sim.close()
    calibration['fit'] = {
        'date': time.strftime('%Y-%m-%d'),
        'straight': [[kind, duty, floor, round(got, 3)]
                     for kind, duty, floor, got in rows],
        'turn': [[cmd, round(floor, 3), round(got, 3)]
                 for cmd, floor, got, _ in turns],
        'pivot_by_side_speed': [[side, floor, round(got, 3)]
                                for side, floor, got, _ in sides],
    }
    if args.write:
        write_calibration(args.write, args.calibration, calibration)
        print(f'wrote {args.write}')
    return 0


def write_calibration(path, template, calibration):
    """Write the fit, keeping the comment above each section of
    ``template`` (the file it started from)."""
    comments, block = {}, []
    with open(template) as handle:
        for line in handle.read().splitlines():
            if line.startswith('#'):
                block.append(line)
            elif line[:1].isalpha() and ':' in line:
                comments[line.split(':')[0]] = block
                block = []
    with open(path, 'w') as out:
        for key in ('forward', 'reverse', 'battery', 'tyre', 'fit'):
            out.writelines(line + '\n' for line in comments.get(key, []))
            yaml.safe_dump({key: calibration[key]}, out, sort_keys=False,
                           default_flow_style=False if key == 'tyre' else None)


if __name__ == '__main__':
    sys.exit(main())

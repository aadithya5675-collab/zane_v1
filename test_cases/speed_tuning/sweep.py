"""How fast can the rover cross the obstacle zone without hitting anything?

WHY THIS MATTERS MORE THAN IT LOOKS. Both construction scores are

    berm volume / (run minutes x robot mass)      and
    berm volume / (run minutes x watt-hours)

so time sits in the denominator of everything that scores. Meanwhile the
penalty for touching a rock or crossing a crater is 30 points, one-off for
Travel Automation and capped at 90 for Full Autonomy, and the run is 10
minutes in the prelims.

The planner was tuned for a very different objective: never touch anything,
at any cost in time. 0.12 m/s, a 6 cm margin, stop and settle and re-plan at
every obstacle. That was right for a rover being proved out on a floor with
people around it. It is the wrong trade for a scored 10 minute run, where
crawling costs more than the occasional graze.

This sweep measures what each setting actually buys: seconds to cross a 9 m
arena against collisions and near misses. It does not choose -- the operator
does -- but it replaces guessing with numbers.

Run:  python3 test_cases/speed_tuning/sweep.py
      python3 test_cases/speed_tuning/sweep.py --quick
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'rover_obstacle_avoidance'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'rover_obstacle_avoidance', 'test'))

from rover_obstacle_avoidance.local_planner import LocalPlanner, PlannerConfig  # noqa: E402
from sim_world import box_obstacle, cast_scan, scan_to_body_points  # noqa: E402
from sim_world import body_collides  # noqa: E402
from rover_obstacle_avoidance.rover_geometry import normalise_angle  # noqa: E402

#: The arena is 9 m x 5 m. The rover must cross the obstacle zone from the
#: starting zone into the excavation zone; this models that crossing.
ARENA_LENGTH = 9.0
ARENA_WIDTH = 5.0
GOAL_X = 7.5


def obstacle_zone(seed, boulders=4, craters=3):
    """A slalom of boulders and craters, as the judges describe building it.

    Craters are modelled as obstacles because that is what they are to a
    planner fed by the crater detector: ground the body may not occupy.
    Boulders are 30-40 cm across, craters 40-50 cm, per the rules.
    """
    rng = np.random.default_rng(seed)
    walls = [(0.0, -ARENA_WIDTH / 2, ARENA_LENGTH, -ARENA_WIDTH / 2),
             (0.0, ARENA_WIDTH / 2, ARENA_LENGTH, ARENA_WIDTH / 2),
             (ARENA_LENGTH, -ARENA_WIDTH / 2, ARENA_LENGTH, ARENA_WIDTH / 2),
             (0.0, -ARENA_WIDTH / 2, 0.0, ARENA_WIDTH / 2)]
    field = []
    for _ in range(boulders):
        cx = float(rng.uniform(2.0, 6.5))
        cy = float(rng.uniform(-1.8, 1.8))
        half = float(rng.uniform(0.15, 0.20))
        field += box_obstacle(cx, cy, half, half)
    for _ in range(craters):
        cx = float(rng.uniform(2.0, 6.5))
        cy = float(rng.uniform(-1.8, 1.8))
        half = float(rng.uniform(0.20, 0.25))
        field += box_obstacle(cx, cy, half, half)
    return walls + field


def traverse(config, seed, steps=3000, dt=0.1, noise=0.01):
    """Drive one crossing and report how it went."""
    planner = LocalPlanner(config)
    room = obstacle_zone(seed)
    pose = (0.6, 0.0, 0.0)
    yaw = 0.0
    collided = False
    elapsed = 0.0
    closest = float('inf')

    for _ in range(steps):
        ranges, angle_min, increment = cast_scan(
            pose, room, beams=720, max_range=8.0, noise=noise,
            rng=np.random.default_rng(seed))
        points = scan_to_body_points(ranges, angle_min, increment, 8.0)
        decision = planner.plan(points, dt=dt, yaw=yaw)

        x, y, theta = pose
        v, w = decision.linear, decision.angular
        if abs(w) < 1e-9:
            x += v * math.cos(theta) * dt
            y += v * math.sin(theta) * dt
        else:
            next_theta = theta + w * dt
            radius = v / w
            x += radius * (math.sin(next_theta) - math.sin(theta))
            y -= radius * (math.cos(next_theta) - math.cos(theta))
            theta = next_theta
        pose = (x, y, normalise_angle(theta))
        yaw = pose[2]
        elapsed += dt

        if len(points):
            closest = min(closest, float(np.min(np.hypot(points[:, 0],
                                                         points[:, 1]))))
        if body_collides(pose, room):
            collided = True
            break
        if x >= GOAL_X:
            return {'time': elapsed, 'collided': False, 'reached': True,
                    'closest': closest}
    return {'time': elapsed, 'collided': collided, 'reached': False,
            'closest': closest}


def evaluate(config, seeds):
    """Average one configuration over several obstacle fields."""
    times, reached, collisions, closest = [], 0, 0, []
    for seed in seeds:
        result = traverse(config, seed)
        if result['reached']:
            reached += 1
            times.append(result['time'])
        if result['collided']:
            collisions += 1
        closest.append(result['closest'])
    return {
        'reached': reached, 'of': len(seeds), 'collisions': collisions,
        'mean_time': sum(times) / len(times) if times else float('inf'),
        'closest': min(closest) if closest else float('inf'),
    }


def main():
    """Sweep the speed-related settings and print what each one costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true',
                        help='3 obstacle fields instead of 6')
    args = parser.parse_args()
    seeds = list(range(3)) if args.quick else list(range(6))

    print(f'Crossing {GOAL_X:.1f} m of a {ARENA_LENGTH:.0f}x{ARENA_WIDTH:.0f} m '
          f'obstacle zone, {len(seeds)} random fields each.')
    print('A 10 minute prelim run needs several of these plus excavation.')
    print()

    baseline = PlannerConfig()
    print(f'  BASELINE as shipped: forward {baseline.forward_speed} m/s, '
          f'stop {baseline.stop_distance} m, settle {baseline.settle_time} s')
    print()
    header = ('  fwd   man   stop  clear settle commit | crossed  mean time  '
              'collisions  closest')
    print(header)
    print('  ' + '-' * (len(header) - 2))

    candidates = [
        # forward, maneuver, stop, clear, settle, commit, label
        (0.12, 0.10, 0.45, 0.90, 0.35, 1.2),      # as shipped
        (0.20, 0.16, 0.50, 1.00, 0.30, 1.0),
        (0.25, 0.20, 0.55, 1.10, 0.25, 1.0),
        (0.30, 0.22, 0.60, 1.20, 0.20, 0.9),
        (0.35, 0.25, 0.70, 1.40, 0.15, 0.8),
        (0.40, 0.28, 0.80, 1.60, 0.15, 0.8),
        (0.50, 0.32, 0.95, 1.90, 0.10, 0.7),
    ]
    for fwd, man, stop, clear, settle, commit in candidates:
        config = PlannerConfig(
            forward_speed=fwd, maneuver_speed=man, stop_distance=stop,
            clear_distance=clear, settle_time=settle, commit_time=commit,
            # Faster driving needs a longer look: the horizon must still
            # cover more than the stopping distance or the sweep reports
            # clear ground it cannot actually stop within.
            horizon=max(3.0, (stop + clear) / max(fwd, 0.05)))
        result = evaluate(config, seeds)
        time_text = (f'{result["mean_time"]:7.1f}s'
                     if math.isfinite(result['mean_time']) else '      --')
        print(f'  {fwd:.2f}  {man:.2f}  {stop:.2f}  {clear:.2f}  '
              f'{settle:.2f}  {commit:.2f} | {result["reached"]:2d}/'
              f'{result["of"]:<4d} {time_text}  {result["collisions"]:8d}    '
              f'{result["closest"]:.2f} m')

    print()
    print('  Read it as: how many seconds of a 600 s run each crossing eats.')
    print('  A full cycle is out and back, so double the crossing time, then')
    print('  add excavation and dumping.')


if __name__ == '__main__':
    main()

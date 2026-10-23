#!/usr/bin/env python3
"""Measure IMU-turn accuracy and duration in open space.

Same lagged plant as benchmark_nav.py (one cycle of latency, first-order lag
``tau``). Asks the production turn controller for a turn of each size and
reports where the body actually came to rest. Unverified on hardware: the
real lag is a guess until it is measured on the floor.

    python tools/turn_bench.py [--tau 0.15] [--set turn_profile=true ...]
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_nav as bench  # noqa: E402
from rover_obstacle_avoidance.local_planner import (  # noqa: E402
    TURN, LocalPlanner, PlannerConfig)
from rover_obstacle_avoidance.rover_geometry import normalise_angle  # noqa: E402

import numpy as np  # noqa: E402


def turn(cfg, angle, tau, dt=0.1, coast=1.0):
    planner = LocalPlanner(cfg)
    points = np.empty((0, 2))
    yaw = 0.0
    w_act = 0.0
    pending = 0.0
    planner.plan(points, dt=dt, yaw=yaw, executed=False)
    planner._begin_turn(angle, 'bench')
    clock = 0.0
    finished = None
    while clock < 15.0:
        d = planner.plan(points, dt=dt, yaw=yaw)
        if finished is None and planner.state != TURN:
            finished = clock
        cmd, pending = pending, (d.angular if planner.state == TURN
                                 or d.action.startswith('TURN') else 0.0)
        if finished is not None:
            pending = 0.0
        w_act += dt / (tau + dt) * (cmd - w_act)
        yaw = normalise_angle(yaw + w_act * dt)
        clock += dt
        if finished is not None and clock > finished + coast:
            break
    return finished, math.degrees(normalise_angle(yaw - angle))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=float, default=0.15)
    ap.add_argument('--set', action='append', default=[])
    args = ap.parse_args()
    overrides = {}
    for item in args.set:
        k, v = item.split('=', 1)
        overrides[k] = bench._parse_value(v)
    cfg = PlannerConfig(**overrides)
    worst, total = 0.0, 0.0
    for deg in (15, 30, 45, 90, 135, 180):
        t, err = turn(cfg, math.radians(deg), args.tau)
        worst = max(worst, abs(err))
        total += t
        print(f'{deg:4d} deg: done in {t:4.1f}s, rests {err:+5.1f} deg off')
    print(f'worst error {worst:.1f} deg, total time {total:.1f}s')


if __name__ == '__main__':
    main()

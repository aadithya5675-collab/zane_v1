#!/usr/bin/env python3
"""Print every state change in one benchmark scenario.

    python tools/trace_scenario.py corner_start [--secs 40] [--set k=v ...]
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_nav as bench  # noqa: E402
from rover_obstacle_avoidance.local_planner import LocalPlanner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenario')
    ap.add_argument('--secs', type=float, default=40.0)
    ap.add_argument('--set', action='append', default=[])
    args = ap.parse_args()
    planner = {}
    for item in args.set:
        k, v = item.split('=', 1)
        planner[k] = bench._parse_value(v)
    log = []
    original = LocalPlanner.plan

    def plan(self, points, dt=0.1, executed=True, yaw=None):
        decision = original(self, points, dt, executed, yaw)
        log.append((self._clock, decision, yaw))
        return decision

    LocalPlanner.plan = plan
    name, segs, start, goal, _ = [s for s in bench.scenarios()
                                  if s[0] == args.scenario][0]
    result = bench.run_one(name, segs, start, goal, args.secs,
                           dict(planner=planner))
    previous = None
    for clock, d, yaw in log:
        key = (d.state, d.action)
        if key != previous:
            print(f'{clock:5.1f} yaw={math.degrees(yaw):+5.0f} '
                  f'{d.state:8s} {d.action:14s} {d.reason[:110]}')
        previous = key
    print(result)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Time the planner on real recorded scans, on the machine that has to run it."""
import json
import math
import statistics
import sys
import time

sys.path.insert(0, "/home/zane/zane_v1/src/rover_obstacle_avoidance")

from rover_obstacle_avoidance.local_planner import LocalPlanner, PlannerConfig
from rover_obstacle_avoidance.scan_geometry import prepare_scan

frames = json.load(open(sys.argv[1] if len(sys.argv) > 1
                        else "/tmp/scan_sens.json"))
planner = LocalPlanner(PlannerConfig())

prep_times, plan_times, counts = [], [], []
for frame in frames:
    ranges = [float("inf") if r is None else r for r in frame["ranges"]]
    t0 = time.perf_counter()
    points = prepare_scan(ranges, frame["angle_min"], frame["angle_increment"],
                          frame["range_min"], frame["range_max"],
                          planner.footprint, yaw_offset=math.pi, max_range=5.0)
    t1 = time.perf_counter()
    planner.plan(points, dt=0.1)
    t2 = time.perf_counter()
    prep_times.append((t1 - t0) * 1000)
    plan_times.append((t2 - t1) * 1000)
    counts.append(len(points))

def report(name, values):
    print("%-10s mean %6.2f ms  median %6.2f ms  max %6.2f ms"
          % (name, statistics.mean(values), statistics.median(values),
             max(values)))

print("frames %d, points/frame mean %.0f max %d"
      % (len(frames), statistics.mean(counts), max(counts)))
report("prepare", prep_times)
report("plan", plan_times)
total = [a + b for a, b in zip(prep_times, plan_times)]
report("total", total)
print("budget at 10 Hz = 100 ms; worst frame uses %.1f%% of it"
      % (max(total) / 100.0 * 100))

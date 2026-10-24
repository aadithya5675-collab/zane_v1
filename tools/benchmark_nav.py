#!/usr/bin/env python3
"""Laptop benchmark for the reactive navigation stack.

Drives the PRODUCTION scan pipeline (prepare_scan) and LocalPlanner through
scripted obstacle sets in the 2-D ray-cast room from test/sim_world.py, and
reports what the rover did: time to reach the goal line, re-plans, total
rotation, near-misses, collisions, time per state and CPU per scan.

The plant is not ideal on purpose. Commands reach the wheels one cycle late
and through a first-order lag (``tau``), the gyro has a little noise, and a
third of beams are dropped the way the RPLIDAR drops them. Without that a
turn controller cannot overshoot and settle-time changes look free. It is
still a simulator: everything it says is unverified on hardware.

Usage:
    python tools/benchmark_nav.py                 # table to stdout
    python tools/benchmark_nav.py --json out.json
    python tools/benchmark_nav.py --set settle_mode=fixed --set blend_turns=false
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), 'src', 'rover_obstacle_avoidance')
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, 'test'))

from rover_obstacle_avoidance.local_planner import (  # noqa: E402
    LocalPlanner, PlannerConfig)
from rover_obstacle_avoidance.rover_geometry import (  # noqa: E402
    Footprint, normalise_angle)

_TRUE_BODY = Footprint(0.55, 0.50, margin=0.0, front_extra=0.045)
from rover_obstacle_avoidance.scan_geometry import (  # noqa: E402
    ScanFilter, prepare_scan)
import sim_world as sw  # noqa: E402

NEAR_MISS = 0.05     # m of true clearance below which a pass counts as close


def _room(length=12.0, half=2.0):
    return sw.rectangle_room(-1.0, -half, length, half)


def scenarios():
    """Each: (name, segments, start pose, goal x, time limit s)."""
    out = []
    out.append(('single_box', _room() + sw.box_obstacle(2.0, 0.0, 0.25, 0.4),
                (0.0, 0.0, 0.0), 4.0, 90.0))
    out.append(('offset_box', _room() + sw.box_obstacle(2.0, 0.25, 0.25, 0.3),
                (0.0, 0.0, 0.0), 4.0, 90.0))
    out.append(('slalom', _room() + sw.box_obstacle(1.8, 0.5, 0.2, 0.6)
                + sw.box_obstacle(3.6, -0.5, 0.2, 0.6)
                + sw.box_obstacle(5.4, 0.5, 0.2, 0.6), (0.0, 0.0, 0.0), 6.5,
                150.0))
    out.append(('doorway', _room() + [(2.0, -2.0, 2.0, -0.45),
                                      (2.0, 0.45, 2.0, 2.0)],
                (0.0, 0.3, 0.0), 3.5, 90.0))
    out.append(('wall_left_gap', _room() + [(2.0, -2.0, 2.0, 1.0)],
                (0.0, 0.0, 0.0), 3.5, 120.0))
    # Wedged in a corner facing a wall; the way on is up and round its end.
    out.append(('corner_start', _room() + [(0.9, -2.0, 0.9, 0.6)],
                (0.35, -1.55, -0.6), 2.5, 120.0))
    rng = np.random.default_rng(7)
    for seed in range(4):
        segs = _room()
        for _ in range(7):
            cx = rng.uniform(1.2, 7.0)
            cy = rng.uniform(-1.4, 1.4)
            segs += sw.box_obstacle(cx, cy, rng.uniform(0.1, 0.25),
                                    rng.uniform(0.1, 0.25))
        out.append((f'clutter_{seed}', segs, (0.0, 0.0, 0.0), 8.0, 180.0))
    return out


def true_clearance(pose, segments):
    """Smallest distance from the real body (bucket included) to any wall."""
    fp = _TRUE_BODY
    best = float('inf')
    for x1, y1, x2, y2 in segments:
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.02))
        t = np.linspace(0.0, 1.0, n)
        pts = np.column_stack((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
        best = min(best, float(fp.clearances(pts, pose).min()))
    return best


def run_one(name, segments, start, goal_x, limit, overrides, dt=0.1,
            tau=0.15, seed=0):
    cfg = PlannerConfig(**overrides.get('planner', {}))
    planner = LocalPlanner(cfg)
    node = overrides.get('node', {})
    scan_filter = (ScanFilter(**node.get('temporal', {}))
                   if node.get('temporal') is not None else None)
    rng = np.random.default_rng(seed)
    pose = start
    v_act = w_act = 0.0
    pending = (0.0, 0.0)
    stats = dict(scenario=name, reached=False, time=limit, collided=False,
                 replans=0, rotation=0.0, near_miss=0, min_clear=float('inf'),
                 halt=0.0, turn=0.0, trapped=0.0, maneuver=0.0, cruise=0.0,
                 cpu_ms=[], stops=0, reverse_s=0.0)
    last_stop = False
    clock = 0.0
    while clock < limit:
        ranges, amin, inc = sw.cast_scan(pose, segments, beams=720,
                                         max_range=8.0, noise=0.01, rng=rng)
        drop = rng.random(ranges.size) < 0.33
        ranges = np.where(drop, np.inf, ranges)
        for _ in range(overrides.get('phantoms', 0)):
            # A glint: two adjacent beams returning a short range that is not
            # there, gone next scan. Despeckle keeps it (it has a neighbour).
            beam = int(rng.integers(0, ranges.size - 1))
            r = rng.uniform(1.05, 3.0)
            ranges[beam] = min(ranges[beam], r)
            ranges[beam + 1] = min(ranges[beam + 1], r + 0.01)
        t0 = time.perf_counter()
        points = prepare_scan(ranges, amin, inc, 0.15, 12.0,
                              planner.footprint, yaw_offset=0.0,
                              max_range=cfg.max_consider_range,
                              despeckle_radius=node.get('despeckle_radius',
                                                        0.12),
                              protect_within=1.0,
                              despeckle_method=node.get('despeckle_method',
                                                        'grid'),
                              scan_filter=scan_filter,
                              rotation=w_act * dt)
        yaw_meas = normalise_angle(pose[2] + rng.normal(0.0, 0.003))
        decision = planner.plan(points, dt=dt, yaw=yaw_meas)
        stats['cpu_ms'].append((time.perf_counter() - t0) * 1000.0)
        if decision.evaluations:
            stats['replans'] += 1
        key = decision.state.lower()
        stats[key] = stats.get(key, 0.0) + dt
        if decision.linear < 0.0:
            stats['reverse_s'] += dt
        if decision.is_stop and not last_stop:
            stats['stops'] += 1
        last_stop = decision.is_stop

        # one cycle of latency, then a first-order lag to the wheels
        v_cmd, w_cmd = pending
        pending = (decision.linear, decision.angular)
        alpha = dt / (tau + dt)
        v_act += alpha * (v_cmd - v_act)
        w_act += alpha * (w_cmd - w_act)
        x, y, yaw = pose
        if abs(w_act) < 1e-9:
            x += v_act * math.cos(yaw) * dt
            y += v_act * math.sin(yaw) * dt
        else:
            ny = yaw + w_act * dt
            r = v_act / w_act
            x += r * (math.sin(ny) - math.sin(yaw))
            y -= r * (math.cos(ny) - math.cos(yaw))
            yaw = ny
        stats['rotation'] += abs(w_act) * dt
        pose = (x, y, normalise_angle(yaw))
        clock += dt
        clr = true_clearance(pose, segments)
        stats['min_clear'] = min(stats['min_clear'], clr)
        if clr <= 0.0:
            stats['collided'] = True
            break
        if clr < NEAR_MISS:
            stats['near_miss'] += 1
        if goal_x is not None and pose[0] >= goal_x:
            stats['reached'] = True
            stats['time'] = clock
            break
        if goal_x is None and planner.state == 'CRUISE' and clock > 1.0 and \
                decision.front_distance > 1.5:
            # corner_start: success is getting out facing open floor
            stats['reached'] = True
            stats['time'] = clock
            break
    cpu = stats.pop('cpu_ms')
    stats['cpu_mean_ms'] = statistics.mean(cpu)
    stats['cpu_max_ms'] = max(cpu)
    stats['rotation_deg'] = math.degrees(stats.pop('rotation'))
    return stats


def run_all(overrides, seed=0):
    return [run_one(n, s, st, g, lim, overrides, seed=seed)
            for n, s, st, g, lim in scenarios()]


def summarise(results):
    reached = [r for r in results if r['reached']]
    return dict(
        reached=f"{len(reached)}/{len(results)}",
        collisions=sum(r['collided'] for r in results),
        total_time=sum(r['time'] for r in results),
        replans=sum(r['replans'] for r in results),
        stops=sum(r['stops'] for r in results),
        rotation_deg=sum(r['rotation_deg'] for r in results),
        near_miss_steps=sum(r['near_miss'] for r in results),
        min_clear=min(r['min_clear'] for r in results),
        halt_s=sum(r['halt'] for r in results),
        turn_s=sum(r['turn'] for r in results),
        trapped_s=sum(r['trapped'] for r in results),
        reverse_s=sum(r['reverse_s'] for r in results),
        cpu_mean_ms=statistics.mean(r['cpu_mean_ms'] for r in results),
        cpu_max_ms=max(r['cpu_max_ms'] for r in results))


def _parse_value(text):
    low = text.lower()
    if low in ('true', 'false'):
        return low == 'true'
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', action='append', default=[],
                    help='planner setting override, name=value')
    ap.add_argument('--node', action='append', default=[],
                    help='pipeline override: despeckle_method=matrix|grid, '
                         'temporal=on')
    ap.add_argument('--json')
    ap.add_argument('--phantoms', type=int, default=0,
                    help='two-beam glint clusters injected per scan')
    ap.add_argument('--seed', type=int, default=0,
                    help='sensor-noise seed; compare settings over several')
    args = ap.parse_args()
    planner = {}
    for item in args.set:
        k, v = item.split('=', 1)
        planner[k] = _parse_value(v)
    node = {}
    for item in args.node:
        k, v = item.split('=', 1)
        node[k] = {} if (k == 'temporal' and v == 'on') else _parse_value(v)
    results = run_all(dict(planner=planner, node=node,
                           phantoms=args.phantoms), seed=args.seed)
    print(f"{'scenario':16s} ok  coll   time  replan stops  rot_deg  "
          f"near halt  turn trap  clr   cpu_ms")
    for r in results:
        print(f"{r['scenario']:16s} {'Y' if r['reached'] else 'n'}  "
              f"{'X' if r['collided'] else '.'}   {r['time']:6.1f} "
              f"{r['replans']:5d} {r['stops']:5d} {r['rotation_deg']:8.0f} "
              f"{r['near_miss']:5d} {r['halt']:4.1f} {r['turn']:5.1f} "
              f"{r['trapped']:4.1f} {r['min_clear']:5.2f} "
              f"{r['cpu_mean_ms']:6.2f}")
    s = summarise(results)
    print('SUMMARY', json.dumps({k: (round(v, 3) if isinstance(v, float)
                                     else v) for k, v in s.items()}))
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(dict(results=results, summary=s), fh, indent=1)


if __name__ == '__main__':
    main()

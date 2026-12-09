#!/usr/bin/env python3
"""Replay a recorded drive through the CURRENT seek code, off the rover.

Feeds a run's raw scans, gyro headings and camera hazards (tools/
bag_export.py -> NAME.npz) to MarkerSeeker in their recorded order, through
the navigator's own scan pipeline, with the run's parameters (the yaml the
drive used) or overrides. Prints each change of decision beside what the
rover decided at that time. Open loop: the rover's motion is as recorded,
so once the replay decides differently what follows is "what it would
have decided from there", not a simulation of what would have happened.

    python tools/replay_seek.py NAME.npz PARAMS.yaml [--set seek_grid_oriented=true ...]
        [--until 30] [--plans]
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src',
                                'rover_obstacle_avoidance'))

from rover_obstacle_avoidance.local_planner import PlannerConfig  # noqa: E402
from rover_obstacle_avoidance.marker_seek import MarkerSeeker, SeekConfig  # noqa: E402
from rover_obstacle_avoidance.scan_geometry import ScanFilter, SelfMask, prepare_scan  # noqa: E402


def load(params, overrides):
    p = yaml.safe_load(open(params))['lidar_navigator']['ros__parameters']
    # set by the launch file, not the yaml (lidar_drive.sh: camera_hazards:=true)
    p['seek_camera_hazards'] = True
    for item in overrides:
        key, value = item.split('=', 1)
        p[key] = yaml.safe_load(value)
    seek = SeekConfig(**{n: p['seek_' + n] for n in vars(SeekConfig()) if 'seek_' + n in p})
    planner = PlannerConfig(**{n: p[n] for n in vars(PlannerConfig()) if n in p})
    return p, seek, planner


def short(text, n=78):
    return text if len(text) <= n else text[:n - 1] + '~'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz')
    ap.add_argument('params')
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--until', type=float, default=1e9)
    ap.add_argument('--plans', action='store_true', help='print each path the planner makes')
    a = ap.parse_args()
    p, seek_cfg, planner_cfg = load(a.params, a.set)
    data = np.load(a.npz, allow_pickle=True)
    sk = MarkerSeeker(planner_cfg, seek_cfg)
    yaw_offset = math.radians(float(p.get('laser_yaw_offset_deg', 180.0)))
    scan_filter = (ScanFilter(radius=float(p.get('temporal_radius', 0.1)),
                              protect_within=float(p.get('protect_within', 1.0)))
                   if p.get('temporal_filter', False) else None)
    imu_timeout = float(p.get('imu_timeout', 0.3))
    learn = float(p.get('self_mask_learn', 0.0))
    self_mask = SelfMask(sk.footprint) if learn > 0 else None
    frozen = False
    events = ([(r[0], 0, r) for r in data['scans']]
              + [(t, 1, y) for t, y in data['yaws']]
              + [(h[0], 2, h) for h in data['hazards']])
    events.sort(key=lambda e: (e[0], e[1]))
    nav = list(data['nav'])
    t0 = events[0][0]
    if a.plans:
        orig = sk._plan_path

        def traced(points, bearing, lane0):
            leg = orig(points, bearing, lane0)
            way = getattr(sk, 'path_world', None)
            print(f'{sk._clock:8.1f}        plan -> '
                  + ('none' if leg is None else
                     f'leg {math.degrees(leg.heading - sk._yaw):+.0f}deg {leg.length:.2f}m')
                  + (f'  path {[(round(x, 2), round(y, 2)) for x, y in way[:4]]}' if way else ''))
            return leg
        sk._plan_path = traced
    last_scan = last_yaw_t = filter_yaw = None
    yaw = None
    last, k = None, 0
    print(f'{"time":>6}  {"replay":<80}  rover')
    for t, kind, item in events:
        if t - t0 > a.until:
            break
        if kind == 1:
            yaw, last_yaw_t = float(item), t
            continue
        if kind == 2:
            _, age, pts, groups, kinds = item
            sk.add_hazards(pts, age=min(1.0, max(0.0, age)), groups=list(groups), kinds=list(kinds))
            continue
        _, ranges, amin, ainc, rmin, rmax, stime = item
        dt = (float(stime) or 0.1) if last_scan is None else t - last_scan
        last_scan = t
        if scan_filter is not None and dt > float(p.get('temporal_reset_gap', 0.3)):
            scan_filter.reset()
        dt = min(max(dt, 0.01), 0.5)
        fresh = yaw if last_yaw_t is not None and t - last_yaw_t <= imu_timeout else None
        rotation = 0.0
        if fresh is not None and filter_yaw is not None:
            rotation = math.atan2(math.sin(fresh - filter_yaw), math.cos(fresh - filter_yaw))
        filter_yaw = fresh
        points = prepare_scan(
            ranges, amin, ainc, rmin, rmax, sk.footprint, yaw_offset=yaw_offset,
            max_range=float(p.get('max_consider_range', 6.0)),
            despeckle_radius=float(p.get('despeckle_radius', 0.12)),
            protect_within=float(p.get('protect_within', 1.0)),
            self_extra=float(p.get('lidar_self_extra', 0.02)),
            despeckle_method=str(p.get('despeckle_method', 'grid')),
            scan_filter=scan_filter, rotation=rotation)
        if self_mask is not None:
            if t - t0 < learn:
                self_mask.learn(points)
            elif not frozen:
                frozen = True
                print(f'        self mask: {self_mask.freeze()} cells of the rover ignored')
            points = self_mask.apply(points)
        d = sk.update(points, dt, yaw=fresh, executed=True)
        if d.reason != last:
            last = d.reason
            while k + 1 < len(nav) and nav[k + 1][0] <= t:
                k += 1
            rover = nav[k][1].split('reason=')[-1] if nav and nav[k][0] <= t + 0.5 else ''
            print(f'{t - t0:6.1f}  {short(d.state + " " + d.reason):<80}  {short(rover, 60)}')


if __name__ == '__main__':
    main()

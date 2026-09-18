#!/usr/bin/env python3
"""Check which way the LiDAR thinks 'forward' is. Read-only; moves nothing.

The rover's LiDAR is mounted facing backwards, so every bearing has to be
turned through 180 degrees before the planner can use it. If that number is
wrong the planner's picture of the room is mirrored: it will read a clear
lane where a wall is and drive into it at full confidence. Nothing else in the
stack can catch that, so it is worth the thirty seconds to prove it.

Two ways to use it:

  Look at the map.  Run with no arguments. It prints the room as the planner
  sees it, in the rover's own frame -- forward is up the page. Compare that
  with the room in front of you.

      python3 verify_laser_offset.py

  Let it work it out.  Put a single object -- a box, a chair, a person --
  roughly a metre directly in front of the rover, with nothing else that
  close, and say so. It finds the bearing of the nearest thing and reports
  the offset that puts it at the front.

      python3 verify_laser_offset.py --object-in-front

Run it before the first drive, and again any time the LiDAR is unbolted.
"""
import argparse
import math
import sys
import time

import numpy as np

SECTORS = 36  # 10 degrees each


def polar_map(points, width=70, max_range=4.0):
    """Draw the scan as a top-down ASCII map, forward pointing up the page."""
    height = width // 2
    grid = [[' '] * width for _ in range(height)]
    scale = (min(width, height * 2) / 2 - 2) / max_range

    for x, y in points:
        distance = math.hypot(x, y)
        if distance > max_range:
            continue
        # Screen: forward (+x) is up, left (+y) is left.
        column = int(width / 2 - y * scale)
        row = int(height / 2 - x * scale / 2)
        if 0 <= row < height and 0 <= column < width:
            grid[row][column] = '#'

    mid_row, mid_col = height // 2, width // 2
    for row, column, mark in ((mid_row, mid_col, '+'),
                              (mid_row - 1, mid_col, '^')):
        if 0 <= row < height:
            grid[row][column] = mark
    lines = [''.join(row) for row in grid]
    lines.append(f'  ^ = rover nose, + = LiDAR, # = obstacle, '
                 f'{max_range:.0f} m across')
    return '\n'.join(lines)


def sector_table(ranges_by_sector):
    """One line per 10 degree sector: nearest return and how many beams."""
    out = ['  bearing        nearest   beams',
           '  -------------- -------   -----']
    for index in range(SECTORS):
        low = -180 + index * (360 // SECTORS)
        values = ranges_by_sector.get(index, [])
        label = ''
        if low == 0:
            label = '  <-- straight ahead'
        elif low == -180:
            label = '  <-- directly behind'
        elif low == 90:
            label = '  <-- left'
        elif low == -90:
            label = '  <-- right'
        nearest = f'{min(values):6.2f}m' if values else '   ---'
        out.append(f'  {low:+4d}..{low + 10:+4d} deg  {nearest}  {len(values):6d}'
                   f'{label}')
    return '\n'.join(out)


def collect(seconds, yaw_offset):
    """Gather scans and return (points, ranges_by_sector, raw_bearings)."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    gathered = {'points': [], 'raw': [], 'scans': 0}

    class Listener(Node):
        def __init__(self):
            super().__init__('verify_laser_offset')
            self.create_subscription(LaserScan, '/scan', self.cb,
                                     qos_profile_sensor_data)

        def cb(self, msg):
            gathered['scans'] += 1
            for index, value in enumerate(msg.ranges):
                if not math.isfinite(value):
                    continue
                if not (msg.range_min < value < msg.range_max):
                    continue
                raw = msg.angle_min + index * msg.angle_increment
                gathered['raw'].append((raw, value))
                angle = raw + yaw_offset
                gathered['points'].append(
                    (value * math.cos(angle), value * math.sin(angle)))

    rclpy.init()
    node = Listener()
    end = time.time() + seconds
    while rclpy.ok() and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()

    by_sector = {}
    for x, y in gathered['points']:
        bearing = math.degrees(math.atan2(y, x))
        index = int((bearing + 180) // (360 // SECTORS))
        by_sector.setdefault(min(index, SECTORS - 1), []).append(math.hypot(x, y))
    return gathered['points'], by_sector, gathered['raw'], gathered['scans']


def deduce_offset(raw, near_band=(0.3, 2.0)):
    """Work out the offset from a single object placed in front of the rover.

    Takes the nearest cluster of returns and reports the rotation that would
    put it dead ahead. Everything in the band is used, not just the single
    closest beam, so one spurious return cannot decide it.
    """
    candidates = [(angle, value) for angle, value in raw
                  if near_band[0] <= value <= near_band[1]]
    if not candidates:
        return None, 0, None
    closest = min(value for _, value in candidates)
    # Beams within 25 cm of the nearest are treated as the same object.
    cluster = [angle for angle, value in candidates if value <= closest + 0.25]
    # Circular mean, so a cluster straddling the +/-pi seam averages correctly.
    mean_x = float(np.mean([math.cos(a) for a in cluster]))
    mean_y = float(np.mean([math.sin(a) for a in cluster]))
    bearing = math.atan2(mean_y, mean_x)
    return math.degrees(-bearing) % 360.0, len(cluster), closest


def main():
    """Print the scan in the rover's frame, and optionally deduce the offset."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--offset-deg', type=float, default=180.0,
                        help='offset to draw the map with (default: 180, '
                             'the value the rover is configured for)')
    parser.add_argument('--seconds', type=float, default=4.0)
    parser.add_argument('--range', type=float, default=4.0,
                        help='metres across the printed map')
    parser.add_argument('--object-in-front', action='store_true',
                        help='a single object is about a metre dead ahead; '
                             'deduce the offset from it')
    args = parser.parse_args()

    points, by_sector, raw, scans = collect(args.seconds,
                                            math.radians(args.offset_deg))
    if not scans:
        print('NO SCANS RECEIVED -- is the LiDAR running?', file=sys.stderr)
        return 1

    print(f'{scans} scans, {len(points)} returns, '
          f'drawn with laser_yaw_offset_deg = {args.offset_deg:.0f}\n')
    print(polar_map(points, max_range=args.range))
    print()
    print(sector_table(by_sector))

    if args.object_in_front:
        offset, count, distance = deduce_offset(raw)
        print()
        if offset is None:
            print('No return between 0.3 m and 2.0 m. Put an object about a '
                  'metre dead ahead and try again.')
            return 1
        print(f'Nearest object: {distance:.2f} m, from {count} beams.')
        print(f'To put it straight ahead, laser_yaw_offset_deg = '
              f'{offset:.0f}')
        difference = abs((offset - args.offset_deg + 180) % 360 - 180)
        if difference <= 15.0:
            print(f'This MATCHES the configured {args.offset_deg:.0f} '
                  f'(off by {difference:.0f} deg). Good.')
        else:
            print(f'*** MISMATCH: configured {args.offset_deg:.0f}, measured '
                  f'{offset:.0f}, {difference:.0f} deg apart. ***')
            print('*** Do not drive. Set laser_yaw_offset_deg in '
                  'rover_params.yaml to the measured value, or check that '
                  'nothing else was closer than the object. ***')
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

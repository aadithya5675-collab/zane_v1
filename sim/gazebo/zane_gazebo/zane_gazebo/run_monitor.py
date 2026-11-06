"""Watch a simulated run from outside the rover and write down how it went.

Reads only what the rover cannot: Gazebo's ground truth (/sim/ground_truth)
and the course as built (worlds/marker_course.json), plus the navigator's
own /nav_status to know when it says it has arrived. Nothing here feeds
back into the rover.

When the seek reports ARRIVED and the rover has stopped, or at ``timeout``
simulated seconds, it writes into ``run_dir``:

  report.json   result, time, final pose, front-to-board gap, how far the
                front is off the marker (heading from the rover's centre,
                and the marker's offset from its centre line), closest
                approach to the nearest blocks
  path.csv      the ground-truth path, 10 Hz
  run.png       the course from above with the path and the final body
"""
import csv
import json
import math
import os
import re

from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

SEEK = re.compile(r'\bseek=(\w+)')


def rectangle(cx, cy, yaw, length, width):
    """Corners of a length x width rectangle centred at (cx, cy)."""
    c, s = math.cos(yaw), math.sin(yaw)
    half_l, half_w = length / 2.0, width / 2.0
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy)
            for dx, dy in ((half_l, half_w), (-half_l, half_w),
                           (-half_l, -half_w), (half_l, -half_w))]


def body(x, y, yaw, back, front, half_width):
    """The rover's outline at a pose (origin at the LiDAR)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * bx - s * by, y + s * bx + c * by)
            for bx, by in ((front, half_width), (back, half_width),
                           (back, -half_width), (front, -half_width))]


def _segment_distance(p, a, b):
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0.0 else max(0.0, min(1.0, (
        (p[0] - ax) * dx + (p[1] - ay) * dy) / length2))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def _inside(point, poly):
    """Whether ``point`` lies inside the convex polygon ``poly``."""
    sign = 0
    for i in range(len(poly)):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % len(poly)]
        cross = (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)
        if cross != 0.0:
            if sign == 0:
                sign = 1 if cross > 0 else -1
            elif (cross > 0) != (sign > 0):
                return False
    return True


def _separated(p, q):
    for poly in (p, q):
        for i in range(len(poly)):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % len(poly)]
            nx, ny = by - ay, ax - bx
            pa = [nx * x + ny * y for x, y in p]
            qa = [nx * x + ny * y for x, y in q]
            if max(pa) < min(qa) or max(qa) < min(pa):
                return True
    return False


def clearance(p, q):
    """Distance between convex polygons; 0 when they touch or overlap."""
    if not _separated(p, q):
        return 0.0
    best = float('inf')
    for poly, other in ((p, q), (q, p)):
        for point in poly:
            for i in range(len(other)):
                best = min(best, _segment_distance(point, other[i],
                                                   other[(i + 1) % len(other)]))
    return best


class RunMonitor(Node):
    """Score one run against the course as built."""

    def __init__(self):
        super().__init__('run_monitor')
        self.declare_parameter('course', '')
        self.declare_parameter('run_dir', '.')
        self.declare_parameter('timeout', 240.0)
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        with open(str(get('course'))) as handle:
            self.course = json.load(handle)
        self.run_dir = str(get('run_dir'))
        self.timeout = float(get('timeout'))
        b = self.course['body']
        self.dims = (b['back'], b['front'], b['half_width'])
        board = self.course.get('board')     # None: a course with no marker
        self.board_face, self.obstacles, self.marker = None, [], None
        if board is not None:
            face = (board['x'], board['y'])
            yaw = board['yaw']
            self.board_face = (
                (face[0] - math.sin(yaw) * board['width'] / 2,
                 face[1] + math.cos(yaw) * board['width'] / 2),
                (face[0] + math.sin(yaw) * board['width'] / 2,
                 face[1] - math.cos(yaw) * board['width'] / 2))
            self.obstacles = [('board', rectangle(
                face[0] + math.cos(yaw) * 0.015, face[1] + math.sin(yaw) * 0.015,
                yaw, 0.03, board['width']))]
            self.marker = tuple(board['marker'])
        self.blocks = {}
        for k, block in enumerate(self.course['blocks']):
            name = f'{block["kind"]}_{k}'
            self.blocks[name] = block
            # A rock mesh's true footprint (convex, sand to deck height)
            # when the arena wrote one; else the block's box.
            outline = block.get('outline')
            self.obstacles.append((name, [tuple(p) for p in outline] if outline
                                   else rectangle(block['x'], block['y'],
                                                  block['yaw'], block['length'],
                                                  block['depth'])))
        # The competition arena: what the judges would count (rulebook p. 8).
        self.arena = self.course.get('arena')
        self.events = {'left_start': None, 'entered_excavation': None,
                       'rock_contacts': [], 'crater_crossings': [],
                       'excavation_rock_contacts': [], 'column_contacts': [],
                       'board_contacts': [], 'wall_contacts': []}
        self._touching = set()

        self.start = None
        self.path = []                 # (t, x, y, yaw, v)
        self.states = []               # (t, state)
        self.closest = {}              # obstacle -> clearance
        self.contacts = []             # (t, obstacle)
        self.arrived_at = None
        self.reported = False
        self._last_sample = -1.0
        self.create_subscription(Odometry, '/sim/ground_truth', self._odom_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/nav_status', self._status_cb, 10)
        self.create_timer(0.5, self._check)
        self.get_logger().info(f'watching; report goes to {self.run_dir}')

    def _now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _odom_cb(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.start is None:
            self.start = t
        if t - self._last_sample < 0.1:
            return
        self._last_sample = t
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        v = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.path.append((t - self.start, p.x, p.y, yaw, v))
        outline = body(p.x, p.y, yaw, *self.dims)
        touching = set()
        for name, poly in self.obstacles:
            if abs(poly[0][0] - p.x) > 1.2 or abs(poly[0][1] - p.y) > 1.2:
                continue
            gap = clearance(outline, poly)
            if gap < self.closest.get(name, float('inf')):
                self.closest[name] = gap
            if gap <= 0.0:
                self.contacts.append((t - self.start, name))
                touching.add(name)
        if self.arena is not None:
            self._judge(t - self.start, outline, touching)

    def _judge(self, t, outline, touching):
        """Count what the arena judges count, from the ground truth."""
        a = self.arena
        zones = a['zones']
        xs = [x for x, _ in outline]
        if self.events['left_start'] is None and not any(
                zones['start']['x0'] <= x <= zones['start']['x1']
                and zones['start']['y0'] <= y <= zones['start']['y1']
                for x, y in outline):
            self.events['left_start'] = round(t, 2)
        # "any part of the robot has crossed into the excavation zone"
        if (self.events['entered_excavation'] is None
                and max(xs) >= zones['excavation']['x0']):
            self.events['entered_excavation'] = round(t, 2)
            self.get_logger().info(f'crossed into the excavation zone at '
                                   f'{t:.1f} s')
        for name in touching - self._touching:      # a new contact
            block = self.blocks.get(name, {'kind': name})
            if block['kind'] == 'rock':
                key = ('rock_contacts' if block.get('zone') == 'obstacle'
                       else 'excavation_rock_contacts')
            else:
                key = f'{block["kind"]}_contacts'
            self.events.setdefault(key, []).append((round(t, 2), name))
            self.get_logger().warn(f'contact with {name} at {t:.1f} s')
        for k, crater in enumerate(a['craters']):
            key = f'crater_{k}'
            centre = (crater['x'], crater['y'])
            depth_in = crater['d'] / 2 - (0.0 if _inside(centre, outline) else min(
                _segment_distance(centre, outline[i], outline[(i + 1) % 4])
                for i in range(4)))
            if depth_in > 0.05:                     # a wheel's width over it
                touching.add(key)
                if key not in self._touching:
                    self.events['crater_crossings'].append((round(t, 2), key))
                    self.get_logger().warn(f'drove over {key} at {t:.1f} s')
        if (min(xs) < 0.0 or max(xs) > a['length']
                or min(y for _, y in outline) < 0.0
                or max(y for _, y in outline) > a['width']):
            touching.add('wall')
            if 'wall' not in self._touching:
                self.events['wall_contacts'].append((round(t, 2), 'wall'))
                self.get_logger().error(f'hit the arena wall at {t:.1f} s')
        self._touching = touching

    def _status_cb(self, msg):
        match = SEEK.search(msg.data)
        if not match:
            return
        state = match.group(1)
        t = self._now() - (self.start or self._now())
        if not self.states or self.states[-1][1] != state:
            self.states.append((round(t, 2), state))
            self.get_logger().info(f'seek {state} at {t:.1f} s')
        if state == 'ARRIVED':
            if self.arrived_at is None:
                self.arrived_at = t
        else:
            self.arrived_at = None

    def _check(self):
        if self.reported or self.start is None or not self.path:
            return
        t = self.path[-1][0]
        stopped = self.path[-1][4] < 0.01
        if self.arrived_at is not None and t - self.arrived_at > 2.0 and stopped:
            self.report('arrived')
        elif t > self.timeout:
            self.report('timeout')

    def report(self, result):
        """Write report.json, path.csv and run.png."""
        self.reported = True
        _, x, y, yaw, _ = self.path[-1]
        c, s = math.cos(yaw), math.sin(yaw)
        # the front edge (the front tyres; the old bucket sat between them)
        front, half = self.dims[1], self.dims[2]
        edge = [(x + c * front - s * by, y + s * front + c * by)
                for by in (-half, -half / 2, 0.0, half / 2, half)]
        gap = facing = off_line = float('nan')
        if self.board_face is not None:
            gap = min(_segment_distance(p, *self.board_face) for p in edge)
            # Facing: the heading from the rover's centre (the LiDAR, which
            # it turns about) to the marker, against the heading it has; and
            # how far the marker sits to the left of its centre line.
            dx, dy = self.marker[0] - x, self.marker[1] - y
            to_marker = math.atan2(dy, dx)
            facing = math.degrees(math.atan2(math.sin(to_marker - yaw),
                                             math.cos(to_marker - yaw)))
            off_line = -s * dx + c * dy
        length = sum(math.hypot(b[1] - a[1], b[2] - a[2])
                     for a, b in zip(self.path, self.path[1:]))
        nearest = sorted(self.closest.items(), key=lambda kv: kv[1])[:5]
        report = {
            'result': result,
            'time_s': round(self.path[-1][0], 1),
            'arrived_at_s': (None if self.arrived_at is None
                             else round(self.arrived_at, 1)),
            'final_pose': {'x': round(x, 3), 'y': round(y, 3),
                           'yaw_deg': round(math.degrees(yaw), 1)},
            'front_to_board_m': None if math.isnan(gap) else round(gap, 3),
            'front_off_marker_deg': None if math.isnan(facing) else round(facing, 1),
            'marker_left_of_centre_line_m': (None if math.isnan(off_line)
                                             else round(off_line, 3)),
            'path_length_m': round(length, 2),
            'contacts': len(self.contacts),
            'first_contacts': self.contacts[:5],
            'closest_m': {name: round(gap, 3) for name, gap in nearest},
            'seek_states': self.states,
        }
        if self.arena is not None:
            report['competition'] = self._score()
        with open(os.path.join(self.run_dir, 'report.json'), 'w') as out:
            json.dump(report, out, indent=1)
        with open(os.path.join(self.run_dir, 'path.csv'), 'w', newline='') as out:
            writer = csv.writer(out)
            writer.writerow(['t', 'x', 'y', 'yaw', 'speed'])
            writer.writerows([f'{v:.4f}' for v in row] for row in self.path)
        self._plot(report)
        self.get_logger().info(
            f'RUN {result.upper()}: {report["time_s"]} s, front '
            f'{gap:.3f} m from the board, front {facing:+.1f} deg off the '
            f'marker ({off_line * 100:+.1f} cm off the centre line), '
            f'{len(self.contacts)} contact samples, path '
            f'{length:.2f} m. Report: {self.run_dir}')

    def _score(self):
        """What a judge would write down for travel automation (p. 7-8).

        300 points if the rover crossed from the starting zone into the
        excavation zone hands-free, less 20 for each contact with a rock or
        drive across a crater in the obstacle zone. Only the travel part:
        the excavation and berm scores need sand, which this world has not.
        """
        e = self.events
        penalties = len(e['rock_contacts']) + len(e['crater_crossings'])
        crossed = e['entered_excavation'] is not None
        return {
            'arena_seed': self.arena.get('seed'),
            'left_start_s': e['left_start'],
            'entered_excavation_s': e['entered_excavation'],
            'rock_contacts': e['rock_contacts'],
            'crater_crossings': e['crater_crossings'],
            'other_contacts': {k: v for k, v in e.items()
                               if k.endswith('_contacts')
                               and k != 'rock_contacts' and v},
            'travel_automation_points': (300 - 20 * penalties) if crossed else 0,
            'note': 'travel automation only; one camera scores 60 of the 120 '
                    'camera points (rulebook p. 2)',
        }

    def _plot(self, report):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return
        arena = self.arena
        fig, ax = plt.subplots(figsize=(11, 6.5) if arena else (8, 7))
        if arena:
            colours = {'start': '#2ca02c', 'excavation': '#ff7f0e',
                       'construction': '#9467bd'}
            for name, z in arena['zones'].items():
                if name in colours:
                    ax.add_patch(plt.Rectangle(
                        (z['x0'], z['y0']), z['x1'] - z['x0'], z['y1'] - z['y0'],
                        fill=True, alpha=0.08, color=colours[name], lw=0))
                    ax.text(z['x0'] + 0.08, z['y0'] + 0.08, name, fontsize=8,
                            color=colours[name])
            tg = arena['target']
            ax.add_patch(plt.Rectangle(
                (tg['x'] - tg['length'] / 2, tg['y'] - tg['width'] / 2),
                tg['length'], tg['width'], fill=False, color='#d62728', lw=1.2))
            for c in arena['craters']:
                ax.add_patch(plt.Circle((c['x'], c['y']), c['d'] / 2,
                                        color='#8c564b', alpha=0.35, lw=0))
            ax.add_patch(plt.Rectangle((0, 0), arena['length'], arena['width'],
                                       fill=False, color='k', lw=1.5))
        for name, poly in self.obstacles:
            xs, ys = zip(*(poly + poly[:1]))
            colour = '#8a6d3b' if name == 'board' else (
                '#777' if name.startswith(('block', 'rock', 'column'))
                else '#bbb')
            ax.fill(xs, ys, color=colour, alpha=0.8, lw=0)
        if self.marker is not None:
            ax.plot(*self.marker, 'k*', ms=12, label='marker')
        xs = [p[1] for p in self.path]
        ys = [p[2] for p in self.path]
        ax.plot(xs, ys, '-', color='#1f77b4', lw=1.5, label='path (ground truth)')
        for pose, colour in ((self.path[0], '#2ca02c'), (self.path[-1], '#d62728')):
            outline = body(pose[1], pose[2], pose[3], *self.dims)
            bx, by = zip(*(outline + outline[:1]))
            ax.plot(bx, by, color=colour, lw=1.5)
        ax.set_aspect('equal')
        if arena:
            ax.set_xlim(-0.2, arena['length'] + 0.2)
            ax.set_ylim(-0.2, arena['width'] + 0.2)
        else:
            ax.set_xlim(min(xs + [0]) - 0.8, max(xs + [3.2]) + 0.5)
            ax.set_ylim(min(ys + [-1.0]) - 0.8, max(ys + [1.0]) + 0.8)
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', fontsize=8)
        title = (f'{report["result"]}: {report["time_s"]} s, front '
                 f'{report["front_to_board_m"]} m from board, '
                 f'{report["front_off_marker_deg"]:+} deg off marker, '
                 f'{report["contacts"]} contacts')
        if arena:
            comp = report['competition']
            title += (f'\narena seed {comp["arena_seed"]}: excavation zone at '
                      f'{comp["entered_excavation_s"]} s, '
                      f'{len(comp["rock_contacts"])} rock contacts, '
                      f'{len(comp["crater_crossings"])} craters crossed -> '
                      f'travel automation {comp["travel_automation_points"]} pts')
        ax.set_title(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(self.run_dir, 'run.png'), dpi=110)
        plt.close(fig)


def main(args=None):
    rclpy.init(args=args)
    node = RunMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:                    # the context went away mid-spin
        if rclpy.ok():
            raise
    finally:
        if not node.reported and node.path:
            node.report('stopped')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())

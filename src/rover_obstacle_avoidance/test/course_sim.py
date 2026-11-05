"""The real obstacle course as a 2-D world, and a closed loop for the seeker.

The course is the one the rover failed on in drive 10 (2026-10-25), taken
from the LiDAR scan at the start of that run (test/data/drive10_start.json:
body-frame points after prepare_scan, and where the camera's line of sight
met the marker's board). Each surface the LiDAR saw becomes a solid: the
face it saw, plus a back ``depth`` behind it -- the scan shows only the
fronts of the paver blocks.

The loop is the honest kind: the seeker sees a scan ray-cast from the true
pose, a gyro heading with drift and noise, and a camera bearing taken one
cycle earlier (the camera's latency), and the rover answers its commands
with a lag, so a turn keeps going for a moment after the command drops.
None of that makes it the floor, but every wrong turn the floor showed came
from geometry, ordering or timing, which this does reproduce.
"""
import json
import math
import os

import numpy as np

from rover_obstacle_avoidance.marker_seek import ARRIVED, Sighting
from rover_obstacle_avoidance.rover_geometry import normalise_angle
from rover_obstacle_avoidance.scan_geometry import drop_self_returns
from sim_world import body_collides, cast_scan, scan_to_body_points

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
CAMERA = (0.30, 0.0)
HFOV = math.radians(85.0)


def load_course(name='drive10_start.json'):
    """Return (points, marker) from a saved start-of-run scan."""
    with open(os.path.join(DATA, name)) as handle:
        data = json.load(handle)
    return np.asarray(data['points'], dtype=float), tuple(data['marker'])


def surfaces(points, link=0.06):
    """Split points into surfaces: runs joined by steps of at most ``link``."""
    points = np.asarray(points, dtype=float)
    order = np.argsort(np.arctan2(points[:, 1], points[:, 0]))
    points = points[order]
    groups, current = [], [points[0]]
    for point in points[1:]:
        if math.hypot(*(point - current[-1])) <= link:
            current.append(point)
        else:
            groups.append(np.array(current))
            current = [point]
    groups.append(np.array(current))
    return groups


def _simplify(line, tolerance=0.01):
    """Douglas-Peucker: the fewest points within ``tolerance`` of ``line``."""
    if len(line) < 3:
        return line
    start, end = line[0], line[-1]
    chord = end - start
    length = math.hypot(*chord)
    if length < 1e-9:
        offsets = np.hypot(*(line - start).T)
    else:
        offsets = np.abs(chord[0] * (line[:, 1] - start[1])
                         - chord[1] * (line[:, 0] - start[0])) / length
    worst = int(np.argmax(offsets))
    if offsets[worst] <= tolerance:
        return np.array([start, end])
    left = _simplify(line[:worst + 1], tolerance)
    right = _simplify(line[worst:], tolerance)
    return np.vstack((left[:-1], right))


def solids(points, depth=0.10, max_range=4.0):
    """Wall segments for every surface: its face and a back behind it.

    Each face is simplified to within 1 cm first; a segment per scan point
    made the ray casting thirty times slower for no difference.
    """
    segments = []
    for group in surfaces(points):
        if np.min(np.hypot(group[:, 0], group[:, 1])) > max_range:
            continue
        if len(group) == 1:
            x, y = group[0]
            group = np.array([[x, y - 0.01], [x, y + 0.01]])
        group = _simplify(group)
        away = group / np.hypot(group[:, 0], group[:, 1])[:, None] * depth
        back = (group + away)[::-1]
        outline = np.vstack((group, back, group[:1]))
        for (x1, y1), (x2, y2) in zip(outline, outline[1:]):
            segments.append((float(x1), float(y1), float(x2), float(y2)))
    return segments


def camera_sees(pose, marker, max_range=5.0, min_range=0.25):
    """Bearing of the marker from the camera, or None if out of view."""
    x, y, yaw = pose
    cam_x = x + CAMERA[0] * math.cos(yaw)
    cam_y = y + CAMERA[0] * math.sin(yaw)
    dx, dy = marker[0] - cam_x, marker[1] - cam_y
    distance = math.hypot(dx, dy)
    bearing = normalise_angle(math.atan2(dy, dx) - yaw)
    if not min_range <= distance <= max_range or abs(bearing) > HFOV / 2.0:
        return None
    return Sighting(bearing, CAMERA)


class Result:
    """What a run did, for assertions and plots."""

    def __init__(self):
        self.poses = []
        self.decisions = []
        self.collided = False
        self.arrived = False

    @property
    def states(self):
        return [d.state for d in self.decisions]

    def gap_to(self, marker):
        """Distance from the bucket tip to the marker point at the end."""
        x, y, yaw = self.poses[-1]
        tip = (x + 0.30 * math.cos(yaw), y + 0.30 * math.sin(yaw))
        return math.hypot(marker[0] - tip[0], marker[1] - tip[1])


def turn_response(command, deadband=0.27, slope=1.6):
    """Rate (rad/s) the rover turns on the spot for a commanded rate.

    Measured in drive 11 (2026-10-25): 0.20-0.25 rad/s commanded turned it
    at 2-4 deg/s, 0.33 at 6-13, 0.6 at 30 -- about (command - 0.27) x 1.6.
    """
    magnitude = max(0.0, abs(command) - deadband) * slope
    return math.copysign(magnitude, command)


def run(seeker, segments, marker, start=(0.0, 0.0, 0.0), steps=1200, dt=0.1,
        lag=0.15, drift=math.radians(1.0), gyro_noise=math.radians(0.2),
        gyro_bias=math.radians(0.05), scan_noise=0.005, latency=1, seed=1,
        see=camera_sees, turning=turn_response, speed_scale=1.0,
        camera_hazards=None):
    """Drive ``seeker`` through the world until it arrives or time is up.

    ``lag`` is the plant's time constant (s); ``drift`` the heading the rover
    wanders off by per metre driven straight; ``gyro_bias`` (rad/s) the
    gyro's uncorrected drift; ``latency`` the camera's delay in cycles;
    ``turning`` maps a commanded turn rate to the one the rover makes;
    ``scan_noise`` (m) is the LiDAR's: drive 11's scans scatter 3-10 mm off
    flat block faces, typically 5. ``speed_scale`` is how fast the rover
    really drives for a commanded speed; the seeker, with no encoders,
    assumes 1. ``camera_hazards(pose)``, if given, returns the body-frame
    points a camera hazard detector would report from ``pose`` this cycle.
    """
    rng = np.random.default_rng(seed)
    result = Result()
    pose = tuple(float(v) for v in start)
    v_act = w_act = 0.0
    history = [pose]
    for step in range(steps):
        ranges, amin, inc = cast_scan(pose, segments, beams=720,
                                      noise=scan_noise, rng=rng)
        # As the node does: returns within 2 cm of the body are the rover
        # seeing itself, and are dropped before the seeker sees them.
        points = drop_self_returns(scan_to_body_points(ranges, amin, inc),
                                   seeker.footprint)
        yaw = normalise_angle(pose[2] + gyro_bias * step * dt
                              + rng.normal(0.0, gyro_noise))
        seen_from = history[max(0, len(history) - 1 - latency)]
        sighting = see(seen_from, marker)
        if camera_hazards is not None:
            seen = camera_hazards(seen_from)
            if seen is not None and len(seen):
                seeker.add_hazards(seen, age=latency * dt)
        decision = seeker.update(points, dt, yaw=yaw, sighting=sighting,
                                 sighting_age=latency * dt if sighting else
                                 None)
        result.decisions.append(decision)
        blend = 1.0 - math.exp(-dt / lag) if lag > 0.0 else 1.0
        v_act += (decision.linear * speed_scale - v_act) * blend
        w_act += (turning(decision.angular) - w_act) * blend
        x, y, heading = pose
        turn = w_act + drift * v_act
        x += v_act * math.cos(heading) * dt
        y += v_act * math.sin(heading) * dt
        pose = (x, y, normalise_angle(heading + turn * dt))
        history.append(pose)
        result.poses.append(pose)
        if body_collides(pose, segments):
            result.collided = True
            break
        if decision.state == ARRIVED:
            result.arrived = True
            break
    return result

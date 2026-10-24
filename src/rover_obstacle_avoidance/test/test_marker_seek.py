"""Marker detection geometry and the seek behaviour.

Detection is tested on images rendered with a pinhole model, so the true
bearing and range are known. The seek behaviour is tested closed-loop in the
2-D room simulator with a simulated camera: 66 degree field of view, a range
limit, and walls/boxes that hide the marker. None of this proves anything
about the real webcam's noise, blur or exposure.
"""
import math

import cv2
import numpy as np
import pytest

from rover_obstacle_avoidance.aruco_target import MarkerLocator
from rover_obstacle_avoidance.local_planner import PlannerConfig
from rover_obstacle_avoidance.marker_seek import (ARRIVED, SEARCH, TRACK,
                                                  MarkerSeeker, SeekConfig)
from rover_obstacle_avoidance.rover_geometry import normalise_angle
from sim_world import (body_collides, box_obstacle, cast_scan,
                       rectangle_room, scan_to_body_points)

W, H = 1280, 720
FX = 980.0
SIZE = 0.18


def render(x_cam, y_cam, yaw_face=0.0, marker_id=0, size=SIZE, fx=FX):
    """Image of a marker centred at (x forward, y left) from the camera.

    ``yaw_face`` turns the marker about its vertical axis.
    """
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tex = cv2.aruco.generateImageMarker(d, marker_id, 300, borderBits=1)
    tex = cv2.copyMakeBorder(tex, 60, 60, 60, 60, cv2.BORDER_CONSTANT,
                             value=255)
    half = size / 2.0
    pad = half * 420 / 300
    c, s = math.cos(yaw_face), math.sin(yaw_face)
    world = []
    for u, v in ((-pad, pad), (pad, pad), (pad, -pad), (-pad, -pad)):
        # u along the marker's width (to its right as seen), v up
        wx = x_cam + u * s
        wy = y_cam - u * c
        world.append((wx, wy, v))
    img_pts = []
    for wx, wy, wz in world:
        img_pts.append((W / 2 - fx * wy / wx, H / 2 - fx * wz / wx))
    src = np.float32([[0, 0], [419, 0], [419, 419], [0, 419]])
    m = cv2.getPerspectiveTransform(src, np.float32(img_pts))
    out = cv2.warpPerspective(tex, m, (W, H), borderValue=200)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


# ------------------------------------------------------------- geometry
@pytest.mark.parametrize('x,y', [(2.0, 0.0), (2.0, 0.6), (3.0, -0.9),
                                 (1.2, 0.3), (5.0, 1.0)])
def test_bearing_and_range_from_a_rendered_marker(x, y):
    loc = MarkerLocator(fx=FX, camera_x=0.0)
    s = loc.locate(render(x, y))
    assert s is not None
    assert math.degrees(s.bearing) == pytest.approx(
        math.degrees(math.atan2(y, x)), abs=0.7)
    assert s.distance == pytest.approx(math.hypot(x, y), rel=0.03)


def test_bearing_is_positive_to_the_left():
    loc = MarkerLocator(fx=FX, camera_x=0.0)
    assert loc.locate(render(2.0, 0.5)).bearing > 0.0
    assert loc.locate(render(2.0, -0.5)).bearing < 0.0


def test_a_marker_turned_away_still_ranges_from_its_vertical_edges():
    loc = MarkerLocator(fx=FX, camera_x=0.0)
    s = loc.locate(render(2.5, 0.0, yaw_face=math.radians(40)))
    assert s.distance == pytest.approx(2.5, rel=0.04)


def test_the_result_is_moved_to_the_rover_centre():
    loc = MarkerLocator(fx=FX, camera_x=0.275)
    s = loc.locate(render(2.0, 0.0))
    assert s.x == pytest.approx(2.275, rel=0.03)
    assert s.distance == pytest.approx(2.275, rel=0.03)


def test_other_ids_are_ignored():
    loc = MarkerLocator(marker_id=0, fx=FX)
    assert loc.locate(render(2.0, 0.0, marker_id=7)) is None


def test_hfov_gives_the_focal_length_when_fx_is_unset():
    loc = MarkerLocator(hfov_deg=66.0)
    assert loc.focal_px(1280) == pytest.approx(640 / math.tan(math.radians(33)))
    assert MarkerLocator(fx=900.0).focal_px(1280) == 900.0


def test_unknown_dictionary_is_refused():
    with pytest.raises(ValueError):
        MarkerLocator(dictionary='7X7_9')


# ------------------------------------------------------ seek, open loop
class _S:
    def __init__(self, bearing, distance):
        self.bearing = bearing
        self.distance = distance


EMPTY = np.empty((0, 2))


def test_it_searches_by_turning_on_the_spot_and_looking():
    seeker = MarkerSeeker()
    yaw, actions = 0.0, []
    for _ in range(80):
        d = seeker.update(EMPTY, 0.1, yaw=yaw)
        assert d.linear == 0.0, 'searching must never drive forward'
        actions.append(d.action)
        yaw = normalise_angle(yaw + d.angular * 0.1)
    assert seeker.state == SEARCH
    assert 'LOOK' in actions and 'SEARCH_LEFT' in actions


def test_a_full_fruitless_turn_rests_then_tries_again():
    seeker = MarkerSeeker(seek_config=SeekConfig(search_rest=2.0))
    yaw, turned, rested = 0.0, 0.0, False
    for _ in range(600):
        d = seeker.update(EMPTY, 0.1, yaw=yaw)
        yaw = normalise_angle(yaw + d.angular * 0.1)
        turned += abs(d.angular) * 0.1
        rested = rested or 'full turn' in seeker.status
    assert rested and turned > 2.0 * math.pi


def test_without_an_imu_the_steps_still_complete():
    seeker = MarkerSeeker()
    looks = 0
    for _ in range(200):
        d = seeker.update(EMPTY, 0.1, yaw=None)
        looks += d.action == 'LOOK'
        assert d.linear == 0.0
    assert seeker._search_turned > math.radians(90)
    assert looks > 5


def test_a_step_restarts_when_the_gyro_arrives_mid_step():
    """Seen on the Pi: the IMU's first reading lands during the first step."""
    seeker = MarkerSeeker(seek_config=SeekConfig(search_dwell=0.0))
    for _ in range(3):
        seeker.update(EMPTY, 0.1, yaw=None)
    assert seeker._step_goal is not None
    seeker.update(EMPTY, 0.1, yaw=2.0)
    assert seeker._step_goal == pytest.approx(
        normalise_angle(2.0 + seeker.config.search_step))


def test_seeing_the_marker_switches_to_tracking_towards_it():
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0)
    d = seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(math.radians(40), 3.0),
                      sighting_age=0.05)
    assert seeker.state == TRACK
    assert seeker.planner.goal_bearing == pytest.approx(math.radians(40))
    # Steering towards it: a left turn starts. (The gyro is frozen here, so
    # later cycles rightly call that turn stalled; only the start matters.)
    turned_left = False
    for _ in range(20):
        d = seeker.update(EMPTY, 0.1, yaw=0.0,
                          sighting=_S(math.radians(40), 3.0),
                          sighting_age=0.05)
        turned_left = turned_left or d.angular > 0.0
    assert turned_left


def test_a_lost_marker_is_remembered_in_the_world_frame():
    seeker = MarkerSeeker(seek_config=SeekConfig(memory_time=3.0))
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.5, 3.0),
                  sighting_age=0.0)
    # The rover has since turned 0.3 rad left; the marker is out of view.
    seeker.update(EMPTY, 0.1, yaw=0.3)
    assert seeker.state == TRACK
    # A fixed POSITION now, so the 1 cm the rover moved shifts it slightly.
    assert seeker.planner.goal_bearing == pytest.approx(0.2, abs=0.01)


def test_memory_does_not_expire_by_default():
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.4, 4.0),
                  sighting_age=0.0)
    for _ in range(300):
        seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker.state in (TRACK, ARRIVED), 'searched again after a sighting'


def test_the_remembered_position_moves_relative_to_the_rover():
    """Marker 2 m ahead and 1 m left; drive 1 m forward: now 45 deg left."""
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0,
                  sighting=_S(math.atan2(1.0, 2.0), math.hypot(1.0, 2.0)),
                  sighting_age=0.0)
    seeker._pos = [1.0, 0.0]
    seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker._target_bearing == pytest.approx(math.radians(45), abs=0.01)


def test_a_marker_lost_off_the_right_edge_is_steered_for_on_the_right():
    """Seen 30 deg right, then the rover turned 40 deg left (avoiding)."""
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(math.radians(-30), 3.0),
                  sighting_age=0.0)
    seeker.update(EMPTY, 0.1, yaw=math.radians(40))
    assert math.degrees(seeker.planner.goal_bearing) == pytest.approx(
        -70, abs=1.5)


def test_arrives_by_the_remembered_position_when_the_camera_loses_it():
    """Last seen close (camera tilted up loses it at the end): believe it."""
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.0, 1.6),
                  sighting_age=0.0)
    seeker._pos = [0.7, 0.0]
    d = seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker.state == ARRIVED and d.is_stop


def test_a_far_remembered_position_reached_unseen_means_search():
    """Floor run: dead reckoning 'arrived' with the marker 2 m off."""
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.0, 3.0),
                  sighting_age=0.0)
    seeker._pos = [2.2, 0.0]
    d = seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker.state == SEARCH and d.linear == 0.0


def test_the_marker_stand_dead_ahead_counts_as_arrival():
    """Otherwise the planner halts for the stand and tries to go round."""
    seeker = MarkerSeeker(seek_config=SeekConfig(arrive_distance=0.5))
    stand = np.column_stack((np.full(20, 0.70), np.linspace(-0.1, 0.1, 20)))
    d = seeker.update(stand, 0.1, yaw=0.0, sighting=_S(0.02, 0.72),
                      sighting_age=0.0)
    assert seeker.state == ARRIVED and d.is_stop


def test_after_the_memory_runs_out_it_searches_towards_where_it_was():
    seeker = MarkerSeeker(seek_config=SeekConfig(memory_time=1.0))
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(-0.6, 3.0),
                  sighting_age=0.0)
    for _ in range(15):
        d = seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker.state == SEARCH
    for _ in range(10):
        d = seeker.update(EMPTY, 0.1, yaw=0.0)
        if d.angular:
            break
    assert d.angular < 0.0, 'should search to the right, where it was'


def test_a_stale_sighting_is_not_a_sighting():
    seeker = MarkerSeeker()
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.0, 3.0),
                  sighting_age=2.0)
    assert seeker.state == SEARCH


def test_it_stops_on_arrival_and_resumes_if_the_marker_moves_off():
    seeker = MarkerSeeker()
    d = seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.1, 0.9),
                      sighting_age=0.0)
    assert seeker.state == ARRIVED and d.is_stop
    d = seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.1, 1.2),
                      sighting_age=0.0)
    assert seeker.state == ARRIVED, 'hysteresis: not yet past leave_distance'
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=_S(0.1, 2.0),
                  sighting_age=0.0)
    assert seeker.state == TRACK


def test_a_search_step_the_corners_cannot_sweep_is_not_started():
    # Walls 0.33 m off both flanks: a pivot either way would strike them.
    ys = np.linspace(-0.6, 0.6, 40)
    pts = np.vstack((np.column_stack((ys, np.full(40, 0.33))),
                     np.column_stack((ys, np.full(40, -0.33)))))
    seeker = MarkerSeeker()
    for _ in range(10):
        d = seeker.update(pts, 0.1, yaw=0.0)
        assert d.angular == 0.0 or seeker._unstick > 0.0
    assert seeker._unstick > 0.0 or 'making room' in seeker.status


def test_arrival_distance_is_beyond_where_the_planner_halts_for_the_stand():
    cfg = PlannerConfig()
    halt_at = (cfg.stop_distance + cfg.length / 2.0 + cfg.front_extra
               + cfg.margin)
    assert SeekConfig().arrive_distance > halt_at


# -------------------------------------------------- seek, closed loop
def _visible(pose, marker, segments, hfov=math.radians(66), max_range=6.0):
    """Simulated camera: in the field of view, in range, not hidden."""
    x, y, yaw = pose
    cam = (x + 0.275 * math.cos(yaw), y + 0.275 * math.sin(yaw))
    dx, dy = marker[0] - cam[0], marker[1] - cam[1]
    rng = math.hypot(dx, dy)
    rel = normalise_angle(math.atan2(dy, dx) - yaw)
    if rng > max_range or abs(rel) > hfov / 2.0:
        return None
    for x1, y1, x2, y2 in segments:
        den = (dx * (y2 - y1) - dy * (x2 - x1))
        if abs(den) < 1e-12:
            continue
        t = ((x1 - cam[0]) * (y2 - y1) - (y1 - cam[1]) * (x2 - x1)) / den
        u = ((x1 - cam[0]) * dy - (y1 - cam[1]) * dx) / den
        if 0.0 < t < 0.97 and 0.0 <= u <= 1.0:
            return None
    bx, by = marker[0] - x, marker[1] - y
    lx = bx * math.cos(yaw) + by * math.sin(yaw)
    ly = -bx * math.sin(yaw) + by * math.cos(yaw)
    return _S(math.atan2(ly, lx), math.hypot(lx, ly))


def seek_run(segments, marker, start, steps=1500, dt=0.1, use_imu=True):
    seeker = MarkerSeeker()
    pose = start
    collided = False
    forward_while_searching = 0.0
    for _ in range(steps):
        ranges, amin, inc = cast_scan(pose, segments)
        pts = scan_to_body_points(ranges, amin, inc)
        s = _visible(pose, marker, segments)
        d = seeker.update(pts, dt, yaw=pose[2] if use_imu else None,
                          sighting=s, sighting_age=0.05 if s else None)
        if seeker.state == SEARCH:
            forward_while_searching += max(0.0, d.linear) * dt
        x, y, yaw = pose
        v, w = d.linear, d.angular
        if abs(w) < 1e-9:
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
        else:
            ny = yaw + w * dt
            x += v / w * (math.sin(ny) - math.sin(yaw))
            y -= v / w * (math.cos(ny) - math.cos(yaw))
            yaw = ny
        pose = (x, y, normalise_angle(yaw))
        if body_collides(pose, segments):
            collided = True
            break
        if seeker.state == ARRIVED:
            break
    return seeker, pose, collided, forward_while_searching


ROOM = rectangle_room(-1.5, -2.5, 7.0, 2.5)


@pytest.mark.parametrize('use_imu', [True, False])
def test_it_finds_a_marker_behind_it_and_drives_to_it(use_imu):
    marker = (5.5, 1.0)
    seeker, pose, collided, fwd = seek_run(ROOM, marker, (0.0, 0.0, math.pi),
                                           use_imu=use_imu)
    assert not collided
    assert seeker.state == ARRIVED, seeker.status
    assert math.hypot(marker[0] - pose[0], marker[1] - pose[1]) < 1.1
    assert fwd < 0.05, 'drove forward while it had no marker'


def test_it_goes_round_an_obstacle_that_hides_the_marker_on_the_way():
    boxes = box_obstacle(2.5, 0.0, 0.3, 0.6)
    marker = (5.5, 0.0)
    # Seen past the box's corner at the start; the box hides it as the rover
    # closes in, and the remembered bearing has to carry it round.
    seeker, pose, collided, fwd = seek_run(ROOM + boxes, marker,
                                           (0.0, 1.3, 0.0), steps=2000)
    assert not collided
    assert seeker.state == ARRIVED, seeker.status
    assert fwd < 0.05


def test_a_marker_hidden_from_the_start_is_not_found_by_spinning():
    """Documents the limit of search-on-the-spot: no exploration."""
    boxes = box_obstacle(2.5, 0.0, 0.3, 0.6)
    seeker, pose, collided, fwd = seek_run(ROOM + boxes, (5.5, 0.0),
                                           (0.0, 0.0, 0.0), steps=400)
    assert not collided and seeker.state == SEARCH and fwd == 0.0


def test_with_no_marker_it_never_drives_forward():
    seeker, pose, collided, fwd = seek_run(ROOM, (50.0, 50.0),
                                           (0.0, 0.0, 0.0), steps=600)
    assert not collided and fwd == 0.0
    assert math.hypot(pose[0], pose[1]) < 0.05

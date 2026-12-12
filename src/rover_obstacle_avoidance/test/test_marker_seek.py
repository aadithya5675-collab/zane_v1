"""Marker direction finding and the seek behaviour.

Detection is tested on images rendered with a pinhole model, so the true
bearing is known. The board test and the closed-loop runs use the real
course: the LiDAR scan from the start of floor run drive 10 (2026-10-25),
where the rover could not get past the first row of blocks. None of this
proves anything about the real webcam's noise, blur or exposure, or about
wheel slip.
"""
import math

import cv2
import numpy as np
import pytest

from course_sim import load_course, run, solids, surfaces
from rover_obstacle_avoidance.aruco_target import MarkerLocator
from rover_obstacle_avoidance.local_planner import PlannerConfig
from rover_obstacle_avoidance.marker_seek import (ARRIVED, BACKUP, DRIVE,
                                                  LOOK, SEARCH, SIDESTEP, TURN,
                                                  WAIT, MarkerSeeker,
                                                  SeekConfig, Sighting,
                                                  find_board)
from rover_obstacle_avoidance.rover_geometry import Footprint, normalise_angle
from rover_obstacle_avoidance.scan_geometry import (free_distance,
                                                    lane_obstruction,
                                                    pivot_clearance)
from sim_world import (body_collides, box_obstacle, cast_scan,
                       rectangle_room, scan_to_body_points)

W, H = 1280, 720
FX = 980.0
SIZE = 0.18


@pytest.fixture(autouse=True)
def _cruise_012(monkeypatch):
    """These tests' distances and timings were written for a 0.12 m/s cruise;
    the rover's default is 0.30 since 2026-12-11. Pin 0.12 unless a test sets it."""
    original = PlannerConfig.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if 'forward_speed' not in kwargs:
            self.forward_speed = 0.12
    monkeypatch.setattr(PlannerConfig, '__init__', init)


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


# ------------------------------------------------------------- direction
@pytest.mark.parametrize('x,y', [(2.0, 0.0), (2.0, 0.6), (3.0, -0.9),
                                 (1.2, 0.3), (5.0, 1.0)])
def test_the_bearing_of_a_rendered_marker(x, y):
    loc = MarkerLocator(fx=FX, camera_x=0.0)
    s = loc.locate(render(x, y))
    assert s is not None
    assert math.degrees(s.bearing) == pytest.approx(
        math.degrees(math.atan2(y, x)), abs=0.7)


def test_bearing_is_positive_to_the_left():
    loc = MarkerLocator(fx=FX, camera_x=0.0)
    assert loc.locate(render(2.0, 0.5)).bearing > 0.0
    assert loc.locate(render(2.0, -0.5)).bearing < 0.0


def test_a_sighting_is_a_line_of_sight_with_no_distance():
    """Operator, 2026-10-25: never use the camera to detect distance."""
    loc = MarkerLocator(fx=FX, camera_x=0.30, camera_y=0.02)
    s = loc.locate(render(2.0, 0.4))
    assert s.origin == (0.30, 0.02)
    for name in ('distance', 'x', 'y'):
        assert not hasattr(s, name)


def test_the_camera_yaw_turns_the_line_of_sight():
    straight = MarkerLocator(fx=FX).locate(render(2.0, 0.4))
    turned = MarkerLocator(fx=FX, camera_yaw_deg=10.0).locate(
        render(2.0, 0.4))
    assert turned.bearing - straight.bearing == pytest.approx(
        math.radians(10.0), abs=1e-6)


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


# ---------------------------------------------------------------- board
POINTS, MARKER = load_course()


def _width(group):
    return max(math.hypot(*(a - b)) for a in group for b in group)


def test_on_the_real_course_the_board_is_wider_than_every_block():
    """Drive 10's scan: the board 0.31 m, the paver blocks 0.10-0.17 m.

    Within the course, that is: the clutter by the left wall (y 1.9 m) has
    a 0.35 m face, but it is on no line of sight to the marker.
    """
    cfg = SeekConfig()
    board, blocks = [], []
    for group in surfaces(POINTS, link=cfg.board_link):
        if len(group) < 3 or group[:, 0].min() < 0.3:
            continue
        if (np.hypot(group[:, 0], group[:, 1]).min() > 3.2
                or np.abs(group[:, 1]).min() > 1.0):
            continue
        near_marker = np.min(np.hypot(group[:, 0] - MARKER[0],
                                      group[:, 1] - MARKER[1])) < 0.05
        (board if near_marker else blocks).append(_width(group))
    blocks = [w for w in blocks if w > 0.08]
    assert len(board) == 1 and board[0] > cfg.mount_min_width + 0.05
    assert len(blocks) >= 6
    assert max(blocks) < cfg.mount_min_width - 0.03


def test_the_board_is_found_along_the_line_of_sight():
    # From past the second row, looking at the marker.
    origin = (1.9, -0.1)
    bearing = math.atan2(MARKER[1] - origin[1], MARKER[0] - origin[0])
    mask, hit = find_board(POINTS, origin, bearing)
    assert mask[hit]
    assert math.hypot(*(POINTS[hit] - MARKER)) < 0.08
    assert _width(POINTS[mask]) == pytest.approx(0.31, abs=0.03)


def test_the_board_is_found_behind_a_block_on_the_line_of_sight():
    # From the start the line of sight grazes a second-row block first: the
    # camera sees over it, the LiDAR does not. The block is passed over and
    # the board behind it found, so where the marker is is known from the
    # start (drive 12 only learned it after a wedge and a back-off).
    bearing = math.atan2(MARKER[1], MARKER[0] - 0.30)
    mask, hit = find_board(POINTS, (0.30, 0.0), bearing)
    assert math.hypot(*(POINTS[hit] - MARKER)) < 0.08
    assert _width(POINTS[mask]) == pytest.approx(0.31, abs=0.03)
    assert POINTS[mask][:, 0].min() > 2.5, 'the block is not part of it'


def test_nothing_on_the_line_of_sight_is_no_board():
    right_only = POINTS[POINTS[:, 1] < -0.5]
    assert find_board(right_only, (0.0, 0.0), math.radians(10.0)) is None
    assert find_board(np.empty((0, 2)), (0.0, 0.0), 0.0) is None


# ------------------------------------------------------ lanes and turns
def test_lane_obstruction_names_the_point_that_ends_the_lane():
    fp = Footprint(0.42, 0.46, 0.0, front_extra=0.09)
    pts = np.array([[1.0, 0.1], [0.8, -0.2], [2.0, 0.0], [0.1, 0.7]])
    lane, index = lane_obstruction(pts, fp)
    assert index == 1
    assert lane == pytest.approx(0.8 - 0.30)
    assert lane == free_distance(pts, fp)
    assert lane_obstruction(pts, fp, heading=math.pi / 2, limit=3.0) == (
        pytest.approx(0.7 - 0.30), 3)
    assert lane_obstruction(np.empty((0, 2)), fp, limit=2.0) == (2.0, None)


def test_lane_clearance_grows_with_distance_ahead_of_the_bucket():
    # A straight drive wanders off its line in proportion to how far it
    # goes: no extra width at the bucket, the full 2 cm a metre on, none
    # beside the body (driving straight never brings the flank nearer).
    fp = Footprint(0.42, 0.46, 0.0, front_extra=0.09)
    one_cm_out = 0.23 + 0.01
    beside = np.array([[0.15, one_cm_out]])
    near = np.array([[0.30 + 0.20, one_cm_out]])      # band 4 mm here
    far = np.array([[0.30 + 0.80, one_cm_out]])       # band 16 mm here
    for pts in (beside, near):
        assert lane_obstruction(pts, fp, limit=3.0, clearance=0.02) == (
            3.0, None)
    lane, index = lane_obstruction(far, fp, limit=3.0, clearance=0.02)
    assert index == 0 and lane == pytest.approx(0.80)
    assert lane_obstruction(far, fp, limit=3.0) == (3.0, None)


def test_drive11_row2_it_goes_a_little_left_through_the_gap():
    """Drive 11, after row 2: facing the marker, the right-hand block's
    corner 3 cm inside the path. The planner had only one plan, 70 deg right
    for 1.1 m round the far side of two blocks, because the extra lane
    width blocked every move left out of the 53 cm gap. It must go a little
    left through the gap. At zero margin, as on that drive: with the 3 cm
    margin (2026-11-05) the 53 cm gap, 3.5 cm a side, no longer fits."""
    import json
    import os
    with open(os.path.join(os.path.dirname(__file__), 'data',
                           'drive11_row2.json')) as handle:
        data = json.load(handle)
    pts = np.asarray(data['points'])
    sight = Sighting(data['sight_bearing'], data['sight_origin'])
    seeker = MarkerSeeker(PlannerConfig(margin=0.0))
    for _ in range(5):
        d = seeker.update(pts, 0.1, yaw=0.0, sighting=sight,
                          sighting_age=0.05)
        if seeker._leg is not None:
            break
    leg = seeker._leg
    assert leg is not None, d
    alpha = math.degrees(normalise_angle(leg.heading - seeker.target))
    assert 0.0 < alpha <= 30.0, alpha
    assert leg.length <= 0.6


def test_pivot_clearance_stops_where_a_corner_would_hit():
    fp = Footprint(0.42, 0.46, 0.0, front_extra=0.09)
    # A post 4 cm off the left side near the front: turning left swings the
    # side into it within about ten degrees, turning right swings it away.
    post = np.array([[0.20, 0.27]])
    assert not fp.contains(post).any()
    assert pivot_clearance(post, fp, -1.0) == pytest.approx(1.0)
    assert pivot_clearance(post, fp, 1.0) < 0.2


# ------------------------------------------------------------ open loop
EMPTY = np.empty((0, 2))


def _step(seeker, yaw, points=EMPTY, sighting=None, age=0.05, n=1, dt=0.1):
    """Run ``n`` cycles; the rover turns as commanded. Returns yaw, last."""
    decision = None
    for _ in range(n):
        decision = seeker.update(points, dt, yaw=yaw, sighting=sighting,
                                 sighting_age=age if sighting else None)
        yaw = normalise_angle(yaw + decision.angular * dt)
    return yaw, decision


def test_without_a_gyro_heading_it_holds_still():
    seeker = MarkerSeeker()
    for _ in range(20):
        d = seeker.update(EMPTY, 0.1, yaw=None, sighting=Sighting(0.3),
                          sighting_age=0.05)
        assert d.is_stop and d.state == WAIT


def test_it_searches_by_turning_on_the_spot_and_looking():
    seeker = MarkerSeeker()
    yaw, actions = 0.0, []
    for _ in range(120):
        yaw, d = _step(seeker, yaw)
        assert d.linear == 0.0, 'searching must never drive forward'
        actions.append(d.action)
    assert seeker.state == SEARCH and seeker.target is None
    assert 'LOOK' in actions and 'SEARCH_LEFT' in actions


def test_a_late_camera_is_waited_for_before_the_first_search_turn():
    seeker = MarkerSeeker()
    yaw = 0.0
    for _ in range(20):             # 2 s: gyro up, camera not yet
        yaw, d = _step(seeker, yaw)
        assert d.angular == 0.0
    seeker.update(EMPTY, 0.1, yaw=yaw, sighting=Sighting(0.2),
                  sighting_age=0.05)
    assert seeker.target == pytest.approx(0.2, abs=1e-6)
    assert yaw == 0.0, 'it turned away before the camera had a look'


def test_a_full_fruitless_turn_rests_then_tries_again():
    # The old search, with the gyro-0 fallback switched off.
    seeker = MarkerSeeker(seek_config=SeekConfig(search_rest=2.0,
                                                  search_then_heading=False))
    yaw, turned, rested = 0.0, 0.0, False
    for _ in range(700):
        before = yaw
        yaw, _ = _step(seeker, yaw)
        turned += abs(normalise_angle(yaw - before))
        rested = rested or 'full turn' in seeker.status
    assert rested and turned > 2.0 * math.pi


def test_the_target_is_the_gyro_heading_plus_the_bearing():
    seeker = MarkerSeeker()
    _step(seeker, 0.30, n=3)
    _step(seeker, 0.30, sighting=Sighting(0.20), n=2)
    assert seeker.target == pytest.approx(0.50, abs=1e-6)


def _looking(seeker, yaw, world, points=EMPTY, n=1):
    """Cycles with the marker in view at world heading ``world``."""
    decision = None
    for _ in range(n):
        decision = seeker.update(
            points, 0.1, yaw=yaw,
            sighting=Sighting(normalise_angle(world - yaw)),
            sighting_age=0.05)
        yaw = normalise_angle(yaw + decision.angular * 0.1)
    return yaw, decision


def test_once_seen_it_never_searches_again():
    # Never seen again: it faces and drives the remembered heading, looks
    # round once when that keeps showing nothing (LOOK, not the first-time
    # SEARCH), and comes back to the remembered heading.
    seeker = MarkerSeeker()
    yaw, _ = _looking(seeker, 0.0, 1.0, n=4)
    assert seeker.target == pytest.approx(1.0, abs=1e-6)
    looks = 0
    previous = None
    for _ in range(400):
        yaw, d = _step(seeker, yaw)
        assert d.state != SEARCH
        looks += d.state == LOOK and previous != LOOK
        previous = d.state
    assert looks == 1
    assert seeker.target == pytest.approx(1.0, abs=1e-6), \
        'the remembered heading must not move'
    assert abs(normalise_angle(yaw - 1.0)) < 0.06, 'it turned to face it'


def test_a_sighting_is_paired_with_the_heading_when_it_was_taken():
    # Frame taken at yaw 0.0 with the marker 0.2 rad left; the rover has
    # since turned to 0.1. The marker is still at 0.2 in the world.
    seeker = MarkerSeeker()
    _step(seeker, 0.0, n=4)
    seeker.update(EMPTY, 0.1, yaw=0.05)
    seeker.update(EMPTY, 0.1, yaw=0.10)
    # Turning at 0.5 rad/s is too fast to trust a frame; slow down first.
    for _ in range(5):
        seeker.update(EMPTY, 0.1, yaw=0.10)
    seeker.update(EMPTY, 0.1, yaw=0.10, sighting=Sighting(0.10),
                  sighting_age=0.25)
    assert seeker.target == pytest.approx(0.20, abs=0.01)


def test_a_turn_that_does_not_move_is_given_up_quickly():
    # Wheels that will not break free: the gyro never moves.
    seeker = MarkerSeeker()
    longest = run_length = 0
    for _ in range(80):
        d = seeker.update(EMPTY, 0.1, yaw=0.0, sighting=Sighting(0.3),
                          sighting_age=0.05)
        run_length = run_length + 1 if d.angular else 0
        longest = max(longest, run_length)
    assert 0 < longest <= 16, longest


def test_turns_never_command_less_than_the_rover_turns_at():
    # Drive 11: 0.22 rad/s turned it at 2 deg/s; under 0.33 it crawls.
    cfg = SeekConfig()
    seeker = MarkerSeeker()
    yaw = 0.0
    commands = []
    for _ in range(40):
        d = seeker.update(EMPTY, 0.1, yaw=yaw, sighting=Sighting(
            normalise_angle(0.25 - yaw)), sighting_age=0.05)
        if d.angular:
            commands.append(abs(d.angular))
        yaw = normalise_angle(yaw + d.angular * 0.1)
    assert commands and min(commands) >= cfg.turn_min_rate - 1e-9


def test_a_turn_the_gyro_says_is_not_moving_pushes_harder():
    # A small turn, so the command sits on the floor; the gyro never moves.
    seeker = MarkerSeeker()
    commands = []
    for _ in range(16):
        d = seeker.update(EMPTY, 0.1, yaw=0.0, sighting=Sighting(0.12),
                          sighting_age=0.05)
        commands.append(abs(d.angular))
    turning = [c for c in commands if c]
    assert turning[-1] > turning[0] + 0.03, commands


def test_frames_taken_while_turning_fast_are_not_used():
    seeker = MarkerSeeker()
    yaw = 0.0
    for _ in range(4):
        seeker.update(EMPTY, 0.1, yaw=yaw)
    for _ in range(5):
        yaw += 0.06              # 0.6 rad/s
        seeker.update(EMPTY, 0.1, yaw=yaw, sighting=Sighting(0.3),
                      sighting_age=0.05)
    assert seeker.target is None


def test_the_board_corrects_for_the_camera_being_ahead_of_the_centre():
    # Board 1.0 m ahead of the camera and 0.4 m left of the line straight
    # ahead. Seen from the camera at x=0.3 the bearing is atan(0.4/1.0); from
    # the turning centre it is atan(0.4/1.3), and that is what to turn by.
    board = np.array([[1.3, 0.4 + dy] for dy in np.linspace(-0.17, 0.17, 35)])
    seeker = MarkerSeeker()
    _step(seeker, 0.0, board, n=3)
    _step(seeker, 0.0, board, sighting=Sighting(math.atan2(0.4, 1.0),
                                               (0.30, 0.0)), n=1)
    assert seeker.target == pytest.approx(math.atan2(0.4, 1.3), abs=0.01)


BOARD_15 = np.array([[1.5, dy] for dy in np.linspace(-0.16, 0.16, 33)])


def _see_board_ahead(seeker, n=4):
    for _ in range(n):
        seeker.update(BOARD_15, 0.1, yaw=0.0,
                      sighting=Sighting(0.0, (0.30, 0.0)), sighting_age=0.05)


def test_the_board_is_remembered_where_it_is_not_just_its_heading():
    # Sim, 2026-10-25: after a 0.85 m sidestep near the marker the heading
    # alone pointed past it, and the rover drove on for metres.
    seeker = MarkerSeeker()
    _see_board_ahead(seeker)
    assert seeker._marker_xy == pytest.approx((1.5, 0.0), abs=0.03)
    seeker._pose = [0.0, 1.0]       # as if it had moved 1 m to the left
    seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker.target == pytest.approx(math.atan2(-1.0, 1.5), abs=0.02)


def test_position_is_dead_reckoned_from_the_commands_and_the_gyro():
    seeker, yaw, d = _facing_target(EMPTY)
    assert d.state == DRIVE
    start = list(seeker._pose)
    for _ in range(10):
        seeker.update(EMPTY, 0.1, yaw=0.0)
    assert seeker._pose[0] - start[0] == pytest.approx(0.12, abs=0.013)
    assert seeker._pose[1] == pytest.approx(start[1], abs=1e-9)


def test_a_line_of_sight_away_from_the_remembered_board_forgets_it():
    seeker = MarkerSeeker()
    _see_board_ahead(seeker)
    assert seeker._marker_xy is not None
    seeker.update(EMPTY, 0.1, yaw=0.0, sighting=Sighting(0.4, (0.30, 0.0)),
                  sighting_age=0.05)
    assert seeker._marker_xy is None
    assert seeker.target == pytest.approx(0.4, abs=0.01)


def _block(cx, cy, half_x=0.05, half_y=0.07, step=0.01):
    """Scan points on the faces of a block (all four sides)."""
    xs = np.arange(cx - half_x, cx + half_x + 1e-9, step)
    ys = np.arange(cy - half_y, cy + half_y + 1e-9, step)
    return np.vstack([np.column_stack((xs, np.full_like(xs, cy - half_y))),
                      np.column_stack((xs, np.full_like(xs, cy + half_y))),
                      np.column_stack((np.full_like(ys, cx - half_x), ys)),
                      np.column_stack((np.full_like(ys, cx + half_x), ys))])


def _facing_target(points, steps=6):
    """A seeker that has seen the marker dead ahead (world heading 0)."""
    seeker = MarkerSeeker()
    yaw, d = _looking(seeker, 0.0, 0.0, points, n=steps)
    return seeker, yaw, d


def test_a_clear_lane_is_driven_straight_along_the_target():
    seeker, yaw, d = _facing_target(EMPTY)
    assert d.state == DRIVE and d.linear > 0.0 and d.angular == 0.0


def test_drifting_off_the_heading_stops_and_turns_back():
    seeker, yaw, d = _facing_target(EMPTY)
    assert d.state == DRIVE
    _, d = _step(seeker, yaw + 0.15)
    assert d.is_stop
    for _ in range(10):
        _, d = _step(seeker, yaw + 0.15)
        if d.angular:
            break
    assert d.angular < 0.0, 'turns back right towards the target'


def test_a_block_in_the_way_gets_a_sidestep_with_the_exact_body():
    block = _block(0.75, 0.0)
    seeker, yaw, d = _facing_target(block, steps=5)
    leg = seeker._leg
    assert leg is not None, d
    alpha = normalise_angle(leg.heading - seeker.target)
    assert 0.1 < abs(alpha) < 1.4
    # Check the plan with the exact body: the turn out, the leg, the turn
    # back, and the lane to the target past the block.
    fp = seeker.footprint
    assert pivot_clearance(block, fp, alpha) >= abs(alpha) - 0.05
    assert free_distance(block, fp, heading=alpha) >= leg.length
    end = leg.length * np.array([math.cos(alpha), math.sin(alpha)])
    local = block - end
    assert not fp.collides(local, (0.0, 0.0, alpha))
    assert not fp.collides(local, (0.0, 0.0, 0.0))
    lane = free_distance(local, fp, heading=0.0, limit=3.0)
    assert lane > 0.75 - leg.length * math.cos(alpha) - 0.30


def test_the_board_ahead_is_arrived_at_not_avoided():
    # 13 cm from the bucket: inside arrive_gap, and well inside
    # stop_distance, where anything that is not the board means stop.
    board = np.array([[0.30 + 0.13, dy]
                      for dy in np.linspace(-0.16, 0.16, 33)])
    seeker, yaw, d = _facing_target(board)
    assert d.state == ARRIVED and d.is_stop


def test_the_board_further_off_is_driven_up_to():
    board = np.array([[0.30 + 0.25, dy]
                      for dy in np.linspace(-0.16, 0.16, 33)])
    seeker, yaw, d = _facing_target(board)
    assert d.state == DRIVE and d.linear > 0.0


def _world_board(yaw, distance, centre_y=0.0, half=0.16):
    """A board fixed in the world, as the rover sees it after turning."""
    pts = np.array([[distance, centre_y + dy]
                    for dy in np.linspace(-half, half, 33)])
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.column_stack((c * pts[:, 0] - s * pts[:, 1],
                            s * pts[:, 0] + c * pts[:, 1]))


def test_it_stops_facing_the_marker():
    """Operator, drive 13: when it stops, the front must face the marker.
    Arriving off-centre, it turns to face it before holding still."""
    marker_world = math.radians(4.5)
    seeker = MarkerSeeker()
    yaw = 0.0
    for _ in range(80):
        board = _world_board(yaw, 0.30 + 0.12, centre_y=0.035)
        sight = Sighting(normalise_angle(marker_world - yaw))
        d = seeker.update(board, 0.1, yaw=yaw, sighting=sight,
                          sighting_age=0.05)
        yaw = normalise_angle(yaw + d.angular * 0.1)
        if d.state == ARRIVED:
            break
    assert d.state == ARRIVED, d
    assert abs(math.degrees(normalise_angle(seeker.target - yaw))) <= 3.0


def test_a_remembered_marker_that_is_not_there_is_looked_for():
    """Drive 13: after a long detour the remembered position was 90 deg off
    and it drove on it, the marker beside it, until time ran out."""
    seeker = MarkerSeeker()
    yaw, _ = _looking(seeker, 0.0, 0.0, n=4)
    states = []
    for _ in range(200):                # 20 s, never seen again
        yaw, d = _step(seeker, yaw)
        states.append(d.state)
        if d.state == LOOK and d.angular:
            break
    assert LOOK in states, sorted(set(states))
    assert DRIVE in states, 'it drove on memory first'
    # A sighting during a look ends it.
    for _ in range(40):
        yaw, d = _looking(seeker, yaw, 0.0)
        if d.state != LOOK:
            break
    assert d.state != LOOK and seeker._clock - seeker._last_seen < 1.0


def test_no_look_round_when_the_board_is_right_there():
    # Close up the camera loses the marker; the LiDAR still sees its board
    # along the remembered heading, so the memory is trusted.
    board = _world_board(0.0, 0.30 + 0.30)
    seeker = MarkerSeeker()
    yaw, _ = _looking(seeker, 0.0, 0.0, board, n=4)
    for _ in range(160):
        d = seeker.update(board, 0.1, yaw=0.0)
        assert d.state != LOOK


def test_a_block_as_close_as_the_board_would_be_is_not_arrival():
    block = _block(0.30 + 0.15 + 0.06, 0.0)
    seeker, yaw, d = _facing_target(block)
    assert seeker.state != ARRIVED


def test_it_does_not_reverse_when_it_can_go_round():
    block = _block(0.70, 0.0)
    seeker = MarkerSeeker()
    yaw, states = 0.0, []
    for _ in range(100):
        yaw, d = _looking(seeker, yaw, 0.0, block)
        states.append(d.state)
        assert d.linear >= 0.0
    assert BACKUP not in states and SIDESTEP in states


def test_it_backs_off_only_when_boxed_in():
    # Blocks 0.2 m ahead with gaps too narrow to pass, walls 0.1 m off both
    # sides so the corners cannot swing: no forward move, no turn.
    blocks = np.vstack([_block(0.57, y, half_y=0.07)
                        for y in np.arange(-0.63, 0.64, 0.21)])
    walls = np.vstack(
        [blocks,
         np.column_stack((np.linspace(-0.2, 0.52, 40), np.full(40, 0.33))),
         np.column_stack((np.linspace(-0.2, 0.52, 40), np.full(40, -0.33)))])
    seeker, yaw, d = _facing_target(walls, steps=5)
    seen = set()
    for _ in range(40):
        yaw, d = _step(seeker, yaw, walls)
        seen.add(d.state)
    assert BACKUP in seen


# ---------------------------------------------------------- closed loop
SEGMENTS = solids(POINTS)


def _sidestep_sides(result):
    """Which side each planned sidestep went, in order."""
    sides, last = [], None
    for d in result.decisions:
        if d.action.startswith('TURN') and d.reason.startswith('sidestep '):
            plan = d.reason.split(':')[0]
            if plan != last:
                sides.append('left' if ' left ' in plan else 'right')
            last = plan
        elif d.state != 'TURN':
            last = None
    return sides


def test_it_gets_through_the_drive10_course():
    """The run the old planner failed: three rows, marker at the end."""
    seeker = MarkerSeeker()
    result = run(seeker, SEGMENTS, MARKER)
    assert not result.collided
    assert result.arrived, seeker.status
    assert result.gap_to(MARKER) < 0.30
    assert len(result.decisions) * 0.1 < 60.0
    sides = _sidestep_sides(result)
    # The operator's account: a little right past row 1, left past row 2.
    assert sides[:2] == ['right', 'left'], sides
    assert BACKUP not in result.states


@pytest.mark.parametrize('start,seed,lag,drift', [
    ((0.0, 0.08, 0.0), 2, 0.25, -2.0),
    ((0.0, -0.06, math.radians(-8)), 3, 0.10, 2.0),
    ((-0.10, 0.0, math.radians(10)), 4, 0.15, 1.0),
    # Both drove off past the marker on a stale heading before the board's
    # position was remembered.
    ((0.0, -0.05, 0.0), 3, 0.10, 2.0),
    ((0.0, 0.08, math.radians(-10)), 1, 0.15, 1.0),
])
def test_the_course_from_other_starts(start, seed, lag, drift):
    seeker = MarkerSeeker()
    result = run(seeker, SEGMENTS, MARKER, start=start, seed=seed, lag=lag,
                 drift=math.radians(drift))
    assert not result.collided
    assert result.arrived, seeker.status
    assert result.gap_to(MARKER) < 0.30


@pytest.mark.parametrize('course', ['drive10', 'drive12'])
@pytest.mark.parametrize('speed_scale', [1.0, 0.575])
def test_the_real_courses_with_lidar_odometry(course, speed_scale):
    """seek_lidar_odometry (the rover's setting): position and sidestep legs
    from scan matching. 0.575 = 2026-11-06's tired battery (0.069 m/s for
    0.12 commanded), where legs counted by the command came up short: on
    drive 10 a back-off and an extra sidestep, on drive 12 nine sidesteps."""
    if course == 'drive10':
        segments, marker = SEGMENTS, MARKER
    else:
        points, marker = load_course('drive12_start.json')
        segments = solids(points)
    seeker = MarkerSeeker(seek_config=SeekConfig(lidar_odometry=True))
    result = run(seeker, segments, marker, speed_scale=speed_scale, steps=2000)
    assert not result.collided
    assert result.arrived, seeker.status
    assert result.gap_to(marker) < 0.30
    assert BACKUP not in result.states


def test_it_gets_through_the_drive12_course():
    """Drive 12's start: wedged at row 2 on a stale heading, backed off and
    reached the board side-on. With the board found behind the row-2 block
    from the start: one left sidestep past row 2, no backing off."""
    points, marker = load_course('drive12_start.json')
    seeker = MarkerSeeker()
    result = run(seeker, solids(points), marker)
    assert not result.collided
    assert result.arrived, seeker.status
    assert result.gap_to(marker) < 0.30
    assert BACKUP not in result.states
    assert 'left' in _sidestep_sides(result)


ROOM = rectangle_room(-1.5, -2.5, 6.0, 2.5)


def _board_at(x, y, half=0.16):
    return [(x, y - half, x, y + half), (x, y + half, x + 0.03, y + half),
            (x + 0.03, y + half, x + 0.03, y - half),
            (x + 0.03, y - half, x, y - half)]


def test_it_finds_a_marker_behind_it_and_drives_to_it():
    marker = (4.0, 0.8)
    world = ROOM + _board_at(*marker) + box_obstacle(2.0, 0.4, 0.07, 0.10)
    seeker = MarkerSeeker()
    result = run(seeker, world, marker, start=(0.0, 0.0, math.pi))
    assert not result.collided
    assert result.arrived, seeker.status
    searching = [d for d in result.decisions if d.state == SEARCH]
    assert searching and all(d.linear == 0.0 for d in searching)


def test_with_no_marker_and_no_fallback_it_never_drives_forward():
    seeker = MarkerSeeker(seek_config=SeekConfig(search_then_heading=False))
    result = run(seeker, ROOM, (50.0, 50.0), steps=500)
    assert not result.collided
    assert all(d.linear == 0.0 for d in result.decisions)
    x, y, _ = result.poses[-1]
    assert math.hypot(x, y) < 0.05


def test_the_world_used_for_the_course_matches_the_scan():
    # Guard the simulator itself: from the start pose it sees what the
    # LiDAR saw, so the course is the real one.
    ranges, amin, inc = cast_scan((0.0, 0.0, 0.0), SEGMENTS)
    seen = scan_to_body_points(ranges, amin, inc)
    near = seen[np.hypot(seen[:, 0], seen[:, 1]) < 3.0]
    distance = np.min(np.hypot(near[:, None, 0] - POINTS[None, :, 0],
                               near[:, None, 1] - POINTS[None, :, 1]),
                      axis=1)
    assert np.median(distance) < 0.02
    assert not body_collides((0.0, 0.0, 0.0), SEGMENTS)


def test_seek_config_rejects_unknown_settings():
    with pytest.raises(AttributeError):
        SeekConfig(arrive_distance=1.0)
    assert PlannerConfig().margin == 0.03      # operator, 2026-11-05


# ------------------------------------------- no marker: gyro 0 (2026-11-05)
def test_with_no_marker_a_full_turn_then_it_heads_for_gyro_zero():
    """The operator's rule: the marker may not be in sight from the start.
    One full turn looking, then drive along gyro 0 (the start heading),
    still looking -- and never 'arrive' anywhere on it."""
    seeker = MarkerSeeker()
    result = run(seeker, ROOM, (50.0, 50.0), steps=900)
    assert not result.collided
    assert not result.arrived
    driving = [(d, pose) for d, pose in zip(result.decisions, result.poses)
               if d.state == DRIVE and d.linear > 0.0]
    assert driving, 'it never drove'
    assert seeker.heading_only and seeker.target == pytest.approx(0.0)
    for _, pose in driving:
        assert abs(normalise_angle(pose[2])) < math.radians(12)
    x, y, _ = result.poses[-1]
    assert x > 1.0, 'it should have made way along gyro 0'


def test_a_sighting_takes_over_from_the_fallback_heading():
    seeker = MarkerSeeker()
    yaw = 0.0
    for _ in range(900):
        yaw, _ = _step(seeker, yaw)
        if seeker.heading_only:
            break
    assert seeker.heading_only
    _step(seeker, yaw, sighting=Sighting(0.4), n=2)
    assert not seeker.heading_only
    assert seeker.target == pytest.approx(normalise_angle(yaw + 0.4), abs=0.05)


def test_wedged_against_a_wall_it_gets_out_on_the_fallback_heading():
    """Arena sim, seed 57039: the search drifted the rover parallel to the
    start-zone wall, 5 cm off its side, where no search step fits either
    way; the old search stopped there for good. With a heading to go for
    (gyro 0 after the search; here 70 deg to the left, the wall on the
    right) the sidestep planner turns as little as fits and drives out."""
    wall = [(-1.5, -0.283, 4.0, -0.283)]
    world = ROOM + wall
    seeker = MarkerSeeker(seek_config=SeekConfig(fallback_heading=1.2,
                                                 first_look=0.5))
    assert not seeker._can_turn(_scan_of(world), 0.52)
    assert not seeker._can_turn(_scan_of(world), -0.52)
    result = run(seeker, world, (50.0, 50.0), steps=600)
    assert not result.collided
    assert BACKUP not in result.states
    assert any('no room to turn' in d.reason for d in result.decisions)
    headings = [pose[2] for d, pose in zip(result.decisions, result.poses)
                if d.state == DRIVE and d.linear > 0.0]
    assert headings and abs(normalise_angle(headings[-1] - 1.2)) < math.radians(12)
    assert result.poses[-1][1] > 1.0, 'it should have left the wall'


def test_the_wiggle_turns_only_as_far_as_fits_then_drives_a_short_leg():
    """The last forward move before backing off: parallel to a wall 5 cm
    off the right side, the goal far to the left. A left turn fits until the
    rear corner meets the wall (about 19 deg); that much, then a short leg."""
    world = ROOM + [(-1.5, -0.313, 4.0, -0.313)]   # 5 cm off the side + margin
    points = _scan_of(world)
    seeker = MarkerSeeker()
    seeker.update(points, 0.1, yaw=0.0)
    decision = seeker._wiggle(points, 1.2, 0.0)
    assert decision is not None and decision.state == TURN
    leg = seeker._leg
    cfg = seeker.config
    assert cfg.wiggle_min_angle <= leg.heading < math.radians(20)
    assert 0.10 <= leg.length <= cfg.wiggle_leg
    assert 'wedged' in decision.reason


def _scan_of(world, pose=(0.0, 0.0, 0.0)):
    ranges, amin, inc = cast_scan(pose, world)
    return scan_to_body_points(ranges, amin, inc)

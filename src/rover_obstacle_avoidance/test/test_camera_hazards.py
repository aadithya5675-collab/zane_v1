"""Camera hazards: ground projection and the hazard memory (pure Python)."""
import math

import numpy as np
import pytest

from rover_obstacle_avoidance.camera_ground import CameraGround
from rover_obstacle_avoidance.hazard_memory import HazardMemory

# the simulated webcam: 1280 x 720, fx 690, 0.30 m ahead, 0.22 m up, 10 deg up
CAM = dict(fx=690.0, fy=690.0, cx=640.0, cy=360.0, height=0.22,
           pitch_up=math.radians(10.0), x=0.30)


def test_a_ground_point_projects_and_comes_back():
    cam = CameraGround(**CAM)
    for gx, gy in ((1.2, 0.0), (2.0, 0.5), (1.5, -0.6)):
        u, v = cam.project((gx, gy, 0.0))
        back = cam.ground(u, v)
        assert back == pytest.approx((gx, gy), abs=1e-6)


def test_pixels_above_the_horizon_are_not_on_the_ground():
    cam = CameraGround(**CAM)
    assert cam.ground(640, 0) is None          # top of the frame looks up
    assert cam.ground(640, 719) is not None    # bottom looks down at the sand


def test_the_frame_bottom_is_about_70_cm_ahead():
    gx, _ = CameraGround(**CAM).ground(640, 719)
    assert 0.9 < gx < 1.2                       # 0.30 camera offset + ~0.7


def test_a_crater_box_gives_a_ring_on_the_ground():
    cam = CameraGround(**CAM)
    centre, radius = np.array([1.8, 0.2]), 0.2
    rim = [(centre[0] + radius * math.cos(t), centre[1] + radius * math.sin(t), 0.0)
           for t in np.linspace(0, 2 * math.pi, 64)]
    pix = np.array([cam.project(p) for p in rim])
    box = (pix[:, 0].min(), pix[:, 1].min(), pix[:, 0].max(), pix[:, 1].max())
    ring = cam.box_points(box, 'crater')
    assert len(ring) >= 12
    assert np.mean(ring, axis=0) == pytest.approx(centre, abs=0.05)
    r = np.hypot(*(ring - centre).T)
    assert 0.12 < r.min() and r.max() < 0.3


def test_memory_keeps_a_hazard_where_it_was_seen():
    mem = HazardMemory()
    mem.add([[2.0, 0.0]], pose=(0.0, 0.0, 0.0), now=0.0)
    # the rover drove 1.5 m and turned left 90 deg: the hazard is now on its right
    here = mem.near((1.5, 0.0, math.pi / 2), radius=1.0)
    assert here.shape == (1, 2)
    assert here[0] == pytest.approx((0.0, -0.5), abs=0.03)


def test_memory_merges_repeats_and_forgets_old_ones():
    mem = HazardMemory(cell=0.05, max_age=10.0)
    for t in range(5):
        mem.add([[1.0, 0.0]], pose=(0.0, 0.0, 0.0), now=float(t))
    assert len(mem) == 1
    mem.forget_old(now=20.0)
    assert len(mem) == 0


def test_a_hazard_seen_in_one_frame_only_is_not_planned_around():
    mem = HazardMemory(confirm=2)
    foot = [[1.2, y] for y in (-0.05, 0.0, 0.05, 0.10)]          # one frame's foot line
    mem.add(foot, pose=(0.0, 0.0, 0.0), now=0.0)
    assert len(mem) == 4 and len(mem.near((0.0, 0.0, 0.0))) == 0  # its own cells do not count
    mem.add([[1.2, 0.03]], pose=(0.0, 0.0, 0.0), now=0.3)        # the next frame sees it again
    assert len(mem.near((0.0, 0.0, 0.0))) >= 2


def test_a_foot_that_moves_a_cell_between_frames_is_confirmed():
    mem = HazardMemory(confirm=2)
    mem.add([[1.0, 0.049]], pose=(0.0, 0.0, 0.0), now=0.0)
    mem.add([[1.0, 0.051]], pose=(0.0, 0.0, 0.0), now=0.3)       # the next cell over
    assert len(mem.near((0.0, 0.0, 0.0))) == 2


# ------------------------------------------------ closed loop with the seek
from course_sim import run  # noqa: E402
from rover_obstacle_avoidance.marker_seek import MarkerSeeker, SeekConfig  # noqa: E402
from sim_world import rectangle_room  # noqa: E402

ROOM = rectangle_room(-1.5, -2.5, 6.0, 2.5)
CRATER = (2.0, 0.0, 0.22)                    # x, y, radius: on the way, no LiDAR return


def _board_at(x, y, half=0.16):
    return [(x, y - half, x, y + half), (x, y + half, x + 0.03, y + half),
            (x + 0.03, y + half, x + 0.03, y - half),
            (x + 0.03, y - half, x, y - half)]


def _crater_camera(pose, fov=math.radians(42.0), near=0.7, far=3.0):
    """What a perfect detector reports: the crater's rim, in the body frame,
    when it is in the camera's view (0.7-3 m ahead of the camera, +-42 deg)."""
    x, y, yaw = pose
    cx, cy, r = CRATER
    c, s = math.cos(yaw), math.sin(yaw)
    bx = c * (cx - x) + s * (cy - y)
    by = -s * (cx - x) + c * (cy - y)
    ahead = bx - 0.30
    if not near <= math.hypot(ahead, by) <= far or abs(math.atan2(by, ahead)) > fov:
        return None
    t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    return np.column_stack((bx + r * np.cos(t), by + r * np.sin(t)))


def _crossed(result):
    """Did the body ever cover the crater's centre (with 5 cm to spare)?"""
    cx, cy, r = CRATER
    for x, y, yaw in result.poses:
        c, s = math.cos(yaw), math.sin(yaw)
        bx = c * (cx - x) + s * (cy - y)
        by = -s * (cx - x) + c * (cy - y)
        if -0.21 - r + 0.05 < bx < 0.30 + r - 0.05 and abs(by) < 0.23 + r - 0.05:
            return True
    return False


def test_without_camera_hazards_it_drives_through_the_crater():
    seeker = MarkerSeeker()
    result = run(seeker, ROOM + _board_at(4.0, 0.0), (4.0, 0.0),
                 camera_hazards=_crater_camera)
    assert result.arrived
    assert _crossed(result)


def test_with_camera_hazards_it_goes_round_the_crater_and_arrives():
    seeker = MarkerSeeker(seek_config=SeekConfig(camera_hazards=True))
    result = run(seeker, ROOM + _board_at(4.0, 0.0), (4.0, 0.0),
                 camera_hazards=_crater_camera)
    assert not result.collided
    assert result.arrived, seeker.status
    assert not _crossed(result)
    assert len(seeker.hazards) > 0


def test_at_the_real_rovers_speed_lidar_odometry_keeps_the_crater_in_place():
    # 2026-11-06: 0.069 m/s for 0.12 commanded, so dead reckoning runs 1.7x
    # ahead and a crater out of the frame drifts with it; scan matching
    # (seek_lidar_odometry) keeps it where it is.
    seeker = MarkerSeeker(seek_config=SeekConfig(camera_hazards=True, lidar_odometry=True))
    result = run(seeker, ROOM + _board_at(4.0, 0.0), (4.0, 0.0), speed_scale=0.575,
                 camera_hazards=_crater_camera, steps=2000)
    assert not result.collided
    assert result.arrived, seeker.status
    assert not _crossed(result)
    x, y, _ = result.poses[-1]
    assert math.hypot(seeker._pose[0] - x, seeker._pose[1] - y) < 0.15


def test_a_crater_ring_on_the_line_of_sight_is_never_the_board():
    seeker = MarkerSeeker(seek_config=SeekConfig(camera_hazards=True))
    result = run(seeker, ROOM + _board_at(4.0, 0.0), (4.0, 0.0),
                 camera_hazards=_crater_camera)
    # arrival is at the real board, not at the crater 2 m out
    x, y, _ = result.poses[-1]
    assert x > 3.0


# ----------------------------------------------------- the detector's maths
from rover_obstacle_avoidance.hazard_detector import (board_region, decode,  # noqa: E402
                                                      hazard_points, input_height,
                                                      letterbox)


def _yolo_output(boxes, nc=3, anchors=2100):
    """A YOLO11 output tensor (1, 4 + nc, anchors) holding ``boxes``:
    (cx, cy, w, h in 320 x 320 input pixels, class, score)."""
    out = np.zeros((1, 4 + nc, anchors), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


def test_decode_undoes_the_letterbox():
    # a 1280 x 720 frame letterboxed into 320: scale 0.25, 70 px bars top and bottom
    out = _yolo_output([(160, 160, 40, 20, 1, 0.9)])
    found = decode(out, 0.25, 0, 70, 1280, 720)
    assert len(found) == 1
    name, score, (u0, v0, u1, v1) = found[0]
    assert name == 'crater' and score == pytest.approx(0.9)
    assert (u0, v0, u1, v1) == pytest.approx((560, 320, 720, 400))


def test_the_rectangular_input_holds_the_frame_without_bars():
    # 1280 x 720 at 416 wide is 234 high: a 256-high input, 11 px bars, the
    # same scale as the 416 square (whose bars are 91 px)
    assert input_height(416, 1280, 720) == 256 and input_height(320, 1280, 720) == 192
    assert letterbox(1280, 720, 416, 256) == (0.325, 0, 11, 416, 234)
    assert letterbox(1280, 720, 416, 416) == (0.325, 0, 91, 416, 234)
    # a 4:3 frame is limited by the height instead
    scale, left, top, nw, nh = letterbox(640, 480, 416, 256)
    assert (nw, nh, top) == (341, 256, 0) and left == (416 - 341) // 2


def test_decode_undoes_a_rectangular_letterbox():
    out = _yolo_output([(208, 128, 52, 26, 2, 0.8)], anchors=2184)
    scale, left, top, _, _ = letterbox(1280, 720, 416, 256)
    (name, _, (u0, v0, u1, v1)), = decode(out, scale, left, top, 1280, 720)
    assert name == 'obstacle'
    assert (u0, v0, u1, v1) == pytest.approx((560, 320, 720, 400))


def test_decode_drops_weak_and_duplicate_boxes():
    out = _yolo_output([(100, 100, 40, 40, 0, 0.8), (102, 101, 40, 40, 0, 0.7),
                        (250, 200, 30, 30, 2, 0.2)])
    found = decode(out, 0.25, 0, 70, 1280, 720, conf=0.4)
    assert [f[0] for f in found] == ['rock']


def test_the_marker_board_is_not_an_obstacle():
    cam = CameraGround(**CAM)
    marker = np.array([[600, 300], [680, 300], [680, 380], [600, 380]])   # TL TR BR BL
    board = (0, 0.9, (585, 290, 695, 470))          # obstacle box round the board
    crater = (1, 0.9, (560, 500, 720, 560))
    found = [('obstacle',) + board[1:], ('crater',) + crater[1:]]
    pts = hazard_points(found, cam, marker)
    alone = hazard_points([('crater',) + crater[1:]], cam)
    assert len(pts) == len(alone)                   # only the crater is kept
    u0, u1, top = board_region(marker)
    assert u0 < 600 and u1 > 680 and top < 300


def test_a_rock_box_becomes_its_foot_on_the_ground():
    cam = CameraGround(**CAM)
    u, v = cam.project((2.0, 0.0, 0.0))
    pts = hazard_points([('rock', 0.9, (u - 40, v - 80, u + 40, v))], cam)
    assert len(pts) > 3
    assert np.median(pts[:, 0]) == pytest.approx(2.0, abs=0.02)


def test_a_rock_the_lidar_sees_is_left_to_the_lidar():
    """On drive 11-13's tight course the camera's copies of blocks closed
    3.5 cm gaps: a rock or obstacle the LiDAR already has is dropped whole;
    a crater, which the LiDAR cannot see, is kept."""
    seeker = MarkerSeeker(seek_config=SeekConfig(camera_hazards=True))
    lidar = np.array([[1.50, y] for y in np.linspace(-0.2, 0.2, 9)])   # a block face
    seeker.update(lidar, 0.1, yaw=0.0)
    block = [(1.55, -0.1), (1.55, 0.0), (1.55, 0.1)]          # the camera's view of it
    low_rock = [(2.0, 0.6), (2.0, 0.7)]                        # under the scan plane
    crater = [(1.6, 0.0), (1.7, 0.1)]                           # beside the block
    pts = block + low_rock + crater
    groups = [0, 0, 0, 1, 1, 2, 2]
    kinds = [2, 2, 2, 0, 0, 1, 1]
    for _ in range(2):                                          # two camera frames
        seeker.add_hazards(pts, groups=groups, kinds=kinds)
    kept = seeker.hazards.near((0.0, 0.0, 0.0), radius=5.0)
    assert len(kept) == 4                                        # low rock + crater
    assert not np.any(np.hypot(kept[:, 0] - 1.55, kept[:, 1]) < 0.01)

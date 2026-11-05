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


def test_a_crater_ring_on_the_line_of_sight_is_never_the_board():
    seeker = MarkerSeeker(seek_config=SeekConfig(camera_hazards=True))
    result = run(seeker, ROOM + _board_at(4.0, 0.0), (4.0, 0.0),
                 camera_hazards=_crater_camera)
    # arrival is at the real board, not at the crater 2 m out
    x, y, _ = result.poses[-1]
    assert x > 3.0

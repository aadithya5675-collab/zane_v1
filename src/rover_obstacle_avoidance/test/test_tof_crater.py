"""ToF crater check (marker_seek, tof_crater): the ToF decides there is a
crater, the camera only sizes it; flat ground never triggers."""
import math

import numpy as np

from rover_obstacle_avoidance.marker_seek import BACKUP, DRIVE, MarkerSeeker, SeekConfig

FLAT = 0.10 / math.sin(math.radians(45))      # 0.141 m


def seeker(**kw):
    cfg = SeekConfig(camera_hazards=True, camera_only_obstacles=False, skip_search=True,
                     tof_crater=True, hazard_confirm=1, **kw)
    sk = MarkerSeeker(seek_config=cfg)
    empty = np.empty((0, 2))
    for _ in range(40):                       # held still (commands not executed): learns flat
        sk.set_tof(FLAT + 0.003)
        sk.update(empty, 0.1, yaw=0.0, executed=False)
    return sk


def drive_until(sk, state, n=60):
    for _ in range(n):
        d = sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
        if sk.state == state:
            return d
    return None


def test_flat_ground_learned_and_never_a_crater():
    sk = seeker()
    assert abs(sk.tof_flat() - (FLAT + 0.003)) < 1e-6
    assert drive_until(sk, DRIVE) is not None
    for _ in range(30):
        sk.set_tof(FLAT + 0.09)               # bumps up to 9 cm
        sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    assert sk.state != BACKUP


def test_a_hole_backs_off_and_marks_a_default_crater_ahead():
    sk = seeker()
    drive_until(sk, DRIVE)
    sk.set_tof(float('nan'))                  # one glitch: not a crater
    sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    sk.set_tof(FLAT)
    sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    assert sk.state != BACKUP
    for _ in range(4):                        # no echo 4 times running: the ground fell away
        sk.set_tof(float('nan'))
        d = sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    assert sk.state == BACKUP and d.linear < 0 and 'ToF: crater' in d.reason
    pts = sk.hazards.near((sk._pose[0], sk._pose[1], 0.0))
    assert len(pts) and pts[:, 0].min() > 0.3      # ahead of the rover, past the spot


def test_the_camera_crater_at_the_spot_gives_its_size():
    sk = seeker()
    drive_until(sk, DRIVE)
    ring = [(0.45 + 0.3 * math.cos(t), 0.3 * math.sin(t)) for t in np.linspace(0, 6.28, 20)]
    sk.add_hazards(ring, groups=[0] * 20, kinds=[1] * 20)   # camera crater: not planned yet
    assert not len(sk.hazards.near((sk._pose[0], sk._pose[1], 0.0)))
    for _ in range(4):
        sk.set_tof(FLAT + 0.2)
        d = sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    assert 'camera-sized' in d.reason
    pts = sk.hazards.near((sk._pose[0], sk._pose[1], 0.0))
    assert pts[:, 1].max() - pts[:, 1].min() > 0.5           # the camera's 60 cm crater


def test_a_silent_tof_hands_craters_back_to_the_camera():
    sk = seeker()
    drive_until(sk, DRIVE)
    for _ in range(10):                       # no ToF readings for 1 s
        sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    assert not sk.tof_live()
    ring = [(0.9 + 0.3 * math.cos(t), 0.3 * math.sin(t)) for t in np.linspace(0, 6.28, 20)]
    sk.add_hazards(ring, groups=[0] * 20, kinds=[1] * 20)
    assert len(sk.hazards.near((sk._pose[0], sk._pose[1], 0.0)))   # planned round now

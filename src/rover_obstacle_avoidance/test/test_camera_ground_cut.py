"""A box cut by the frame's bottom is also placed nearer, along the same rays."""
import numpy as np

from rover_obstacle_avoidance.camera_ground import CameraGround


def test_box_cut_by_the_frame_bottom_reaches_toward_the_rover():
    g = CameraGround(690, 690, 640, 360, 0.22, x=0.215, max_range=3)
    whole = g.box_points((900, 500, 1200, 600), 'obstacle')
    cut = g.box_points((900, 500, 1200, 720), 'obstacle')
    seen = g.box_points((900, 500, 1200, 700), 'obstacle')
    assert len(whole) == len(seen) and len(cut) == 3 * len(g.box_points((900, 500, 1200, 720.0), 'obstacle')) // 3
    assert np.abs(cut[:, 1]).min() < 0.8 * np.abs(seen[:, 1]).min()   # nearer the centre line
    assert cut[:, 0].min() > 0.4                                       # still ahead of the bucket


def test_measure_reads_a_brick_at_its_size_and_distance():
    import math
    # the 2026-12-08 calibration: a 17 x 20 cm brick 1.0 m ahead, foot at row
    # 406, top at 268, 121 px wide (17 cm at ~1 m with fx 712)
    g = CameraGround(712, 712, 640, 360, 0.22, pitch_up=math.radians(-8.7))
    ahead, side, width, height = g.measure((580, 268, 701, 406))
    assert abs(ahead - 1.0) < 0.02 and abs(side) < 0.02
    assert abs(width - 0.17) < 0.02 and abs(height - 0.20) < 0.02


def test_gaps_say_whether_the_rover_fits_between():
    from rover_obstacle_avoidance.camera_ground import gaps
    # 2026-12-08 3-brick layout: 1.0 m left & middle 30 cm apart -> no
    left, mid = (1.0, 0.48, 0.17, 0.2), (1.0, 0.0, 0.17, 0.2)
    far_right = (1.0, -0.90, 0.17, 0.2)                 # 73 cm from the middle
    wide = (1.0, -1.10, 0.17, 0.2)                      # 93 cm
    (i, j, g, v), = gaps([left, mid])
    assert (i, j, v) == (0, 1, 'no') and abs(g - 0.31) < 0.01
    assert gaps([mid, far_right])[0][3] == 'tight'
    assert gaps([mid, wide])[0][3] == 'fits'
    assert gaps([mid, (0.4, -0.9, 0.17, 0.2)]) == []    # not side by side: not judged


def test_a_small_crater_box_is_marked_at_least_arena_size():
    import math
    g = CameraGround(712, 712, 640, 360, 0.22, pitch_up=math.radians(-8.7), x=0.269)
    p = g.box_points((560, 440, 700, 470), 'crater')            # arena1: the deepest patch only
    assert p[:, 1].max() - p[:, 1].min() >= 0.48 and p[:, 0].max() - p[:, 0].min() >= 0.48

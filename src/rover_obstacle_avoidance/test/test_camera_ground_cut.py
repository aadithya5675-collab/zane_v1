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

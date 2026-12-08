"""Depth Anything obstacles (depth_obstacles.py): floor line, feet, horizon."""
from rover_obstacle_avoidance.depth_obstacles import _self_check


def test_a_box_on_a_synthetic_floor_is_found_with_its_foot_and_the_horizon():
    _self_check()


def test_boxes_are_steadied_and_confirmed_over_frames():
    from rover_obstacle_avoidance.depth_obstacles import _smoother_check
    _smoother_check()

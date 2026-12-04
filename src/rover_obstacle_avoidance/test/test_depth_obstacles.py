"""Depth Anything obstacles (depth_obstacles.py): floor line, feet, horizon."""
from rover_obstacle_avoidance.depth_obstacles import _self_check


def test_a_box_on_a_synthetic_floor_is_found_with_its_foot_and_the_horizon():
    _self_check()

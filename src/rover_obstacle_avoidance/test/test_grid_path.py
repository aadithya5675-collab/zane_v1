"""Grid A* path (grid_path.py): straight in the open, a slalom past two, none boxed in."""
from rover_obstacle_avoidance.grid_path import _self_check


def test_grid_path_finds_a_slalom_and_refuses_a_box():
    _self_check()

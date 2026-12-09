"""Grid paths (grid_path.py): straight in the open, a slalom past two, a dead
end, and the oriented planner with the real footprint turning out first."""
from rover_obstacle_avoidance.grid_path import _oriented_check, _self_check


def test_grid_path_finds_a_slalom_and_stops_in_a_dead_end():
    _self_check()


def test_oriented_path_uses_the_real_footprint():
    _oriented_check()

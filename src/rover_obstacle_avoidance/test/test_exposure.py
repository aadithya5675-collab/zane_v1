"""Ground-metered exposure (exposure.py): steers toward the target, backs off clipping."""
from rover_obstacle_avoidance.exposure import _self_check


def test_exposure_settles_on_the_target_and_backs_off_clipping():
    _self_check()

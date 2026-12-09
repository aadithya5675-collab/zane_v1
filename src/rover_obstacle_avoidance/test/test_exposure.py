"""Ground-metered exposure (exposure.py): steers toward the target, backs off clipping."""
from rover_obstacle_avoidance.exposure import _self_check


def test_exposure_settles_on_the_target_and_backs_off_clipping():
    _self_check()


def test_hazard_memory_forgets_what_the_camera_now_sees_clear():
    import math
    from rover_obstacle_avoidance.hazard_memory import HazardMemory
    m = HazardMemory(confirm=1)
    view = (math.radians(25), 0.6, 1.5)
    m.add([(1.0, 0.0)], (0, 0, 0), 0.0, view)
    m.add([(2.5, 0.0)], (0, 0, 0), 0.1, view)        # out of view: kept
    m.add([], (0, 0, 0), 1, view)
    assert len(m.near((0, 0, 0))) == 2               # two misses (t 0.1, 1): still there
    m.add([], (0, 0, 0), 2, view)
    left = m.near((0, 0, 0))
    assert len(left) == 1 and left[0][0] > 2        # the in-view one is gone
    m.add([(1.0, 0.0)], (0, 0, 0), 4, view)
    m.add([], (0, 0, 0), 5, view)
    m.add([(1.0, 0.0)], (0, 0, 0), 6, view)          # seen again: misses reset
    m.add([], (0, 0, 0), 7, view)
    m.add([], (0, 0, 0), 8, view)
    assert len(m.near((0, 0, 0))) == 2


def test_a_nearer_detection_replaces_the_copy_behind_it():
    from rover_obstacle_avoidance.hazard_memory import HazardMemory
    m = HazardMemory(confirm=1)
    far = [(1.01, y) for y in (0.21, 0.30, 0.40, 0.49)]       # grid2: first read
    side = [(1.0, -0.6)]                                       # another, elsewhere
    m.add(far + side, (0, 0, 0), 0.0)
    near = [(0.67, y) for y in (0.19, 0.28, 0.38)]             # the same rock, nearer
    m.replace_behind([near], (0, 0, 0))
    m.add(near, (0, 0, 0), 1.0)
    xs = sorted(p[0] for p in m.near((0, 0, 0)))
    assert all(x < 0.8 or abs(x - 1.0) < 0.01 for x in xs)
    assert any(abs(x - 1.0) < 0.01 for x in xs)                # the one to the side stays
    assert not any(abs(x - 1.01) < 0.03 and x > 1.005 for x in xs)


def test_forgetting_ahead_keeps_what_is_behind():
    import math
    from rover_obstacle_avoidance.hazard_memory import HazardMemory
    m = HazardMemory(confirm=1)
    m.add([(1.0, 0.0), (-0.8, 0.1), (0.2, 1.0)], (0, 0, 0), 0.0)
    m.forget_ahead((0, 0, 0), math.radians(42))
    left = sorted(tuple(round(v, 1) for v in p) for p in m.near((0, 0, 0)))
    assert left == [(-0.8, 0.1), (0.2, 1.0)]

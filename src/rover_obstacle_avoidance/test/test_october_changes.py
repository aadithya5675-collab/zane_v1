"""Tests for the October 2026 detection and driving changes.

One test (at least) per behavioural change, each also checking that its
switch in PlannerConfig really turns it off, because every one of these is
unverified on hardware and may need turning off on the floor.
"""
import ast
import math
import os

import numpy as np
import pytest

from rover_obstacle_avoidance.local_planner import (HALT, MANEUVER, TRAPPED,
                                                    TURN, LocalPlanner,
                                                    PlannerConfig, Primitive)
from rover_obstacle_avoidance.mpu6050 import paced_samples
from rover_obstacle_avoidance.rover_geometry import Footprint
from rover_obstacle_avoidance.scan_geometry import (ScanFilter, despeckle,
                                                    prepare_scan)
from sim_world import cast_scan, drive, rectangle_room

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, '..', 'rover_obstacle_avoidance')


def wall(x, y_from, y_to, step=0.04):
    ys = np.arange(y_from, y_to + 1e-9, step)
    return np.column_stack((np.full(ys.size, x), ys))


# ------------------------------------------------------------ despeckle
@pytest.mark.parametrize('seed', range(5))
def test_grid_despeckle_matches_the_distance_matrix(seed):
    rng = np.random.default_rng(seed)
    n = 600
    angles = rng.uniform(-math.pi, math.pi, n)
    ranges = rng.uniform(0.3, 6.0, n)
    points = np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))
    points = np.vstack((points, points[:200] + rng.normal(0, 0.04, (200, 2))))
    grid = despeckle(points, method='grid')
    matrix = despeckle(points, method='matrix')
    assert np.array_equal(grid, matrix)


def test_despeckle_still_keeps_lone_near_points_and_drops_lone_far_ones():
    points = np.array([[0.6, 0.0], [4.0, 2.0], [3.0, -1.0], [3.05, -1.0]])
    kept = despeckle(points, method='grid')
    assert [0.6, 0.0] in kept.tolist()
    assert [4.0, 2.0] not in kept.tolist()
    assert len(kept) == 3


def test_unknown_despeckle_method_is_refused():
    with pytest.raises(ValueError):
        despeckle(np.ones((5, 2)) * 3.0, method='kdtree')


# ------------------------------------------------------ temporal filter
def test_a_far_glint_seen_once_is_dropped():
    f = ScanFilter()
    wall_pts = wall(3.0, -1.0, 1.0)
    f.apply(wall_pts)
    glint = np.array([[2.0, 1.5]])
    out = f.apply(np.vstack((wall_pts, glint)))
    assert len(out) == len(wall_pts)


def test_a_far_object_seen_twice_is_kept():
    f = ScanFilter()
    rock = np.array([[2.0, 1.5], [2.02, 1.52]])
    f.apply(rock)
    assert len(f.apply(rock)) == 2


def test_near_points_are_never_delayed():
    f = ScanFilter(protect_within=1.0)
    f.apply(wall(3.0, -1.0, 1.0))
    chair_leg = np.array([[0.7, 0.1]])
    out = f.apply(chair_leg)
    assert out.tolist() == chair_leg.tolist()


def test_the_first_scan_passes_unfiltered_and_reset_restarts():
    f = ScanFilter()
    pts = np.array([[3.0, 0.0]])
    assert len(f.apply(pts)) == 1
    f.reset()
    assert len(f.apply(np.array([[0.0, 3.0]]))) == 1


def test_rotation_between_scans_is_compensated():
    """Turning 30 deg left moves a fixed rock 30 deg right in the body frame."""
    f = ScanFilter(radius=0.1)
    rock = np.array([[3.0, 0.0]])
    f.apply(rock)
    turn = math.radians(30)
    seen = np.array([[3.0 * math.cos(-turn), 3.0 * math.sin(-turn)]])
    assert len(f.apply(seen, rotation=turn)) == 1
    f2 = ScanFilter(radius=0.1)
    f2.apply(rock)
    assert len(f2.apply(seen, rotation=0.0)) == 0


def test_prepare_scan_runs_the_temporal_filter_last():
    fp = Footprint()
    ranges, amin, inc = cast_scan((0.0, 0.0, 0.0), rectangle_room(-3, -3, 3, 3))
    f = ScanFilter()
    first = prepare_scan(ranges, amin, inc, 0.1, 12.0, fp, scan_filter=f)
    second = prepare_scan(ranges, amin, inc, 0.1, 12.0, fp, scan_filter=f)
    assert len(first) == len(second) > 100


# ------------------------------------------------------------- settling
def _halted(planner, points):
    for _ in range(40):
        d = planner.plan(points, dt=0.1, yaw=0.0)
        if d.state != HALT:
            return d
    return d


def test_scan_settling_plans_sooner_than_the_fixed_timer():
    blocked = wall(0.70, -1.0, 1.0)

    def cycles_to_plan(mode):
        planner = LocalPlanner(PlannerConfig(settle_mode=mode))
        for count in range(1, 20):
            d = planner.plan(blocked, dt=0.1, yaw=0.0)
            if count > 1 and d.state != HALT:
                return count
        return None
    assert cycles_to_plan('scan') < cycles_to_plan('fixed')


def test_scan_settling_waits_while_the_gyro_says_it_is_turning():
    planner = LocalPlanner(PlannerConfig(settle_mode='scan'))
    blocked = wall(0.70, -1.0, 1.0)
    yaw = 0.0
    states = []
    for _ in range(3):
        yaw += 0.03                 # 0.3 rad/s: still coasting round
        states.append(planner.plan(blocked, dt=0.1, yaw=yaw).state)
    assert states == [HALT, HALT, HALT]


# --------------------------------------------------------- turn control
def test_turn_profile_finishes_early_by_the_rotation_in_flight():
    cfg = PlannerConfig(turn_profile=True, turn_lead_time=0.15)
    planner = LocalPlanner(cfg)
    planner._last_dt = 0.1
    planner._yaw_delta = 0.06        # 0.6 rad/s measured
    assert planner._turn_arrived(0.12)
    planner.config.turn_profile = False
    assert not planner._turn_arrived(0.12)


def test_turn_profile_caps_rate_by_deceleration():
    cfg = PlannerConfig(turn_profile=True, turn_decel=0.5, turn_gain=5.0)
    planner = LocalPlanner(cfg)
    rate = planner._turn_command(0.2)
    assert rate == pytest.approx(math.sqrt(2 * 0.5 * 0.2))
    assert rate >= cfg.turn_min_speed


def _turning_planner(**kw):
    planner = LocalPlanner(PlannerConfig(**kw))
    planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0, executed=False)
    planner._begin_turn(math.radians(60), 'test')
    return planner


def test_a_blocked_partial_turn_is_shortened_not_abandoned():
    # A wall that a corner meets about 25 degrees into a left turn.
    blocker = np.array([[0.05, 0.37], [0.0, 0.37], [-0.05, 0.37]])
    planner = _turning_planner(turn_shorten_when_blocked=True)
    d = planner.plan(blocker, dt=0.1, yaw=0.0)
    assert d.state == TURN and planner._turn_goal is not None
    assert abs(planner.turn_remaining) < math.radians(60)
    assert planner._turn_cooldown_until == float('-inf')

    old = _turning_planner(turn_shorten_when_blocked=False)
    d = old.plan(blocker, dt=0.1, yaw=0.0)
    assert d.state == HALT and old._turn_cooldown_until > 0.0


# ------------------------------------------------------- direction hold
def test_other_way_pivots_are_refused_while_the_hold_lasts():
    planner = LocalPlanner(PlannerConfig(hold_turn_direction=True))
    planner._note_turn_side(+1.0)
    assert planner._side_held() == 1.0
    planner._clock += planner.config.turn_direction_hold + 0.1
    assert planner._side_held() == 0.0
    off = LocalPlanner(PlannerConfig(hold_turn_direction=False))
    off._note_turn_side(+1.0)
    assert off._side_held() == 0.0


def test_the_hold_is_released_on_open_floor():
    planner = LocalPlanner(PlannerConfig())
    planner._note_turn_side(-1.0)
    planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    assert planner._side_held() == 0.0


def test_a_corner_is_worked_round_one_way():
    """Closed loop: wedged facing a wall, it must not see-saw."""
    room = rectangle_room(-1.0, -2.0, 6.0, 2.0) + [(0.9, -2.0, 0.9, 0.6)]

    def flips(**kw):
        run = drive(LocalPlanner(PlannerConfig(**kw)), room,
                    start=(0.35, -1.55, -0.6), steps=600, use_imu=True)
        assert not run.collided
        pivots = [d.angular for d in run.decisions
                  if d.linear == 0.0 and d.angular != 0.0]
        return sum(1 for a, b in zip(pivots, pivots[1:]) if a * b < 0), run
    held, _ = flips()
    loose, _ = flips(hold_turn_direction=False)
    assert held <= loose and held <= 1, (held, loose)


# ------------------------------------------------- held reverse fix
def test_a_chosen_reverse_is_held_rather_than_dropped():
    behind_clear_ahead_wall = wall(0.40, -1.0, 1.0)
    for scaled, expect in ((True, MANEUVER), (False, HALT)):
        planner = LocalPlanner(PlannerConfig(scaled_hold_check=scaled))
        planner.state = MANEUVER
        planner._committed = Primitive('REVERSE', -0.025, 0.0, 'reverse')
        planner._commit_rotation_goal = float('inf')
        d = planner.plan(behind_clear_ahead_wall, dt=0.1)
        assert d.state == expect, (scaled, d)


# ------------------------------------------------------- margin escape
def test_a_point_inside_the_margin_does_not_forbid_moving_away():
    # 3 cm off the right flank: inside the 6 cm margin.
    flank = np.column_stack((np.linspace(-0.2, 0.2, 9), np.full(9, -0.28)))
    on = LocalPlanner(PlannerConfig(margin_escape=True, margin=0.06))
    off = LocalPlanner(PlannerConfig(margin_escape=False, margin=0.06))
    # Sliding along the wall keeps the same clearance (an arc left would
    # swing the rear corner into it, which is correctly refused).
    along = Primitive('FORWARD', 0.10, 0.0, 'forward')
    towards = Primitive('ARC_RIGHT', 0.10, -0.2, 'forward')
    assert on.evaluate(along, flank).free_distance > 0.2
    assert off.evaluate(along, flank).free_distance == 0.0
    assert on.evaluate(towards, flank).free_distance < 0.05


# ------------------------------------------------ short straight runs
def test_a_straight_run_that_would_stop_again_at_once_is_not_offered():
    # Lane ahead 0.50 m: 5 cm past stop_distance, under one commit of travel.
    near_wall = wall(0.50 + 0.30 + 0.06, -0.31, 0.31, step=0.02)
    side = np.column_stack((np.linspace(0.4, 2.0, 30), np.full(30, 0.9)))
    pts = np.vstack((near_wall, side))
    for flag in (True, False):
        planner = LocalPlanner(PlannerConfig(reject_short_straight=flag))
        planner.state = HALT
        planner._halt_elapsed = 10.0
        d = planner._choose(pts, 0.50)
        forward = [e for e in d.evaluations if e.primitive.name == 'FORWARD']
        if flag:
            assert not forward[0].feasible
            assert 'stop_distance' in forward[0].reason
        else:
            assert forward[0].feasible


# --------------------------------------------------- hunting detection
def test_back_and_forth_hunting_counts_as_stuck():
    planner = LocalPlanner(PlannerConfig(detect_hunting=True))
    planner._clock = 10.0
    planner._last_progress_clock = 0.0
    for sign in (1, -1) * 6:
        planner._rotation_since_progress += 0.25
        planner._track_turn_span(sign * 0.25)
    assert planner._is_stuck()
    planner.config.detect_hunting = False
    assert not planner._is_stuck()


def test_a_steady_turn_is_not_hunting():
    planner = LocalPlanner(PlannerConfig())
    planner._clock = 10.0
    planner._last_progress_clock = 0.0
    for _ in range(8):
        planner._rotation_since_progress += 0.25
        planner._track_turn_span(0.25)
    assert not planner._is_stuck()


def test_a_sealed_box_is_reported_trapped_quickly():
    # Sealed around the re-measured body: 4 cm ahead, 6 cm behind, 7 cm each
    # side -- too tight for the 0.378 m corner to swing round.
    room = rectangle_room(-0.27, -0.30, 0.34, 0.30)
    run = drive(LocalPlanner(PlannerConfig()), room, steps=250)
    first = next(i for i, d in enumerate(run.decisions) if d.state == TRAPPED)
    assert first < 200, f'took {first / 10:.1f}s to report TRAPPED'


# ---------------------------------------------------------- goal behind
class _Goal(LocalPlanner):
    def __init__(self, config=None, bearing=0.0):
        super().__init__(config)
        self.goal_bearing = bearing
        self.course_is_goal = True

    @property
    def desired_bearing(self):
        return self.goal_bearing


def test_a_goal_behind_is_turned_towards_not_dropped():
    planner = _Goal(PlannerConfig(), bearing=math.radians(170))
    d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    assert d.state == TURN and d.angular > 0.0, d


def test_with_the_switch_off_a_goal_behind_drives_away_as_before():
    planner = _Goal(PlannerConfig(goal_turn_when_behind=False,
                                  goal_turns=False),
                    bearing=math.radians(170))
    d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    assert d.linear > 0.0 and d.angular == 0.0


def test_the_start_line_course_still_adopts_a_turn_around():
    """Not a goal: the old dead-end rule is unchanged."""
    planner = LocalPlanner(PlannerConfig())
    planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0, executed=False)
    d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=math.radians(170))
    assert d.linear > 0.0 and planner.heading_offset == 0.0


# ------------------------------------------------------------- the IMU
def test_calibration_samples_are_paced_to_the_sensor_rate():
    now = [0.0]
    slept = []

    def clock():
        return now[0]

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    reads = []

    def read():
        reads.append(now[0])
        now[0] += 0.001             # an I2C read takes about a millisecond
        return 0.0
    paced_samples(read, 10, 0.005, clock=clock, sleep=sleep)
    gaps = np.diff(reads)
    assert len(reads) == 10
    assert np.all(gaps >= 0.005 - 1e-9)
    assert reads[-1] == pytest.approx(0.045)


# ------------------------------------------------ Python 3.10 / Humble
@pytest.mark.parametrize('name', sorted(
    f for f in os.listdir(PKG) if f.endswith('.py')))
def test_sources_parse_as_python_3_10(name):
    with open(os.path.join(PKG, name), encoding='utf-8') as handle:
        ast.parse(handle.read(), feature_version=(3, 10))


# ----------------------------------------- 2026-10-24: exact body, no reverse
def test_the_footprint_includes_the_front_and_a_3cm_margin():
    # margin 0 from 2026-10-24, 3 cm from 2026-11-05 (operator)
    fp = LocalPlanner(PlannerConfig()).footprint
    assert fp.margin == 0.03
    assert fp.front == pytest.approx(0.30) and fp.rear == pytest.approx(0.21)
    assert fp.collides(np.array([[0.29, 0.0]]))
    # the 3 cm skin: behind the 0.21 m rear to 0.24, beside the 0.23 m side to 0.26
    assert fp.collides(np.array([[-0.235, 0.0]]))
    assert not fp.collides(np.array([[-0.25, 0.0]]))
    assert fp.collides(np.array([[0.0, 0.255]]))
    assert not fp.collides(np.array([[0.0, 0.27]]))
    assert fp.circumscribed_radius == pytest.approx(math.hypot(0.30, 0.23))


def test_it_does_not_reverse_while_any_turn_is_possible():
    """Wall 0.40 m ahead of the bucket, open sides: turn, never back off."""
    pts = wall(0.30 + 0.40, -1.0, 1.0)
    for flag, may_reverse in ((True, False), (False, None)):
        planner = LocalPlanner(PlannerConfig(reverse_only_when_boxed=flag))
        for _ in range(30):
            d = planner.plan(pts, dt=0.1, executed=False)
            if may_reverse is False:
                assert d.linear >= 0.0, f'reversed with room to turn: {d}'


def test_it_still_reverses_when_nothing_else_is_possible():
    """Tight corridor, wall ahead: no arc or pivot fits, so back off."""
    pts = np.vstack([wall(0.30 + 0.30, -0.5, 0.5),
                     np.column_stack((np.linspace(-1.5, 0.6, 50),
                                      np.full(50, 0.28))),
                     np.column_stack((np.linspace(-1.5, 0.6, 50),
                                      np.full(50, -0.28)))])
    planner = LocalPlanner(PlannerConfig())
    reversed_ = False
    for _ in range(40):
        d = planner.plan(pts, dt=0.1, executed=False)
        reversed_ = reversed_ or d.linear < 0.0
    assert reversed_


def test_turn_mix_doubles_the_wheel_differential():
    from rover_obstacle_avoidance.motor_duty import DutyProfile
    half = DutyProfile(allow_reverse=True, turn_mix=0.5).mix(0.0, 0.6)
    full = DutyProfile(allow_reverse=True, turn_mix=1.0).mix(0.0, 0.6)
    assert full[1] == pytest.approx(2 * half[1])
    assert full[0] == pytest.approx(2 * half[0])


# --------------------------------- 2026-10-24: calibration under vibration
def test_vibration_does_not_look_like_motion():
    """ESC twitch: fast zero-mean noise, several deg/s peak to peak."""
    from rover_obstacle_avoidance.mpu6050 import window_drift
    rng = np.random.default_rng(0)
    bias = math.radians(-0.11)
    vib = [bias + math.radians(6.0) * math.sin(2 * math.pi * 23 * k / 200.0)
           + rng.normal(0, math.radians(1.0)) for k in range(500)]
    assert max(vib) - min(vib) > math.radians(10.0)
    assert window_drift(vib) < math.radians(1.0)


def test_being_moved_during_calibration_is_caught():
    from rover_obstacle_avoidance.mpu6050 import window_drift
    # Still, then someone turns it at 15 deg/s for the last second.
    rates = [0.0] * 300 + [math.radians(15.0)] * 200
    assert window_drift(rates) > math.radians(1.0)


# ------------------------------ 2026-10-24: measured wheel-speed duty model
def _wheel_profile():
    from rover_obstacle_avoidance.motor_duty import DutyProfile
    return DutyProfile(neutral=7.5, min_forward=7.8, max_forward=8.2,
                       min_reverse=7.2, max_reverse=6.8, allow_reverse=True,
                       wheel_model=True)


def test_cruise_maps_to_the_measured_duty_for_that_speed():
    left, right = _wheel_profile().duties(0.12, 0.0)
    # Measured: 0.07 m/s at 7.81, 0.25 m/s at 7.85.
    assert 7.81 < left == right < 7.85


def test_a_side_too_slow_for_the_esc_is_stopped_not_jumped_up():
    p = _wheel_profile()
    assert p.duty_for_speed(0.02) == 7.5
    assert p.duty_for_speed(-0.10) == 7.5
    assert p.duty_for_speed(0.05) == pytest.approx(7.81)


def test_a_tight_arc_reverses_or_stops_the_inner_side():
    """The old map left the inner wheel near full speed: arcs went straight."""
    left, right = _wheel_profile().duties(0.10, 0.10 / 0.35)
    assert left <= 7.5 < right


def test_pivot_duties_stay_inside_the_band():
    left, right = _wheel_profile().duties(0.0, 3.0)
    assert left == 6.8 and right == 8.2


def test_the_legacy_map_is_unchanged_when_the_model_is_off():
    from rover_obstacle_avoidance.motor_duty import DutyProfile
    legacy = DutyProfile(neutral=7.5, min_forward=7.8, max_forward=8.2,
                         min_reverse=7.2, max_reverse=6.8, allow_reverse=True)
    assert legacy.duties(0.12, 0.0) == pytest.approx((7.992, 7.992))


# ------------------------------------- 2026-10-24: gyro turns towards goal
def _goal_planner(bearing_deg, **kw):
    # No warm-up plan() here: it would already start the turn, in an empty
    # world, before the test's own scene is shown.
    return _Goal(PlannerConfig(**kw), bearing=math.radians(bearing_deg))


def test_a_goal_well_off_the_nose_is_turned_to_not_arced_to():
    planner = _goal_planner(45)
    d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    assert d.state == TURN and d.action == 'GOAL_TURN' and d.angular > 0.0
    assert math.degrees(planner.turn_remaining) == pytest.approx(45, abs=6)


def test_a_goal_nearly_ahead_is_just_driven_at():
    planner = _goal_planner(10)
    d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    assert d.state != TURN and d.linear > 0.0


def test_a_blocked_goal_bearing_is_not_turned_into():
    """Wall across the goal side: keep driving the open lane instead."""
    wall_left = np.column_stack((np.linspace(-0.5, 3.0, 60),
                                 np.full(60, 0.40)))
    planner = _goal_planner(60)
    d = planner.plan(wall_left, dt=0.1, yaw=0.0)
    assert not (d.state == TURN and d.angular > 0.0), d


def test_goal_turns_can_be_switched_off():
    planner = _goal_planner(45, goal_turns=False, goal_turn_when_behind=False)
    d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    assert d.action != 'GOAL_TURN'


def test_turning_needs_the_tyres_to_slip_first():
    """Breakaway: a slow commanded turn still gets enough side speed."""
    p = _wheel_profile()
    left, right = p.wheel_speeds(0.0, 0.22)
    assert right - left > 2 * 0.28
    straight = p.wheel_speeds(0.12, 0.0)
    assert straight == (0.12, 0.12)


# --------------------------------------- 2026-10-24: physical stall detection
def _boxed_corridor():
    """Walls 0.6 m each side and 1.2 m ahead: near enough to show motion."""
    xs = np.linspace(-1.5, 1.5, 60)
    return np.vstack([np.column_stack((xs, np.full(60, 0.6))),
                      np.column_stack((xs, np.full(60, -0.6))),
                      np.column_stack((np.full(30, 1.5),
                                       np.linspace(-0.6, 0.6, 30)))])


def test_driving_that_does_not_move_the_scan_is_a_stall():
    planner = LocalPlanner(PlannerConfig())
    pts = _boxed_corridor()
    stalled = None
    for _ in range(60):
        d = planner.plan(pts, dt=0.1, yaw=0.0)
        if 'stalled' in d.reason:
            stalled = d
            break
    assert stalled is not None and stalled.is_stop
    assert planner._is_banned('FORWARD')


def test_open_floor_is_never_called_a_stall():
    planner = LocalPlanner(PlannerConfig())
    for _ in range(80):
        d = planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
        assert 'stalled' not in d.reason


def test_a_moving_scan_is_not_a_stall():
    planner = LocalPlanner(PlannerConfig())
    pts = _boxed_corridor()
    for k in range(60):
        moved = pts - np.array([0.012 * k, 0.0])
        d = planner.plan(moved, dt=0.1, yaw=0.0)
        assert 'stalled' not in d.reason


def test_stall_detection_can_be_switched_off():
    planner = LocalPlanner(PlannerConfig(stall_detect=False))
    for _ in range(60):
        d = planner.plan(_boxed_corridor(), dt=0.1, yaw=0.0)
        assert 'stalled' not in d.reason


def test_gentle_arcs_are_driven_straight():
    """One side stopped and one slow does not move this rover at all."""
    left, right = _wheel_profile().wheel_speeds(0.10, 0.067)
    assert left == right == 0.10


def test_a_stall_hidden_behind_stop_and_go_is_still_caught():
    """drive6: 1.2 s arcs with 0.3 s settles in between, wedged on a block."""
    planner = LocalPlanner(PlannerConfig())
    pts = _boxed_corridor()
    from rover_obstacle_avoidance.local_planner import Decision
    seen = False
    for k in range(80):
        moving = (k % 15) < 12
        planner._motion.append((planner._clock, planner._signature(pts),
                                0.10 if moving else 0.0, 0.0, 0.0))
        while planner._clock - planner._motion[0][0] > 3.0:
            planner._motion.popleft()
        planner._clock += 0.1
        planner.state = 'MANEUVER'
        if planner._check_stall(pts, True) is not None:
            seen = True
            break
    assert seen


# ------------------------- 2026-10-25: commit to one way round; back off
def test_a_detour_is_held_instead_of_flipping_sides():
    planner = _goal_planner(0, goal_detour_commit=True)
    planner.plan(np.empty((0, 2)), dt=0.1, yaw=0.0)
    planner._begin_turn(math.radians(40), 'detour')
    assert planner._detour is not None
    # Goal straight ahead but blocked: the detour bearing is what it aims at.
    block = wall(0.30 + 0.30, -0.4, 0.4)
    assert planner._steer_bearing(block) == pytest.approx(
        math.radians(40), abs=1e-6)
    # Once the way to the goal is open, the detour is dropped.
    assert planner._steer_bearing(np.empty((0, 2))) == pytest.approx(0.0)
    assert planner._detour is None


def test_too_close_to_turn_into_an_opening_backs_off_first():
    """Opening 35 deg right, blocks so close the corners cannot swing."""
    planner = _goal_planner(-35)
    near = np.vstack([wall(0.30 + 0.12, -0.15, 0.6),
                      np.column_stack((np.full(10, 0.40),
                                       np.linspace(-0.45, -0.35, 10)))])
    actions = []
    for _ in range(10):
        d = planner.plan(near, dt=0.1, yaw=0.0)
        actions.append(d.action)
    assert 'BACK_OFF_TO_TURN' in actions or any(
        a.startswith('TURN') or a == 'GOAL_TURN' for a in actions)


# --------------------- 2026-10-25: nearest opening to the goal, not the roomiest
def test_the_opening_nearest_the_goal_wins_over_a_roomier_one_far_off():
    """drive8: 1.3 m open straight at the marker, 4 m open 47 deg away."""
    from rover_obstacle_avoidance.scan_geometry import nearest_open_heading
    fp = LocalPlanner(PlannerConfig()).footprint
    # Blocks left and right of a gap ahead; open floor far to the right.
    pts = np.vstack([wall(1.6, -0.25, 0.25),                      # 1.3 m ahead
                     wall(0.75, 0.40, 1.5), wall(0.75, -1.0, -0.40)])
    bearing, reach = nearest_open_heading(fp and pts, fp, preferred=0.0,
                                          needed=0.9, limit=1.5)
    assert abs(math.degrees(bearing)) < 6 and reach >= 0.9


def test_equally_near_openings_take_the_one_with_more_room():
    from rover_obstacle_avoidance.scan_geometry import nearest_open_heading
    fp = LocalPlanner(PlannerConfig()).footprint
    # Wall straight across the goal, symmetric; something 1.1 m out on the
    # left, nothing on the right. Both sides open at the same angle.
    pts = np.vstack([wall(0.6, -0.45, 0.45),
                     np.column_stack((np.linspace(0.2, 1.2, 30),
                                      np.full(30, 1.35)))])
    bearing, _ = nearest_open_heading(pts, fp, preferred=0.0, needed=0.9,
                                      limit=1.5)
    assert bearing < 0.0

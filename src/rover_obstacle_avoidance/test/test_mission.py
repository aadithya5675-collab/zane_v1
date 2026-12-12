"""Goal points and the right-hand preference in the seek (mission.py)."""
import math

import numpy as np

from rover_obstacle_avoidance.marker_seek import ARRIVED, SIDESTEP, MarkerSeeker, SeekConfig
from rover_obstacle_avoidance.mission import _self_check


def drive(sk, obstacle=None, steps=3000, dt=0.1):
    """Run the seek with a perfect gyro; ``obstacle`` (N x 2, start frame)."""
    yaw, states = getattr(sk, '_sim_yaw', 0.0), []
    for _ in range(steps):
        pts = np.empty((0, 2))
        if obstacle is not None:
            c, s = math.cos(yaw), math.sin(yaw)
            d = obstacle - np.array(sk._pose)
            pts = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
        dec = sk.update(pts, dt, yaw=yaw)
        yaw += dec.angular * dt
        sk._sim_yaw = yaw
        states.append(dec.state)
        if sk.goal_reached:
            break
    return states


def seeker(**kw):
    return MarkerSeeker(seek_config=SeekConfig(skip_search=True, camera_hazards=False, **kw))


def test_mission_logic():
    _self_check()


def test_reaches_a_goal_point_and_stops():
    sk = seeker()
    sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    sk.set_goals([(2.0, -1.0)])
    states = drive(sk)
    assert sk.goal_reached and states[-1] == ARRIVED
    assert math.hypot(sk._pose[0] - 2.0, sk._pose[1] + 1.0) < 0.5
    assert sk.update(np.empty((0, 2)), 0.1, yaw=0.0).linear == 0.0


def test_goes_round_on_the_right_when_both_sides_are_open():
    post = np.array([(1.6, y) for y in np.linspace(-0.15, 0.15, 7)])
    sk = seeker(left_cost=3.0)
    sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    sk.set_goals([(4.0, 0.0)])
    ys = []
    for _ in range(3000):
        drive(sk, post, steps=1)
        ys.append(sk._pose[1])
        if sk.goal_reached:
            break
    assert sk.goal_reached
    assert min(ys) < -0.2 and max(ys) < 0.1, (min(ys), max(ys))     # round it on the right


def test_left_when_the_right_is_walled():
    post = np.array([(1.6, y) for y in np.linspace(-0.15, 0.15, 7)]
                    + [(x, -0.5) for x in np.linspace(0.5, 3.5, 31)])
    sk = seeker(left_cost=3.0)
    sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    sk.set_goals([(4.0, 0.0)])
    ys = []
    for _ in range(3000):
        drive(sk, post, steps=1)
        ys.append(sk._pose[1])
        if sk.goal_reached:
            break
    assert sk.goal_reached and max(ys) > 0.2


def test_steering_while_driving_arrives_with_fewer_stops():
    def run(gain):
        sk = seeker(drive_steer_gain=gain)
        sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
        sk.set_goals([(4.0, 0.6)])
        sk._sim_yaw = 0.0
        states = drive(sk, steps=3000)
        moving = states[states.index('DRIVE'):]   # after the facing turn from standstill
        turns = sum(1 for a, b in zip(moving, moving[1:]) if b == 'TURN' and a != 'TURN')
        return sk.goal_reached, turns, len(states)
    reached0, turns0, _ = run(0.0)
    reached1, turns1, _ = run(1.5)
    assert reached0 and reached1
    assert turns1 < turns0 or turns0 == 0, (turns0, turns1)
    assert turns1 == 0                            # it steered there without a stop-turn


def test_arc_mix_steers_gently_while_moving_and_keeps_pivots():
    from rover_obstacle_avoidance.motor_duty import DutyProfile
    old = DutyProfile(7.5, 8.0, 9.0, 7.0, 6.0, wheel_model=True)
    new = DutyProfile(7.5, 8.0, 9.0, 7.0, 6.0, wheel_model=True, arc_mix=True)
    left, right = new.wheel_speeds(0.3, 0.2)                   # a gentle correction
    assert 0.0 < left < 0.3 < right and abs((right - left) - 0.2 * 1.54) < 1e-9
    assert old.wheel_speeds(0.3, 0.2)[0] < 0.0                 # the old mix reversed a side
    assert new.wheel_speeds(0.0, 0.6) == old.wheel_speeds(0.0, 0.6)   # pivots unchanged


def _slipping_run(lidar_odometry):
    """The rover really moves at 60 % of the command (sand); rocks around."""
    rng = np.random.default_rng(3)
    rocks = np.vstack([np.column_stack((x + 0.1 * np.cos(np.linspace(0, 6.28, 12)),
                                        y + 0.1 * np.sin(np.linspace(0, 6.28, 12))))
                       for x, y in zip(rng.uniform(-1, 7, 14), rng.choice([-1, 1], 14) * rng.uniform(1.0, 2.5, 14))])
    sk = seeker(lidar_odometry=lidar_odometry)
    true = np.zeros(2)
    yaw = 0.0
    sk.update(np.empty((0, 2)), 0.1, yaw=0.0)
    sk.set_goals([(4.0, 0.0)])
    for _ in range(4000):
        c, s = math.cos(yaw), math.sin(yaw)
        d = rocks - true
        pts = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < 4.0]
        dec = sk.update(pts, 0.1, yaw=yaw)
        yaw += dec.angular * 0.1
        true += 0.6 * dec.linear * 0.1 * np.array([math.cos(yaw), math.sin(yaw)])   # real motion
        if sk.goal_reached:
            break
    return sk.goal_reached, true


def test_lidar_odometry_stops_at_the_real_distance_when_the_wheels_slip():
    reached, true = _slipping_run(lidar_odometry=True)
    assert reached and abs(true[0] - 4.0) < 0.4, true
    reached, true = _slipping_run(lidar_odometry=False)          # commands alone: short of it
    assert reached and true[0] < 3.0, true


def test_lidar_position_holds_still_while_the_rover_stands():
    clutter = np.array([(0.5 * math.cos(t), 0.5 * math.sin(t)) for t in np.linspace(0, 6.28, 90)])
    sk = seeker(lidar_odometry=True)
    rng = np.random.default_rng(1)
    for _ in range(300):                          # held still, noisy close scans
        sk.update(clutter + rng.normal(0, 0.02, clutter.shape), 0.1, yaw=0.0, executed=False)
    assert math.hypot(*sk._pose) < 1e-9

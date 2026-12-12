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

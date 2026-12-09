"""The bucket's servo logic (excavator.py): pulses, limits, ramps, sequences."""
from rover_obstacle_avoidance.excavator import POSES, Excavator, Servo


def run(ex, seconds, dt=0.02):
    for _ in range(int(seconds / dt)):
        ex.step(dt)


def test_a_270_degree_servo_maps_to_500_to_2500_us_and_is_clamped():
    s = Servo(270, 500, 2500, low=60, high=250)
    assert s.pulse(135) == 1500
    assert s.pulse(0) == s.pulse(60) and s.pulse(300) == s.pulse(250)


def test_nothing_is_sent_before_the_first_command():
    ex = Excavator()
    run(ex, 1.0)
    assert ex.pulses() is None and not ex.busy


def test_moves_are_ramped_at_the_set_speed():
    ex = Excavator(speed=60.0)
    ex.handle('STOW')
    ex.step(0.02)                                   # first command: jumps to stow
    assert ex.angles == POSES['stow']
    ex.handle('SET LIFT 140')                       # 60 deg away: 1 s at 60 deg/s
    run(ex, 0.5)
    assert abs(ex.angles[0] - (POSES['stow'][0] - 30)) < 1.5
    run(ex, 0.6)
    assert ex.angles[0] == 140 and not ex.busy


def test_dig_runs_its_poses_in_order_and_ends_carrying():
    ex = Excavator(speed=1000.0)
    ex.handle('STOW')
    ex.step(0.02)
    assert ex.handle('DIG 3') == 'OK DIG'
    seen = []
    for _ in range(300):
        ex.step(0.02)
        if not seen or seen[-1] != ex.angles:
            seen.append(ex.angles)
    assert POSES['dig3'] in seen and POSES['curl'] in seen
    assert seen.index(POSES['dig3']) < seen.index(POSES['curl'])
    assert ex.angles == POSES['carry'] and not ex.busy


def test_bad_commands_change_nothing():
    ex = Excavator()
    for bad in ('DIG 7', 'SET ARM 10', 'SET LIFT x', 'FLY', '', 'POSE moon 1 2'):
        assert ex.handle(bad).startswith('ERR')
    assert ex.pulses() is None


def test_a_tuned_pose_is_used_next_time_and_stays_inside_the_limits():
    ex = Excavator(lift=Servo(low=60, high=250), speed=1000.0)
    assert ex.handle('POSE carry 300 70') == 'OK POSE carry 250 70'
    ex.handle('CARRY')
    run(ex, 0.1)
    assert ex.angles == (250.0, 70.0)


def test_stop_holds_where_it_is():
    ex = Excavator(speed=10.0)
    ex.handle('STOW')
    ex.step(0.02)
    ex.handle('SET TILT 60')
    run(ex, 1.0)
    held = ex.angles
    ex.handle('STOP')
    run(ex, 1.0)
    assert ex.angles == held and not ex.busy


def test_excavate_drives_backward_then_rests_at_idle():
    from rover_obstacle_avoidance.bucket_routines import _self_check
    _self_check()
    ex = Excavator()
    assert ex.handle('EXCAVATE').startswith('OK EXCAVATE')
    drives = []
    for _ in range(int(20 / 0.02)):
        ex.step(0.02)
        drives.append(ex.drive)
    assert min(drives) == ex.bucket.dig_speed and ex.drive == 0.0 and ex.rest
    assert ex.angles == ex.bucket.idle
    assert ex.handle('DUMP').startswith('OK DUMP') and not ex.rest
    ex.handle('STOP')
    assert ex.drive == 0.0


def test_a_turn_on_the_spot_drives_both_pairs_equally_and_opposite():
    from rover_obstacle_avoidance.motor_duty import DutyProfile
    p = DutyProfile(neutral=7.5, min_forward=8.0, max_forward=8.5, min_reverse=7.0,
                    max_reverse=6.5, allow_reverse=True, wheel_model=True,
                    pivot_duty=(0.6, 0.9))
    left, right = p.duties(0.0, 0.5)                  # turn left
    assert left < 7.5 < right and abs((7.5 - left) - (right - 7.5)) < 1e-9
    assert 0.6 <= right - 7.5 <= 0.9
    assert p.duties(0.0, -0.5) == (right, left)       # right: mirrored
    assert p.duties(0.12, 0.0)[0] == p.duties(0.12, 0.0)[1]   # driving: unchanged path


def test_routine_values_can_be_tuned_while_running():
    ex = Excavator()
    assert ex.handle('CONFIG dig_speed -0.9').startswith('OK')
    assert ex.bucket.dig_speed == -0.9
    assert ex.handle('CONFIG dig_start 200 150').startswith('OK') and ex.bucket.dig_start == (200.0, 150.0)
    assert ex.handle('CONFIG dig_start 200').startswith('ERR')
    assert ex.handle('CONFIG nonsense 1').startswith('ERR')
    assert ex.handle('CONFIG dig_time x').startswith('ERR')

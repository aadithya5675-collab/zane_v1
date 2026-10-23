import sys, time, math
sys.path.insert(0, '/home/zane/zane_v1/src/rover_obstacle_avoidance')
from rover_obstacle_avoidance.mpu6050 import MPU6050

imu = MPU6050(bus=1, address=0x68)
print('init OK, WHO_AM_I=0x%02x, rate %.0f Hz' % (imu.who_am_i, imu.sample_rate), flush=True)
worst = 100.0
for block in range(18):
    ok = fail = 0
    end = time.time() + 10
    last = None
    while time.time() < end:
        try:
            a, g, t = imu.read(); ok += 1; last = (a, g, t)
        except OSError:
            fail += 1
        time.sleep(0.01)
    pct = 100.0 * ok / max(ok + fail, 1)
    worst = min(worst, pct)
    gz = math.degrees(last[1][2]) if last else float('nan')
    grav = math.sqrt(sum(v*v for v in last[0])) if last else float('nan')
    print('%3ds  %6.2f%%  (%d ok, %d fail)  gz=%+7.2f deg/s  |a|=%5.2f  T=%4.1fC'
          % ((block+1)*10, pct, ok, fail, gz, grav, last[2] if last else 0), flush=True)
print('WORST 10s block: %.2f%%' % worst, flush=True)
imu.close()

from smbus2 import SMBus, i2c_msg
import time
b = SMBus(1)

def w(reg, val):
    b.i2c_rdwr(i2c_msg.write(0x68, [reg, val]))

def r(reg, n=1):
    b.i2c_rdwr(i2c_msg.write(0x68, [reg]))
    rd = i2c_msg.read(0x68, n); b.i2c_rdwr(rd); return list(rd)

def alive(tries=10):
    for _ in range(tries):
        try:
            r(0x75); return True
        except OSError:
            time.sleep(0.05)
    return False

print('start: alive=%s' % alive())
if not alive():
    print('chip is hung -- power cycle it first'); raise SystemExit(1)

# Wake, but with every sensor axis still in standby. PWR_MGMT_2 = 0x3F puts
# all three accel axes and all three gyro axes to sleep individually, so the
# chip is running while drawing almost nothing.
w(0x6C, 0x3F)
w(0x6B, 0x00)
time.sleep(0.1)
print('awake, ALL axes in standby: alive=%s' % alive())

stages = [(0x1F, 'accel X on'), (0x0F, 'accel XY on'), (0x07, 'accel XYZ on'),
          (0x03, '+ gyro X'), (0x01, '+ gyro XY'), (0x00, '+ gyro XYZ (full power)')]
for value, label in stages:
    try:
        w(0x6C, value)
    except OSError:
        print('%-26s write failed -- died here' % label); break
    time.sleep(0.15)
    ok = alive()
    print('%-26s alive=%s' % (label, ok))
    if not ok:
        print('  >>> DIED when current draw rose at this stage <<<')
        break
else:
    d = r(0x3B, 14)
    def s(h, l):
        x = (h << 8) | l; return x - 65536 if x & 0x8000 else x
    ax, ay, az = [s(d[i], d[i+1]) / 4096.0 * 9.81 for i in (0, 2, 4)]
    print('SURVIVED FULL POWER. |a|=%.2f m/s2  gz=%+.2f deg/s'
          % ((ax*ax + ay*ay + az*az) ** 0.5, s(d[12], d[13]) / 65.5))
b.close()

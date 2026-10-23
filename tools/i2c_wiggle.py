from smbus2 import SMBus, i2c_msg
import time, sys
b = SMBus(1)
print('Wiggle ONE wire at a time: VCC, GND, SDA, SCL.')
print('The bar jumps when you touch the bad one.', flush=True)
for second in range(120):
    ok = 0
    deadline = time.time() + 1.0
    tries = 0
    while time.time() < deadline:
        tries += 1
        try:
            w = i2c_msg.write(0x68, [0x75]); r = i2c_msg.read(0x68, 1)
            b.i2c_rdwr(w, r); ok += 1
        except Exception:
            pass
        time.sleep(0.005)
    pct = 100.0 * ok / max(tries, 1)
    bar = '#' * int(pct / 2)
    print('%3ds  %5.1f%%  %-50s' % (second, pct, bar), flush=True)
b.close()

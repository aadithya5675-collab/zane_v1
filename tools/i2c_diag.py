from smbus2 import SMBus, i2c_msg
import time
b = SMBus(1)
MARK = 0x07          # distinctive value written to SMPLRT_DIV (default 0x00)

def w(reg, val):
    b.i2c_rdwr(i2c_msg.write(0x68, [reg, val]))

def r(reg):
    b.i2c_rdwr(i2c_msg.write(0x68, [reg]))
    rd = i2c_msg.read(0x68, 1); b.i2c_rdwr(rd); return list(rd)[0]

# Plant a marker. If the chip ever loses power it reboots and this reverts
# to 0x00 -- which separates noisy bus from chip browning out.
for attempt in range(200):
    try:
        w(0x19, MARK)
        if r(0x19) == MARK:
            print('marker planted in SMPLRT_DIV', flush=True); break
    except OSError:
        pass
    time.sleep(0.05)
else:
    print('could not plant marker at all', flush=True)

print('sec   ok/try    marker', flush=True)
reboots = 0
for block in range(24):
    ok = fail = 0; seen = None
    end = time.time() + 5
    while time.time() < end:
        try:
            seen = r(0x19); ok += 1
        except OSError:
            fail += 1
        time.sleep(0.01)
    note = ''
    if seen is not None and seen != MARK:
        reboots += 1
        note = '  <-- CHIP REBOOTED (read 0x%02x, power glitch)' % seen
        try: w(0x19, MARK)
        except OSError: pass
    print('%3ds  %4d/%-4d  %s%s' % ((block+1)*5, ok, ok+fail,
          ('0x%02x' % seen) if seen is not None else '----', note), flush=True)
print('power-loss events detected: %d' % reboots, flush=True)
b.close()

import serial
import time
# Disable hangup on close via termios (already done via stty)
s = serial.Serial('/dev/ttyUSB0', 115200)

s.setDTR(False)  # High (often turns off A1 motor)
s.write(b'\xA5\x25')
time.sleep(1.0)
s.close()

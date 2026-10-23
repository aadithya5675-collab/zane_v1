#!/usr/bin/env python3
import lgpio
import time
import sys

# Hardware setup
# Ch1 (GPIO 12), Ch2 (GPIO 13)
# Neutral RC PWM = 7.5% duty cycle at 50Hz (1.5ms pulse)
NEUTRAL = 7.5
FREQ = 50

try:
    h = lgpio.gpiochip_open(4)
except Exception:
    h = lgpio.gpiochip_open(0)

def set_pwm(channel, duty):
    pin = 12 if channel == 1 else 13
    lgpio.tx_pwm(h, pin, FREQ, duty)
    print(f"[+] Channel {channel} (GPIO {pin}) set to {duty}% duty cycle.")

try:
    # Initialize to STOP
    set_pwm(1, NEUTRAL)
    set_pwm(2, NEUTRAL)
    print("\n=== MOTOR TUNER AND DEBUGGER ===")
    print("Standard RC PWM Duty Cycles:")
    print("  5.0% = Full Reverse (1.0ms)")
    print("  7.5% = Neutral/Stop (1.5ms)")
    print(" 10.0% = Full Forward (2.0ms)")
    print("\nCommands:")
    print("  Type '1 8.0' to set Channel 1 to 8.0% duty cycle (slight forward).")
    print("  Type '2 7.0' to set Channel 2 to 7.0% duty cycle (slight reverse).")
    print("  Type 'stop' to return both to 7.5% (neutral).")
    print("  Type 'q' to quit.")
    print("================================\n")

    while True:
        try:
            cmd = input("Enter command: ").strip().lower()
            if cmd == 'q' or cmd == 'quit':
                break
            elif cmd == 'stop':
                set_pwm(1, NEUTRAL)
                set_pwm(2, NEUTRAL)
                continue
            
            parts = cmd.split()
            if len(parts) != 2:
                print("Invalid command. Example: '1 8.0'")
                continue
            
            ch = int(parts[0])
            duty = float(parts[1])
            
            if ch not in [1, 2]:
                print("Channel must be 1 or 2.")
                continue
            
            if not (5.0 <= duty <= 10.0):
                print("Warning: Duty cycle should be between 5.0 and 10.0 for standard RC controllers.")
                
            set_pwm(ch, duty)

        except ValueError:
            print("Invalid input. Use numbers.")
            
except KeyboardInterrupt:
    print("\nExiting...")
finally:
    # Ensure motors are stopped on exit
    lgpio.tx_pwm(h, 12, FREQ, NEUTRAL)
    lgpio.tx_pwm(h, 13, FREQ, NEUTRAL)
    lgpio.gpiochip_close(h)
    print("Motors stopped. Hardware released.")

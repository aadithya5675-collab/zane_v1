#!/usr/bin/env python3
"""Direct bench test for rover wheels: forward, reverse, left, right.

WHEELS MUST BE RAISED OFF THE GROUND ON A STAND / BOX BEFORE RUNNING.

Usage:
  python3 test_wheels.py forward
  python3 test_wheels.py back
  python3 test_wheels.py left
  python3 test_wheels.py right
  python3 test_wheels.py test-all
  python3 test_wheels.py stop
"""
import argparse
import sys
import time

try:
    import lgpio
except ImportError:
    lgpio = None

# Hardware pin mapping matching rover_params.yaml
# Pin 32 (GPIO 12): Right channel
# Pin 33 (GPIO 13): Left channel
RIGHT_PIN = 12
LEFT_PIN = 13
FREQUENCY = 50.0  # 50 Hz RC PWM

# Calibrated ESC duties
NEUTRAL_DUTY = 7.5   # 1.50 ms - neutral / stopped
FORWARD_DUTY = 7.95  # gentle forward (~0.15 m/s)
REVERSE_DUTY = 7.05  # gentle reverse (~0.12 m/s)


def open_chip():
    """Open RP1 gpiochip (usually chip 4, fallback to 0)."""
    if lgpio is None:
        print("Error: lgpio library not found. Run on the Raspberry Pi.", file=sys.stderr)
        sys.exit(1)
    for chip_num in (4, 0):
        try:
            return lgpio.gpiochip_open(chip_num)
        except Exception:
            continue
    print("Error: could not open any gpiochip (tried 4 and 0).", file=sys.stderr)
    sys.exit(1)


def set_drive(handle, left_duty, right_duty):
    """Set PWM duty for left and right channels."""
    lgpio.tx_pwm(handle, LEFT_PIN, FREQUENCY, left_duty)
    lgpio.tx_pwm(handle, RIGHT_PIN, FREQUENCY, right_duty)


def stop(handle):
    """Return both channels to neutral."""
    try:
        set_drive(handle, NEUTRAL_DUTY, NEUTRAL_DUTY)
    except Exception:
        pass


def run_action(handle, action, duration, fwd_duty, rev_duty):
    """Execute a single motion for duration seconds, then return to neutral."""
    if action == "forward":
        print(f"[ACTION] FORWARD: Left={fwd_duty:.2f}%, Right={fwd_duty:.2f}% for {duration:.1f}s")
        set_drive(handle, fwd_duty, fwd_duty)
        time.sleep(duration)
    elif action in ("back", "reverse"):
        print(f"[ACTION] REVERSE: Left={rev_duty:.2f}%, Right={rev_duty:.2f}% for {duration:.1f}s")
        set_drive(handle, rev_duty, rev_duty)
        time.sleep(duration)
    elif action in ("left", "turn-left"):
        print(f"[ACTION] TURN LEFT (Skid Steer): Left={rev_duty:.2f}%, Right={fwd_duty:.2f}% for {duration:.1f}s")
        set_drive(handle, rev_duty, fwd_duty)
        time.sleep(duration)
    elif action in ("right", "turn-right"):
        print(f"[ACTION] TURN RIGHT (Skid Steer): Left={fwd_duty:.2f}%, Right={rev_duty:.2f}% for {duration:.1f}s")
        set_drive(handle, fwd_duty, rev_duty)
        time.sleep(duration)
    elif action == "stop":
        print("[ACTION] STOP: Both channels set to neutral 7.50%")
        stop(handle)
        return
    else:
        print(f"Unknown action: {action}")
        return

    # Back to neutral
    print("[STOP] Motors back to neutral.")
    stop(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["forward", "back", "reverse", "left", "right", "test-all", "stop"],
                        help="Action to perform")
    parser.add_argument("--seconds", type=float, default=2.0, help="Duration in seconds (default: 2.0s)")
    parser.add_argument("--fwd-duty", type=float, default=FORWARD_DUTY, help=f"Forward duty (default: {FORWARD_DUTY}%%)")
    parser.add_argument("--rev-duty", type=float, default=REVERSE_DUTY, help=f"Reverse duty (default: {REVERSE_DUTY}%%)")
    args = parser.parse_args()

    handle = open_chip()
    try:
        # Arm ESC at neutral first
        stop(handle)
        time.sleep(0.5)

        if args.action == "test-all":
            print("\n=== STARTING BENCH MOTOR SEQUENCE (WHEELS RAISED) ===")
            actions = [
                ("forward", "Driving Forward"),
                ("back", "Driving Reverse"),
                ("left", "Pivoting Left"),
                ("right", "Pivoting Right"),
            ]
            for act, label in actions:
                print(f"\n--> Next: {label} ({args.seconds}s)...")
                run_action(handle, act, args.seconds, args.fwd_duty, args.rev_duty)
                time.sleep(1.0)
            print("\n[COMPLETE] All motions tested successfully.")
        else:
            run_action(handle, args.action, args.seconds, args.fwd_duty, args.rev_duty)

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Returning to neutral immediately.")
        stop(handle)
    finally:
        stop(handle)
        try:
            lgpio.gpiochip_close(handle)
        except Exception:
            pass


if __name__ == "__main__":
    main()

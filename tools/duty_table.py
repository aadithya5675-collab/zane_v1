#!/usr/bin/env python3
"""Commanded twist -> PWM duty -> modelled wheel motion, for review.

Uses the production DutyProfile (from rover_params.yaml) and the simulator's
ESC model (sim/drive.py: linear above a 0.1-duty deadband, 0.25 m/s top).
The ESC model is itself an estimate, so the "achieved" columns are
UNVERIFIED ON HARDWARE; measure them on the floor with tools/motor_tuner.py
and a tape before trusting them.

    python tools/duty_table.py [--track 0.415] [--skid 0.54]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'sim'))
from drive import Esc  # noqa: E402

CASES = [
    ('cruise', 0.12, 0.0), ('manoeuvre', 0.10, 0.0),
    ('reverse', -0.025, 0.0),
    ('turn floor', 0.0, 0.22), ('pivot', 0.0, 0.6),
    ('arc r=0.35', 0.10, 0.10 / 0.35), ('arc r=0.5', 0.10, 0.10 / 0.5),
    ('arc r=0.8', 0.10, 0.10 / 0.8), ('arc r=1.5', 0.10, 0.10 / 1.5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', type=float, default=0.415,
                    help='wheel track, m')
    ap.add_argument('--skid', type=float, default=0.54,
                    help='fraction of ideal yaw rate a skid-steer achieves')
    args = ap.parse_args()
    esc = Esc()
    profile = esc.profile
    print(f"{'case':12s} {'cmd v':>6s} {'cmd w':>6s} | {'L duty':>6s} "
          f"{'R duty':>6s} | {'v':>6s} {'w':>6s} {'radius':>7s} "
          f"(cmd radius)")
    for name, v, w in CASES:
        left, right = profile.duties(v, w)
        ls, rs = esc.duty_to_speed(left), esc.duty_to_speed(right)
        av = 0.5 * (ls + rs)
        aw = (rs - ls) / args.track * args.skid
        radius = abs(av / aw) if abs(aw) > 1e-6 else float('inf')
        cmd_r = abs(v / w) if w else float('inf')
        print(f'{name:12s} {v:+6.3f} {w:+6.2f} | {left:6.3f} {right:6.3f} | '
              f'{av:+6.3f} {aw:+6.3f} {radius:7.2f} ({cmd_r:.2f})')


if __name__ == '__main__':
    main()

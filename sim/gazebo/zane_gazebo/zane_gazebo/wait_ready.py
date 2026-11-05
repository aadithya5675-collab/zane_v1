"""Block until the simulated rover is live: the clock running, the gyro on.

sim.launch.py starts the rover's software only after this exits, because
the real imu_node measures the gyro's zero the moment it starts and the
real motor driver opens the GPIO chip once. On the rover both find powered
hardware; here that means Gazebo stepping and publishing the IMU.
"""
import argparse
import os
import signal
import sys
import threading
import time

from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.imu_pb2 import IMU
from gz.transport13 import Node


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--world', default='marker_course')
    parser.add_argument('--imu-topic', default='/zane/imu')
    parser.add_argument('--sim-time', type=float, default=1.0)
    parser.add_argument('--timeout', type=float, default=180.0)
    args, _ = parser.parse_known_args(argv)
    # gz-transport's threads keep the interpreter from unwinding on Ctrl+C
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: os._exit(130))

    state = {'sim': 0.0, 'imu': 0}
    ready = threading.Event()

    def check():
        if state['sim'] >= args.sim_time and state['imu'] >= 50:
            ready.set()

    def clock_cb(msg):
        state['sim'] = msg.sim.sec + msg.sim.nsec * 1e-9
        check()

    def imu_cb(msg):
        state['imu'] += 1
        check()

    node = Node()
    node.subscribe(Clock, f'/world/{args.world}/clock', clock_cb)
    node.subscribe(IMU, args.imu_topic, imu_cb)
    start = time.monotonic()
    while not ready.wait(5.0):
        waited = time.monotonic() - start
        print(f'[wait_ready] {waited:.0f} s: sim time {state["sim"]:.1f} s, '
              f'{state["imu"]} IMU samples', flush=True)
        if waited > args.timeout:
            print('[wait_ready] Gazebo never came up; not starting the rover',
                  flush=True)
            return 1
    print(f'[wait_ready] simulation live after {time.monotonic() - start:.1f} '
          f's: starting the rover', flush=True)
    return 0


def main(argv=None):
    code = _main(argv)
    # Leave without unwinding: gz-transport's threads abort the interpreter's
    # shutdown ('terminate called without an active exception', exit -6), and
    # sim.launch.py starts the rover only on exit code 0 -- runs on
    # 2026-11-05 sat with the rover never started. Here, not under __main__:
    # the installed console script calls main() and exits normally itself.
    sys.stdout.flush()
    os._exit(code)


if __name__ == '__main__':
    main()

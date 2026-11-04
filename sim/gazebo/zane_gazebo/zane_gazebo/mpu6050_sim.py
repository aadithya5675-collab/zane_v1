"""I2C bus 1 of the simulated rover, with the GY-521 (MPU6050) on it at 0x68.

  Gazebo IMU sensor (/zane/imu, 200 Hz, true body rate)
        --> the chip model (mpu6050_model: bias, noise, low-pass, range)
  imu_node --smbus2 (hw/smbus2)--> /dev/shm/zane_sim/i2c-1 --> this process

The bus is a Unix socket; each line in is one combined transaction, each
line out its result::

    {"msgs": [[104, "w", [67]], [104, "r", 6]]}
    {"errno": 0, "reads": [[0, 12, 255, 250, 0, 117]]}

An address nobody answers to, and the chip while it resets, reply errno 121
(EREMOTEIO), which is what the Pi's I2C controller reports for a NAK.

This is the chip and the bus, nothing else: no ROS.
"""
import argparse
import errno
import json
import os
import signal
import socketserver
import sys
import threading

from gz.msgs10.imu_pb2 import IMU
from gz.transport13 import Node

from zane_gazebo.mpu6050_model import Mpu6050, Nak

ROOT = os.environ.get('ZANE_SIM_ROOT', '/dev/shm/zane_sim')


class Bus:
    """The devices on one I2C bus, and the lock that serialises the wire."""

    def __init__(self, devices):
        self.devices = devices
        self.lock = threading.Lock()
        self.transactions = 0

    def transaction(self, request):
        """Run each message in order against the device it addresses."""
        with self.lock:
            self.transactions += 1
            reads = []
            for address, kind, payload in request:
                device = self.devices.get(int(address))
                if device is None:
                    return {'errno': errno.EREMOTEIO}
                try:
                    reads.extend(device.transfer([(kind, payload)]))
                except Nak:
                    return {'errno': errno.EREMOTEIO}
        return {'errno': 0, 'reads': reads}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try:
                request = json.loads(line)['msgs']
                reply = self.server.bus.transaction(request)
            except (ValueError, KeyError, TypeError):
                reply = {'errno': errno.EINVAL}
            self.wfile.write(json.dumps(reply).encode() + b'\n')
            self.wfile.flush()


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(path, bus):
    """Serve ``bus`` on the socket ``path`` from a background thread."""
    if os.path.exists(path):
        os.remove(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    server = _Server(path, _Handler)
    server.bus = bus
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--bus', type=int, default=1)
    parser.add_argument('--address', type=lambda s: int(s, 0), default=0x68)
    parser.add_argument('--imu-topic', default='/zane/imu')
    parser.add_argument('--bias', type=float, nargs=3,
                        default=(0.6, -0.4, 1.8),
                        help='zero-rate offset of x y z, deg/s')
    parser.add_argument('--seed', type=int, default=None)
    args, _ = parser.parse_known_args(argv)

    chip = Mpu6050(bias_dps=args.bias, seed=args.seed)
    bus = Bus({args.address: chip})

    def imu_cb(msg):
        rate = (msg.angular_velocity.x, msg.angular_velocity.y,
                msg.angular_velocity.z)
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with bus.lock:
            chip.update(rate, t)

    node = Node()
    if not node.subscribe(IMU, args.imu_topic, imu_cb):
        raise RuntimeError(f'cannot subscribe to {args.imu_topic}')
    path = os.path.join(ROOT, f'i2c-{args.bus}')
    server = serve(path, bus)
    print(f'[i2c] bus {args.bus} at {path}: MPU6050 at 0x{args.address:02x}, '
          f'zero-rate offset {args.bias} deg/s, fed by {args.imu_topic}',
          flush=True)

    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: done.set())
    reported = 0
    while not done.wait(10.0):
        if chip.samples and not reported:
            print(f'[i2c] gyro live: {chip.samples} samples', flush=True)
            reported = chip.samples
    server.shutdown()
    try:
        os.remove(path)
    except OSError:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())

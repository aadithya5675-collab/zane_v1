"""smbus2, as far as the rover's MPU6050 driver uses it, on the simulated bus.

On the Pi, ``SMBus(1)`` opens /dev/i2c-1 and ``i2c_rdwr`` runs a combined
transaction on the wire. Here bus N is a Unix socket,
``/dev/shm/zane_sim/i2c-N``, served by zane_gazebo's mpu6050_sim, which
holds the chip's registers and answers each transaction the way the chip
does -- including not answering, which surfaces here as the same
``OSError(EREMOTEIO)`` the kernel raises on the rover.

On PYTHONPATH only inside the simulation (sim.launch.py), so the driver
imports this instead of the real smbus2 without changing.
"""
import errno
import json
import os
import socket

ROOT = os.environ.get('ZANE_SIM_ROOT', '/dev/shm/zane_sim')
I2C_M_RD = 0x0001


class i2c_msg:  # noqa: N801 -- smbus2's own name
    """One message of a combined transaction."""

    def __init__(self, addr, flags, buf):
        self.addr = int(addr)
        self.flags = int(flags)
        self.buf = list(buf)

    @property
    def len(self):
        return len(self.buf)

    @staticmethod
    def read(address, length):
        """A read of ``length`` bytes from ``address``."""
        return i2c_msg(address, I2C_M_RD, [0] * int(length))

    @staticmethod
    def write(address, buf):
        """A write of ``buf`` (bytes, list of ints or str) to ``address``."""
        if isinstance(buf, str):
            buf = buf.encode()
        return i2c_msg(address, 0, [int(b) & 0xFF for b in buf])

    def __iter__(self):
        return iter(self.buf)

    def __len__(self):
        return len(self.buf)

    def __bytes__(self):
        return bytes(self.buf)

    def __repr__(self):
        kind = 'read' if self.flags & I2C_M_RD else 'write'
        return f'i2c_msg({kind}, 0x{self.addr:02x}, {self.buf})'


class SMBus:
    """An I2C bus of the simulated rover."""

    def __init__(self, bus=None, force=False):
        self._sock = None
        self._file = None
        self.bus = None
        if bus is not None:
            self.open(bus)

    def open(self, bus):
        """Connect to bus ``bus``, as opening /dev/i2c-<bus> would."""
        path = os.path.join(ROOT, f'i2c-{int(bus)}')
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
        except OSError:
            sock.close()
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT),
                                    f'/dev/i2c-{int(bus)}') from None
        sock.settimeout(1.0)
        self._sock = sock
        self._file = sock.makefile('rwb')
        self.bus = int(bus)

    def close(self):
        """Release the bus."""
        for thing in (self._file, self._sock):
            if thing is not None:
                try:
                    thing.close()
                except OSError:
                    pass
        self._file = self._sock = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def i2c_rdwr(self, *i2c_msgs):
        """Run ``i2c_msgs`` as one combined transaction; fills the reads."""
        if self._file is None:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        request = [[m.addr, 'r' if m.flags & I2C_M_RD else 'w',
                    m.len if m.flags & I2C_M_RD else m.buf]
                   for m in i2c_msgs]
        try:
            self._file.write(json.dumps({'msgs': request}).encode() + b'\n')
            self._file.flush()
            reply = self._file.readline()
        except OSError:
            reply = b''
        if not reply:
            # The device server is gone: to the bus that is a chip that has
            # lost power, which does not acknowledge.
            raise OSError(errno.EREMOTEIO, os.strerror(errno.EREMOTEIO))
        answer = json.loads(reply)
        if answer.get('errno'):
            code = int(answer['errno'])
            raise OSError(code, os.strerror(code))
        reads = iter(answer.get('reads', []))
        for message in i2c_msgs:
            if message.flags & I2C_M_RD:
                message.buf = list(next(reads))

    # The SMBus helpers, for tools that use them (tools/verify_imu.py).
    def read_byte_data(self, i2c_addr, register, force=None):
        read = i2c_msg.read(i2c_addr, 1)
        self.i2c_rdwr(i2c_msg.write(i2c_addr, [register]), read)
        return read.buf[0]

    def write_byte_data(self, i2c_addr, register, value, force=None):
        self.i2c_rdwr(i2c_msg.write(i2c_addr, [register, value]))

    def read_i2c_block_data(self, i2c_addr, register, length, force=None):
        read = i2c_msg.read(i2c_addr, length)
        self.i2c_rdwr(i2c_msg.write(i2c_addr, [register]), read)
        return list(read.buf)

    def write_i2c_block_data(self, i2c_addr, register, data, force=None):
        self.i2c_rdwr(i2c_msg.write(i2c_addr, [register] + list(data)))

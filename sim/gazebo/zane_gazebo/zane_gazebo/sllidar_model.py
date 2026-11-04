"""The RPLIDAR A1 in Sensitivity mode, and the /scan sllidar_node makes of it.

No ROS. Gazebo's GPU lidar renders the whole circle at one instant; the A1
does not. It spins at about 13.6 rev/s (40 scans captured on the rover:
median period 0.0737 s), takes one range every 125 us (Sensitivity is an
8 kHz mode) while it turns, and misses some -- about 8 % of the bins along
a surface came back empty in that capture. sllidar_node then sorts one
revolution of samples and spreads each over ``angle_compensate_multiple``
neighbouring bins, 1080 of them, last sample wins.

So this samples the latest Gazebo scan at the moment each sample is taken
(the rover's motion smears a revolution, as on the rover), adds the 5 mm
range noise seen on the floor, drops samples, quantises to the protocol's
0.25 mm, and bins each revolution with sllidar_node's own algorithm
(sllidar_node.cpp, work_loop and publish_scan), including its quirks: bins
1/3 deg wide but published 2*pi/1079 apart, and the circle stored reversed
so that device angle 0 comes out at +pi in the laser frame.
"""
import math

import numpy as np


class Scan:
    """One published revolution: what goes into sensor_msgs/LaserScan."""

    def __init__(self, stamp, scan_time, ranges, max_range):
        count = len(ranges)
        self.stamp = stamp
        self.scan_time = scan_time
        self.angle_min = -math.pi
        self.angle_max = math.pi
        self.angle_increment = 2.0 * math.pi / (count - 1)
        self.time_increment = scan_time / (count - 1)
        self.range_min = 0.05                     # sllidar_node's constant
        self.range_max = max_range
        self.ranges = ranges
        self.intensities = np.where(np.isfinite(ranges), 47.0, 0.0)


class Rplidar:
    """An A1 turning in a world that Gazebo renders."""

    def __init__(self, rotation_hz=13.6, speed_jitter=0.01, sample_rate=8000.0,
                 max_range=16.0, min_range=0.15, noise=0.005, dropout=0.08,
                 scan_frequency=10.0, seed=None):
        """``scan_frequency`` is sllidar_node's parameter of that name (its
        default, 10), which only sets the bin count; the real rotation is
        ``rotation_hz``, and varies by ``speed_jitter`` per revolution.
        """
        us_per_sample = 1e6 / sample_rate
        points_per_circle = int(1e6 / us_per_sample / scan_frequency)
        self.multiple = max(1, int(points_per_circle / 360.0 + 1))
        self.bins = 360 * self.multiple
        self.rotation_hz = float(rotation_hz)
        self.speed_jitter = float(speed_jitter)
        self.sample_dt = 1.0 / float(sample_rate)
        self.max_range = float(max_range)
        self.min_range = float(min_range)
        self.noise = float(noise)
        self.dropout = float(dropout)
        self._rng = np.random.default_rng(seed)
        self._next_sample = None
        self._rev_start = None
        self._period = None
        self._angles = []
        self._dists = []

    def _new_period(self):
        jitter = 1.0 + self.speed_jitter * float(self._rng.standard_normal())
        return 1.0 / (self.rotation_hz * max(0.5, jitter))

    def reset(self):
        self._next_sample = None
        self._angles, self._dists = [], []

    def feed(self, t, ranges, angle_min, angle_step):
        """Turn the head until time ``t``, sampling ``ranges``.

        ``ranges`` is Gazebo's scan in the laser frame (counter-clockwise
        from ``angle_min``, ``angle_step`` apart), taken at ``t``. Returns
        every revolution completed meanwhile, as :class:`Scan`.
        """
        ranges = np.asarray(ranges, dtype=float)
        if self._next_sample is None or t < self._next_sample - 1.0:
            # First scan, or the clock went back (a world reset).
            self._next_sample = t
            self._rev_start = t
            self._period = self._new_period()
            self._angles, self._dists = [], []
        done = []
        while self._next_sample <= t:
            count = int((t - self._next_sample) / self.sample_dt) + 1
            times = self._next_sample + np.arange(count) * self.sample_dt
            phase = (times - self._rev_start) / self._period
            inside = phase < 1.0
            take = int(np.count_nonzero(inside))
            if take:
                self._sample(phase[:take], ranges, angle_min, angle_step)
                self._next_sample = times[take - 1] + self.sample_dt
            if take < count:
                done.append(self._finish())
        return done

    def _sample(self, phase, ranges, angle_min, angle_step):
        device = phase * 360.0                   # degrees, clockwise
        laser = math.pi - np.radians(device)     # laser frame, ccw
        index = np.rint((laser - angle_min) / angle_step).astype(int)
        index %= len(ranges)
        true = ranges[index]
        valid = (np.isfinite(true) & (true >= self.min_range)
                 & (true <= self.max_range))
        measured = true + self._rng.normal(0.0, self.noise, len(true))
        kept = valid & (self._rng.random(len(true)) >= self.dropout)
        # dist_mm_q2: quarter millimetres, 0 meaning no return
        q2 = np.where(kept, np.rint(np.where(kept, measured, 0.0) * 4000.0),
                      0.0)
        self._angles.append(device)
        self._dists.append(np.maximum(q2, 0.0) / 4000.0)

    def _finish(self):
        """Close the revolution and bin it as sllidar_node does."""
        angles = np.concatenate(self._angles) if self._angles else np.empty(0)
        dists = np.concatenate(self._dists) if self._dists else np.empty(0)
        stamp, period = self._rev_start, self._period
        self._rev_start += period
        self._period = self._new_period()
        self._angles, self._dists = [], []

        # sllidar_node.cpp: angle compensation, in ascending angle order.
        compensated = np.zeros(self.bins)
        offset = 0
        for angle, dist in zip(angles, dists):
            if dist == 0.0:
                continue
            value = int(angle * self.multiple)
            if value - offset < 0:
                offset = value
            for j in range(self.multiple):
                index = value - offset + j
                if index >= self.bins:
                    index = self.bins - 1
                compensated[index] = dist
        # publish_scan: angle_max > angle_min and not inverted -> reversed.
        published = compensated[::-1].copy()
        published[published == 0.0] = np.inf
        return Scan(stamp, period, published, self.max_range)

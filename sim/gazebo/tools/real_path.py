#!/usr/bin/env python3
"""The real rover's path from a drive's bag: LiDAR scan matching + the gyro.

The data twin (docs/DIGITAL_TWIN.md): a real drive has no ground truth, but
its bag has every scan and the gyro. Each scan is matched (ICP, point to
point) to a map built from the scans before it, starting from the gyro's
heading change; the result is the path in the frame of the first scan --
which is the frame the simulation world was built in (gen_models lab_course),
so the real and simulated paths can be drawn on the same course.

    python3 real_path.py BAG_DIR OUT.csv            (needs ROS for rosbag2_py)

Writes t, x, y, yaw (yaw from the gyro; x, y from the matching).
"""
import csv
import math
import sys

import numpy as np
from scipy.spatial import cKDTree


def read_bag(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Float32
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    scans, yaws = [], []
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        t = stamp * 1e-9
        if topic == '/scan':
            m = deserialize_message(data, LaserScan)
            r = np.asarray(m.ranges, dtype=float)
            a = m.angle_min + np.arange(r.size) * m.angle_increment + math.pi
            ok = np.isfinite(r) & (r > max(m.range_min, 0.12)) & (r < 6.0)
            scans.append((t, np.column_stack((r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])))))
        elif topic == '/imu/yaw':
            yaws.append((t, deserialize_message(data, Float32).data))
    return scans, np.array(yaws)


def drop_body(p, back=-0.24, front=0.33, half=0.26):
    inside = (p[:, 0] > back) & (p[:, 0] < front) & (np.abs(p[:, 1]) < half)
    return p[~inside]


def transform(p, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]))


def icp(src, tree, ref, pose, iters=25, gate=0.25):
    """Refine pose (x, y, yaw) so that src (body frame) lies on ref."""
    x, y, yaw = pose
    for _ in range(iters):
        world = transform(src, x, y, yaw)
        d, idx = tree.query(world)
        ok = d < gate
        if ok.sum() < 30:
            break
        a, b = world[ok], ref[idx[ok]]
        ca, cb = a.mean(0), b.mean(0)
        h = (a - ca).T @ (b - cb)
        u, _, vt = np.linalg.svd(h)
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[1] *= -1
            r = vt.T @ u.T
        dyaw = math.atan2(r[1, 0], r[0, 0])
        t = cb - r @ ca
        # compose: new = R * old + t
        c, s = math.cos(dyaw), math.sin(dyaw)
        x, y = c * x - s * y + t[0], s * x + c * y + t[1]
        yaw += dyaw
        gate = max(0.06, gate * 0.8)
        if abs(dyaw) < 1e-4 and np.hypot(*t) < 1e-4:
            break
    return x, y, yaw


def main():
    bag, out = sys.argv[1], sys.argv[2]
    scans, yaws = read_bag(bag)
    gyro = (lambda t: float(np.interp(t, yaws[:, 0], yaws[:, 1]))) if len(yaws) else (lambda t: 0.0)
    t0, first = scans[0]
    ref = drop_body(first)
    yaw0 = gyro(t0)
    pose = (0.0, 0.0, 0.0)
    rows = [(0.0, 0.0, 0.0, 0.0)]
    last_key = pose
    tree = cKDTree(ref)
    last_gyro = yaw0
    for t, pts in scans[1:]:
        pts = drop_body(pts)
        if len(pts) < 50:
            continue
        g = gyro(t)
        guess = (pose[0], pose[1], pose[2] + (g - last_gyro))
        last_gyro = g
        pose = icp(pts, tree, ref, guess)
        rows.append((t - t0, pose[0], pose[1], pose[2]))
        # grow the map every 15 cm or 10 deg
        if (math.hypot(pose[0] - last_key[0], pose[1] - last_key[1]) > 0.15
                or abs(pose[2] - last_key[2]) > math.radians(10)):
            ref = np.vstack((ref, transform(pts, *pose)))
            ref = ref[np.unique(np.round(ref / 0.02).astype(int), axis=0, return_index=True)[1]]
            tree = cKDTree(ref)
            last_key = pose
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['t', 'x', 'y', 'yaw'])
        w.writerows([f'{v:.4f}' for v in r] for r in rows)
    length = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(rows, rows[1:]))
    print(f'{len(rows)} poses, {rows[-1][0]:.1f} s, path {length:.2f} m, '
          f'end ({rows[-1][1]:.2f}, {rows[-1][2]:.2f}) yaw {math.degrees(rows[-1][3]):+.0f} deg')


if __name__ == '__main__':
    main()

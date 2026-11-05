#!/usr/bin/env python3
"""Measure the webcam's height and tilt, for the camera hazard detector.

The hazard detector puts rocks, craters and obstacles on the ground from the
camera's height above it and its tilt (docs/CAMERA_HAZARDS.md); a 2 degree
error in tilt moves a crater 2.5 m away by ~25 cm. This measures both.

ON THE PI, with the rover where it will drive:

  1. Stop the rover's software (the camera can only be opened once).
  2. Measure the lens's height above the floor with a tape (to the middle of
     the lens), e.g. 0.215 m.
  3. Lay the printed marker (docs/markers, ArUco 4X4_50 id 0, 18 cm) FLAT on
     the floor, face up, square to the rover, straight ahead, its middle about
     0.8 m in front of the rover's front edge (the whole marker must be in
     the picture; closer is more accurate).
  4. python3 tools/camera_ground_calibrate.py --height 0.215   (/dev/video0)
     or: python3 tools/camera_ground_calibrate.py --height 0.215 --image photo.jpg
     With the height taped, the tilt comes from where the marker's near and
     far edges are in the picture (within ~0.3 deg in tests); without it, both
     come from the marker's pose (~1 deg, ~2 cm), less exact.
  5. Put the two printed lines in config/rover_params.yaml, marker_node.

It averages 30 frames. The focal length is the one marker_node uses
(camera_fx 690 for the Lenovo FHD at 1280 x 720).
"""
import argparse
import math
import sys

import cv2
import numpy as np


def detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        det = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        return det.detectMarkers
    params = cv2.aruco.DetectorParameters_create()
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def pitch_from_rows(quad, height, fx, cy, size):
    """Tilt (deg, up +) that makes the marker's far-to-near span on the ground
    exactly ``size``, with the lens ``height`` above it."""
    rows = np.sort(np.asarray(quad, float).reshape(4, 2)[:, 1])
    v_far, v_near = rows[:2].mean(), rows[2:].mean()
    best = None
    for pitch in np.arange(-25.0, 35.0, 0.01):
        down_far = math.radians(-pitch) + math.atan((v_far - cy) / fx)
        down_near = math.radians(-pitch) + math.atan((v_near - cy) / fx)
        if down_far <= 0.0 or down_near <= 0.0:
            continue
        err = abs(height / math.tan(down_far) - height / math.tan(down_near) - size)
        if best is None or err < best[0]:
            best = (err, pitch)
    return None if best is None else best[1]


def measure(frame, detect, fx, size, marker_id, height=None):
    """(height m, pitch_up deg, yaw deg, distance m) or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detect(gray)
    if ids is None:
        return None
    for quad, mid in zip(corners, np.asarray(ids).ravel()):
        if int(mid) != marker_id:
            continue
        h, w = gray.shape
        k = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], float)
        s = size / 2
        obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
        ok, rvec, tvec = cv2.solvePnP(obj, quad.reshape(4, 2).astype(float), k, None,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        rot, _ = cv2.Rodrigues(rvec)
        centre = -rot.T @ tvec.ravel()          # camera in the marker's frame (z up)
        axis = rot.T @ np.array([0.0, 0.0, 1.0])   # where the camera looks
        pnp_height = abs(centre[2])
        pitch_up = math.degrees(math.asin(np.clip(axis[2], -1, 1)))
        if height is not None:
            rows = pitch_from_rows(quad, height, fx, h / 2, size)
            if rows is not None:
                pitch_up = rows
        yaw = math.degrees(math.atan2(-centre[0], -centre[1]))
        return (pnp_height if height is None else height, pitch_up, yaw,
                float(np.hypot(centre[0], centre[1])), pnp_height)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', default='/dev/video0')
    ap.add_argument('--image', help='a saved photo instead of the camera')
    ap.add_argument('--fx', type=float, default=690.0)
    ap.add_argument('--size', type=float, default=0.18, help='marker side, m')
    ap.add_argument('--id', type=int, default=0)
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--height', type=float, help='lens height above the floor, m (tape)')
    args = ap.parse_args()
    detect = detector()
    results = []
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f'cannot read {args.image}')
        m = measure(frame, detect, args.fx, args.size, args.id, args.height)
        results = [m] if m else []
    else:
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(args.frames * 3):
            ok, frame = cap.read()
            if not ok:
                continue
            m = measure(frame, detect, args.fx, args.size, args.id, args.height)
            if m:
                results.append(m)
            if len(results) >= args.frames:
                break
        cap.release()
    if not results:
        sys.exit('marker not found: is it flat, face up, fully in the picture, id 0?')
    arr = np.array(results)
    height, pitch, yaw, dist, pnp_height = np.median(arr, axis=0)
    spread = np.std(arr[:, :2], axis=0) if len(arr) > 1 else (0.0, 0.0)
    print(f'{len(results)} frames; marker {dist:.2f} m from the camera, '
          f'{yaw:+.1f} deg off its axis')
    print(f'height {height:.3f} m ({"taped" if args.height else "from the pose"}; the '
          f'pose says {pnp_height:.3f}), pitch {pitch:+.1f} deg (+-{spread[1]:.1f}; up is +)')
    if args.height and abs(pnp_height - args.height) > 0.03:
        print('  the taped height and the pose disagree by >3 cm: re-tape, and check '
              'the marker lies flat and square')
    print('\nin config/rover_params.yaml, marker_node:')
    print(f'    camera_height: {height:.3f}')
    print(f'    camera_pitch_deg: {pitch:.1f}')


if __name__ == '__main__':
    main()

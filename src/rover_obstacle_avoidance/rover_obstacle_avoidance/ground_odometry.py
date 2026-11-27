"""How far the rover moved, from the webcam alone (camera-only mode).

Monocular visual odometry (learnopencv "Monocular SLAM in Python": corners,
tracking, RANSAC pose) has no scale. This rover's camera looks at a flat
floor from a known height and tilt, so every floor pixel has a place on the
ground (camera_ground.CameraGround): corners on the floor are tracked
frame to frame (Lucas-Kanade), put on the ground, and one rigid 2-D motion
is fitted to them with RANSAC -- in metres. Corners on blocks and walls are
not on the floor and fall out as RANSAC outliers.

Pure OpenCV + numpy, no ROS.
"""
import math

import cv2
import numpy as np


class GroundOdometry:
    """``step(gray)`` -> (dx, dy, dyaw) of the rover since the last frame, in
    the last frame's body frame (m, rad), or None when too little floor was
    tracked."""

    def __init__(self, ground, min_points=12, max_corners=300):
        self.ground = ground                   # CameraGround
        self.min_points = int(min_points)
        self.max_corners = int(max_corners)
        self._prev = None
        self.inliers = 0

    def _floor_mask(self, shape):
        h, w = shape
        mask = np.zeros((h, w), np.uint8)
        top = h
        for v in range(h):                     # first row that lands on the ground
            if self.ground.ground(w / 2.0, float(v)) is not None:
                top = v
                break
        mask[top:, :] = 255
        return mask

    def step(self, gray):
        if self._prev is None or self._prev.shape != gray.shape:
            self._prev, self._mask = gray, self._floor_mask(gray.shape)
            return None
        prev, self._prev = self._prev, gray
        p0 = cv2.goodFeaturesToTrack(prev, self.max_corners, 0.01, 8, mask=self._mask)
        if p0 is None or len(p0) < self.min_points:
            return None
        p1, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, winSize=(21, 21),
                                             maxLevel=3)
        a, b = [], []
        for (u0, v0), (u1, v1), good in zip(p0.reshape(-1, 2), p1.reshape(-1, 2), ok.ravel()):
            if not good:
                continue
            g0, g1 = self.ground.ground(u0, v0), self.ground.ground(u1, v1)
            if g0 is not None and g1 is not None:
                a.append(g0)
                b.append(g1)
        if len(a) < self.min_points:
            return None
        a, b = np.float32(a), np.float32(b)
        # the floor seen in the new frame = the old floor moved by the inverse
        # of the rover's motion
        m, inl = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC,
                                             ransacReprojThreshold=0.02)
        self.inliers = int(inl.sum()) if inl is not None else 0
        if m is None or self.inliers < self.min_points:
            return None
        dyaw = math.atan2(m[1, 0], m[0, 0])
        return float(m[0, 2]), float(m[1, 2]), dyaw

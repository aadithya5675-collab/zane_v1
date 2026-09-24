"""Where am I? From the front webcam and the starting-zone ArUco markers.

This is the same code that would run on the Pi against the real webcam: find
markers with OpenCV, solve the camera pose from their known corners with
solvePnP, and turn that into the rover's (x, y, yaw) in the arena. In the
simulator the intrinsics come from the render's field of view; on the rover
they come from a checkerboard calibration, and that is the only difference.

The rendered image is degraded before detection -- a slight blur and sensor
noise -- because a perfectly crisp synthetic frame flatters any detector.

GROUND-CONSTRAINED POSE. A general 6-DoF solvePnP on one small marker a few
metres away can trade camera pitch against camera height: at 4 m it put the
webcam 14 cm too high and the fix had to be thrown away. The rover is on the
ground, so only three things are unknown -- x, y and heading -- with the
camera's height fixed by the mount. The 6-DoF solution is used only as a
starting guess, then refined over those three plus pitch and roll, which are
held near level by a soft prior (a few degrees): a rover sitting 1.7 deg nose-
up on a sand mound shifts a marker 14 px in the image at 4 m, and a strictly
level model can only explain that by moving the rover. No accelerometer is
involved -- the tilt is inferred from the marker, never measured.
"""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares


class MarkerFix:
    """One pose measurement from the camera."""

    def __init__(self, x, y, yaw, ids, error_px, distance):
        """Record the pose, which markers gave it, and how well they fitted."""
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.ids = list(ids)
        self.error_px = float(error_px)
        self.distance = float(distance)

    def __repr__(self):
        return (f'MarkerFix(({self.x:.2f}, {self.y:.2f}, '
                f'{math.degrees(self.yaw):.0f}deg) from {self.ids}, '
                f'{self.error_px:.1f}px at {self.distance:.1f}m)')


class MarkerLocalizer:
    """ArUco detection plus solvePnP against a known marker map."""

    def __init__(self, markers, intrinsics, mount_xyz, min_side_px=18.0,
                 max_error_px=2.5, noise=3.0, blur=True, seed=0,
                 tilt_prior_deg=2.0, tilt_prior_px=1.0):
        """``mount_xyz`` is the camera's position in the rover body frame."""
        self.tilt_prior_deg = float(tilt_prior_deg)
        self.tilt_prior_px = float(tilt_prior_px)
        self.map = {m.id: m.corners() for m in markers}
        self.K = np.asarray(intrinsics, dtype=float)
        self.dist = np.zeros(5)
        self.mount = np.asarray(mount_xyz, dtype=float)
        self.min_side_px = float(min_side_px)
        self.max_error_px = float(max_error_px)
        self.noise = float(noise)
        self.blur = bool(blur)
        self.rng = np.random.default_rng(seed + 202)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
        self.last_detections = ([], None)

    def degrade(self, rgb):
        """Blur and noise, so detection is not judged on a perfect render."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self.blur:
            gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
        if self.noise > 0:
            gray += self.rng.normal(0.0, self.noise, gray.shape)
        return np.clip(gray, 0, 255).astype(np.uint8)

    def locate(self, rgb):
        """Return a MarkerFix, or None if no trustworthy pose was found."""
        gray = self.degrade(rgb)
        corners, ids, _ = self.detector.detectMarkers(gray)
        self.last_detections = (corners, ids)
        if ids is None:
            return None
        obj, img, used = [], [], []
        for c, i in zip(corners, ids.ravel()):
            if int(i) not in self.map:
                continue
            c = c.reshape(4, 2)
            side = np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1))
            if side < self.min_side_px:
                continue
            obj.append(self.map[int(i)])
            img.append(c)
            used.append(int(i))
        if not used:
            return None
        obj = np.concatenate(obj).astype(np.float64)
        img = np.concatenate(img).astype(np.float64)
        flag = cv2.SOLVEPNP_IPPE if len(used) == 1 else cv2.SOLVEPNP_SQPNP
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=flag)
        if not ok:
            return None

        R, _ = cv2.Rodrigues(rvec)
        cam_pos = (-R.T @ tvec).ravel()
        forward = R.T @ np.array([0.0, 0.0, 1.0])     # OpenCV looks along +z
        yaw0 = math.atan2(forward[1], forward[0])
        c, s = math.cos(yaw0), math.sin(yaw0)
        guess = np.array([cam_pos[0] - (c * self.mount[0] - s * self.mount[1]),
                          cam_pos[1] - (s * self.mount[0] + c * self.mount[1]),
                          yaw0, 0.0, 0.0])
        prior = self.tilt_prior_px / math.radians(self.tilt_prior_deg)

        def residual(p):
            pix = (self._project(p, obj) - img).ravel()
            return np.concatenate((pix, prior * p[3:5]))

        fit = least_squares(residual, guess, method='lm')
        x, y, yaw = fit.x[:3]
        if max(abs(fit.x[3]), abs(fit.x[4])) > math.radians(8):
            return None
        error = float(np.sqrt(np.mean(np.sum(
            (self._project(fit.x, obj) - img) ** 2, axis=1))))
        if error > self.max_error_px:
            return None
        distance = float(np.min(np.hypot(obj[:, 0] - x, obj[:, 1] - y)))
        return MarkerFix(x, y, math.atan2(math.sin(yaw), math.cos(yaw)),
                         used, error, distance)

    def _project(self, pose, points):
        """Pixels of world ``points`` seen from the rover at ``pose``:
        (x, y, yaw[, pitch, roll]) with the camera at its mount height."""
        x, y, yaw = pose[:3]
        pitch, roll = (pose[3], pose[4]) if len(pose) > 3 else (0.0, 0.0)
        c, s = math.cos(yaw), math.sin(yaw)
        cam = np.array([x + c * self.mount[0] - s * self.mount[1],
                        y + s * self.mount[0] + c * self.mount[1],
                        self.mount[2]])
        # OpenCV camera axes: x right, y down, z forward; then tilt.
        level = np.array([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])
        cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
        tilt_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        tilt_z = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        R = tilt_z @ tilt_x @ level
        rel = (points - cam) @ R.T
        uv = rel[:, :2] / rel[:, 2:3]
        return uv * np.array([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]

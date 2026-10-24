"""Find the target ArUco marker in a camera frame and say where it is.

Pure: OpenCV and numpy only, no ROS, so it can be tested on a laptop
against rendered images.

Where the marker is comes from two numbers the camera measures well even
uncalibrated:

* **Bearing** from the horizontal pixel position of the marker's centre,
  ``atan((cx - u) / fx)``, positive to the LEFT (REP-103). Only ``fx`` and
  ``cx`` matter, and an error in ``fx`` scales the bearing by the same few
  percent -- harmless for steering, since the bearing is re-measured every
  frame and goes to zero as the rover lines up.
* **Range** from the apparent height of the marker. The two vertical edges
  are used, because turning the marker about its vertical axis (or the rover
  approaching at an angle) foreshortens the horizontal edges but not the
  vertical ones. ``range = fx * size / edge_px``.

``fx`` comes from ``camera_fx`` when it has been measured
(tools/marker_calibrate.py does it with the marker at a taped distance),
otherwise from the horizontal field of view. A full solvePnP needs a
calibrated camera to beat this, and this camera is not calibrated.

The camera sits ``camera_x`` ahead of the rover's centre (the LiDAR origin,
which is the planner's frame), so the result is moved there: bearing and
distance are from the rover's centre, the same frame as every LiDAR point.
"""
import math

import cv2
import numpy as np

DICTIONARIES = {
    '4X4_50': cv2.aruco.DICT_4X4_50,
    '4X4_100': cv2.aruco.DICT_4X4_100,
    '5X5_50': cv2.aruco.DICT_5X5_50,
    '6X6_50': cv2.aruco.DICT_6X6_50,
}


class Sighting:
    """One detection of the target, in the rover's body frame."""

    def __init__(self, marker_id, bearing, distance, x, y, pixel_height,
                 centre_px):
        self.marker_id = int(marker_id)
        #: rad, positive left, from the rover's centre
        self.bearing = float(bearing)
        #: m, from the rover's centre
        self.distance = float(distance)
        #: m, body frame (x forward, y left), rover centre origin
        self.x = float(x)
        self.y = float(y)
        self.pixel_height = float(pixel_height)
        self.centre_px = centre_px

    def __repr__(self):
        return (f'Sighting(id={self.marker_id}, '
                f'bearing={math.degrees(self.bearing):+.1f}deg, '
                f'distance={self.distance:.2f}m)')


class MarkerLocator:
    """Detect one marker id and locate it relative to the rover."""

    def __init__(self, marker_id=0, marker_size=0.18, dictionary='4X4_50',
                 hfov_deg=66.0, fx=0.0, camera_x=0.275, camera_y=0.0,
                 camera_yaw_deg=0.0):
        """``marker_size`` is the black square's side, in metres.

        ``fx`` (pixels, at the frame width used) wins over ``hfov_deg``
        when it is positive.
        """
        if dictionary not in DICTIONARIES:
            raise ValueError(f'unknown dictionary {dictionary!r}; '
                             f'one of {sorted(DICTIONARIES)}')
        self.marker_id = int(marker_id)
        self.marker_size = float(marker_size)
        self.hfov = math.radians(float(hfov_deg))
        self.fx_param = float(fx)
        self.camera_x = float(camera_x)
        self.camera_y = float(camera_y)
        self.camera_yaw = math.radians(float(camera_yaw_deg))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(DICTIONARIES[dictionary]),
            params)

    def focal_px(self, width):
        """Horizontal focal length in pixels for a frame ``width`` wide."""
        if self.fx_param > 0.0:
            return self.fx_param
        return (width / 2.0) / math.tan(self.hfov / 2.0)

    def detect(self, frame):
        """Return all detections as ``(ids, corners)``; ids may be empty."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return np.empty(0, dtype=int), []
        return ids.ravel(), corners

    def locate(self, frame):
        """Return a :class:`Sighting` of the target id, or None."""
        ids, corners = self.detect(frame)
        best = None
        for marker_id, quad in zip(ids, corners):
            if int(marker_id) != self.marker_id:
                continue
            sighting = self.from_corners(quad.reshape(4, 2), frame.shape[1],
                                         frame.shape[0])
            # Two copies of the id in view: take the nearer (bigger) one.
            if best is None or sighting.pixel_height > best.pixel_height:
                best = sighting
        return best

    def from_corners(self, quad, width, height):
        """Locate the marker from its four corners (TL, TR, BR, BL)."""
        quad = np.asarray(quad, dtype=float).reshape(4, 2)
        fx = self.focal_px(width)
        cx = width / 2.0
        centre = quad.mean(axis=0)
        left_edge = np.linalg.norm(quad[3] - quad[0])
        right_edge = np.linalg.norm(quad[2] - quad[1])
        edge = max(1e-6, 0.5 * (left_edge + right_edge))
        # Ray through the marker centre, in the camera frame.
        ray_bearing = math.atan2(cx - centre[0], fx)
        # Range along that ray: the edge is foreshortened by 1/cos off-axis
        # in pixel terms, which the hypot of the ray direction accounts for.
        ray_scale = math.hypot(cx - centre[0], fx) / fx
        rng = fx * self.marker_size / edge * ray_scale
        cam_x = rng * math.cos(ray_bearing + self.camera_yaw)
        cam_y = rng * math.sin(ray_bearing + self.camera_yaw)
        x = self.camera_x + cam_x
        y = self.camera_y + cam_y
        return Sighting(self.marker_id, math.atan2(y, x), math.hypot(x, y),
                        x, y, edge, (float(centre[0]), float(centre[1])))

    def draw(self, frame, sighting=None):
        """Annotate ``frame`` in place for the debug stream."""
        ids, corners = self.detect(frame)
        if len(ids):
            cv2.aruco.drawDetectedMarkers(frame, corners,
                                          ids.reshape(-1, 1))
        h, w = frame.shape[:2]
        cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
        if sighting is not None:
            lens = math.hypot(sighting.x - self.camera_x,
                              sighting.y - self.camera_y)
            cv2.putText(frame,
                        f'id {sighting.marker_id}  '
                        f'{math.degrees(sighting.bearing):+.0f} deg  '
                        f'{lens:.2f} m from camera  '
                        f'({sighting.distance:.2f} m from rover centre)',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 2)
        return frame

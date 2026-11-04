"""Find the target ArUco marker in a camera frame and say which way it is.

Pure: OpenCV and numpy only, no ROS, so it can be tested on a laptop
against rendered images.

Direction only. The bearing comes from the horizontal pixel position of the
marker's centre, ``atan((cx - u) / fx)``, positive to the LEFT (REP-103):
only ``fx`` and ``cx`` matter, and an error in ``fx`` scales the bearing by
the same few percent -- harmless for steering, since it is re-measured every
frame and goes to zero as the rover lines up.

No range. The camera's distance from the marker's apparent size read 1.4x
too far before ``fx`` was measured, and by operator instruction (2026-10-25)
the camera is never used for distance: the LiDAR measures what is along the
line of sight (see marker_seek.find_board). So a sighting is a ray -- where
the camera sits on the body, and which way it looks to see the marker --
in the rover's body frame, the same frame as every LiDAR point.

``fx`` comes from ``camera_fx`` when it has been measured
(tools/marker_calibrate.py does it with the marker at a taped distance),
otherwise from the horizontal field of view.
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


def _make_detector(dictionary):
    """An ArUco detector with sub-pixel corners, on any OpenCV 4.

    OpenCV 4.7 moved detection into ``cv2.aruco.ArucoDetector``. Older
    versions -- Ubuntu 24.04's python3-opencv is 4.6, which is what the
    Gazebo simulation runs on -- have the same detector as free functions,
    so they get a small object with the same ``detectMarkers`` method.
    """
    if hasattr(cv2.aruco, 'ArucoDetector'):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(dictionary, params)
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return _LegacyDetector(dictionary, params)


class _LegacyDetector:
    """``ArucoDetector.detectMarkers`` on OpenCV before 4.7."""

    def __init__(self, dictionary, params):
        self.dictionary = dictionary
        self.params = params

    def detectMarkers(self, gray):  # noqa: N802 -- OpenCV's name
        return cv2.aruco.detectMarkers(gray, self.dictionary,
                                       parameters=self.params)


class Sighting:
    """One detection of the target: a line of sight in the body frame."""

    def __init__(self, marker_id, bearing, origin, pixel_height, centre_px):
        self.marker_id = int(marker_id)
        #: rad, positive left: direction of the line of sight (body frame)
        self.bearing = float(bearing)
        #: (x, y) m: where the line of sight starts -- the camera
        self.origin = (float(origin[0]), float(origin[1]))
        #: marker height in pixels (vertical edges), for calibration only
        self.pixel_height = float(pixel_height)
        self.centre_px = centre_px

    def __repr__(self):
        return (f'Sighting(id={self.marker_id}, '
                f'bearing={math.degrees(self.bearing):+.1f}deg)')


class MarkerLocator:
    """Detect one marker id and locate it relative to the rover."""

    def __init__(self, marker_id=0, dictionary='4X4_50', hfov_deg=66.0, fx=0.0,
                 camera_x=0.30, camera_y=0.0, camera_yaw_deg=0.0):
        """``fx`` (pixels, at the frame width used) wins over ``hfov_deg``
        when it is positive.
        """
        if dictionary not in DICTIONARIES:
            raise ValueError(f'unknown dictionary {dictionary!r}; '
                             f'one of {sorted(DICTIONARIES)}')
        self.marker_id = int(marker_id)
        self.hfov = math.radians(float(hfov_deg))
        self.fx_param = float(fx)
        self.camera_x = float(camera_x)
        self.camera_y = float(camera_y)
        self.camera_yaw = math.radians(float(camera_yaw_deg))
        self.detector = _make_detector(
            cv2.aruco.getPredefinedDictionary(DICTIONARIES[dictionary]))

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
        """The line of sight to the marker, from its corners TL TR BR BL."""
        quad = np.asarray(quad, dtype=float).reshape(4, 2)
        fx = self.focal_px(width)
        cx = width / 2.0
        centre = quad.mean(axis=0)
        left_edge = np.linalg.norm(quad[3] - quad[0])
        right_edge = np.linalg.norm(quad[2] - quad[1])
        edge = max(1e-6, 0.5 * (left_edge + right_edge))
        bearing = math.atan2(cx - centre[0], fx) + self.camera_yaw
        return Sighting(self.marker_id, bearing,
                        (self.camera_x, self.camera_y), edge,
                        (float(centre[0]), float(centre[1])))

    def draw(self, frame, sighting=None):
        """Annotate ``frame`` in place for the debug stream."""
        ids, corners = self.detect(frame)
        if len(ids):
            cv2.aruco.drawDetectedMarkers(frame, corners,
                                          ids.reshape(-1, 1))
        h, w = frame.shape[:2]
        cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
        if sighting is not None:
            cv2.putText(frame,
                        f'id {sighting.marker_id}  '
                        f'{math.degrees(sighting.bearing):+.1f} deg',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 2)
        return frame

#!/usr/bin/env python3
"""Watch the webcam for the target ArUco marker and say which way it is.

  webcam --V4L2--> this node --> /target/ray    (PoseStamped, base_link)
                             --> /target/status (String)
                             --> http://<pi>:8080/  (annotated MJPEG, optional)

A capture thread reads frames as fast as the camera delivers them and keeps
only the newest, so detection never works on a frame that sat in a buffer --
the default V4L2 queue holds several, which on a turning rover is several
tenths of a second of stale bearing. Detection runs at ``detect_rate``.

/target/ray is published only when the marker is seen. It is the line of
sight, not a position: ``position`` is where the camera sits in base_link
(x forward, y left, rover centre) and ``orientation`` the direction it looks
to see the marker (a yaw). There is no distance in it -- the camera is not
used for distance (operator, 2026-10-25); the navigator's LiDAR finds what
stands along the ray. The stamp is when the frame was captured, so the
navigator can pair the bearing with the gyro heading of that moment.
Silence means "not seen": a stalled camera can only ever look like a lost
marker, never like a marker still straight ahead.

All the geometry is in :mod:`aruco_target`, which has no ROS in it.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import threading
import time

import cv2
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from rover_obstacle_avoidance.aruco_target import MarkerLocator
from std_msgs.msg import String


class MarkerNode(Node):
    """Publish where the target marker is, whenever the camera sees it."""

    def __init__(self):
        super().__init__('marker_node')
        self.declare_parameter('video_device', '/dev/video0')
        self.declare_parameter('frame_width', 1280)
        self.declare_parameter('frame_height', 720)
        self.declare_parameter('fps', 30)
        self.declare_parameter('detect_rate', 15.0)
        self.declare_parameter('marker_id', 0)
        # Printed size; only reported, since nothing measures distance here.
        self.declare_parameter('marker_size', 0.18)
        self.declare_parameter('marker_dictionary', '4X4_50')
        # Horizontal field of view; used only while camera_fx is 0.
        # tools/marker_calibrate.py measures camera_fx properly.
        self.declare_parameter('camera_hfov_deg', 66.0)
        self.declare_parameter('camera_fx', 0.0)
        # Camera position relative to the rover centre (the LiDAR origin).
        self.declare_parameter('camera_x', 0.30)
        self.declare_parameter('camera_y', 0.0)
        self.declare_parameter('camera_yaw_deg', 0.0)
        # Set true if the image is upside down (camera mounted inverted).
        self.declare_parameter('rotate_180', False)
        self.declare_parameter('stream_port', 8080)

        get = lambda name: self.get_parameter(name).value  # noqa: E731
        self.locator = MarkerLocator(
            marker_id=int(get('marker_id')),
            dictionary=str(get('marker_dictionary')),
            hfov_deg=float(get('camera_hfov_deg')),
            fx=float(get('camera_fx')),
            camera_x=float(get('camera_x')),
            camera_y=float(get('camera_y')),
            camera_yaw_deg=float(get('camera_yaw_deg')))
        self.rotate = bool(get('rotate_180'))

        self._ray_pub = self.create_publisher(PoseStamped, '/target/ray', 10)
        self._status_pub = self.create_publisher(String, '/target/status', 10)

        self._lock = threading.Lock()
        self._frame = None
        self._frame_time = None
        self._jpeg = None
        self._running = True
        self._seen_count = 0
        self._frames = 0
        self._cap = None
        self._server = None
        self._last = None
        self._open_camera()
        threading.Thread(target=self._capture_loop, daemon=True).start()

        port = int(get('stream_port'))
        if port > 0:
            self._start_stream(port)

        self.create_timer(1.0 / max(1.0, float(get('detect_rate'))),
                          self._detect)
        self.create_timer(1.0, self._report)
        self.get_logger().info(
            f'looking for ArUco {get("marker_dictionary")} id '
            f'{get("marker_id")} ({float(get("marker_size")) * 100:.0f} cm)')

    # ------------------------------------------------------------ camera
    def _open_camera(self):
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        device = str(get('video_device'))
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.get_logger().error(
                f'cannot open {device}; is image_processing_node holding '
                f'it? (launch with seek_marker:=true, which leaves it out)',
                throttle_duration_sec=5.0)
            self._cap = None
            return
        # MJPG: uncompressed 720p over USB 2 is limited to a few fps.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(get('frame_width')))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(get('frame_height')))
        cap.set(cv2.CAP_PROP_FPS, int(get('fps')))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self.get_logger().info(
            f'camera {device} at {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
            f'{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} '
            f'{cap.get(cv2.CAP_PROP_FPS):.0f} fps')

    def _capture_loop(self):
        while self._running:
            if self._cap is None:
                time.sleep(2.0)
                self._open_camera()
                continue
            ok, frame = self._cap.read()
            if not ok:
                self.get_logger().warn('camera read failed; reopening',
                                       throttle_duration_sec=5.0)
                self._cap.release()
                self._cap = None
                continue
            if self.rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            with self._lock:
                self._frame = frame
                self._frame_time = self.get_clock().now()

    # --------------------------------------------------------- detection
    def _detect(self):
        with self._lock:
            frame, stamp = self._frame, self._frame_time
            self._frame = None
        if frame is None:
            return
        self._frames += 1
        sighting = self.locator.locate(frame)
        if sighting is not None:
            self._seen_count += 1
            msg = PoseStamped()
            msg.header.stamp = stamp.to_msg()
            msg.header.frame_id = 'base_link'
            msg.pose.position.x = sighting.origin[0]
            msg.pose.position.y = sighting.origin[1]
            msg.pose.orientation.z = math.sin(sighting.bearing / 2.0)
            msg.pose.orientation.w = math.cos(sighting.bearing / 2.0)
            self._ray_pub.publish(msg)
            self._last = sighting
        if self._stream_wanted():
            annotated = self.locator.draw(frame.copy(), sighting)
            small = cv2.resize(annotated, (640, 360))
            ok, buf = cv2.imencode('.jpg', small,
                                   [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self._jpeg = buf.tobytes()

    def _report(self):
        last = self._last
        text = (f'frames={self._frames}/s seen={self._seen_count}/s '
                + (f'last={last}' if last else 'last=none'))
        self._status_pub.publish(String(data=text))
        self._frames = 0
        self._seen_count = 0

    # ------------------------------------------------------------ stream
    def _stream_wanted(self):
        return self._server is not None

    def _start_stream(self, port):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != '/':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type',
                                 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while node._running:
                        jpeg = node._jpeg
                        if jpeg is not None:
                            self.wfile.write(
                                b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                                + jpeg + b'\r\n')
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        try:
            self._server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
        except OSError as error:
            self.get_logger().warn(f'no debug stream on :{port}: {error}')
            self._server = None
            return
        threading.Thread(target=self._server.serve_forever,
                         daemon=True).start()
        self.get_logger().info(f'debug stream on http://<pi>:{port}/')

    def destroy_node(self):
        self._running = False
        if self._cap is not None:
            self._cap.release()
        if self._server is not None:
            self._server.shutdown()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

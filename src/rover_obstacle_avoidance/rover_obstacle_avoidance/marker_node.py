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

``video_device`` may also be ``ros:<topic>``: frames then come from a
sensor_msgs/Image topic instead of V4L2 -- the Gazebo simulation's camera
(sim/gazebo), or a recorded bag. Everything after the capture is the same.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import threading
import time

import cv2
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rover_obstacle_avoidance.aruco_target import MarkerLocator
from sensor_msgs.msg import Image
from std_msgs.msg import String


class RosImageCapture:
    """The part of ``cv2.VideoCapture`` this node uses, fed by an Image topic.

    ``read`` blocks for the next frame, like a camera, and hands it over as
    BGR. Frames that arrive while nobody is reading replace each other, so
    the capture loop always gets the newest one.
    """

    ENCODINGS = {'rgb8': (3, cv2.COLOR_RGB2BGR), 'bgr8': (3, None),
                 'mono8': (1, None), 'rgba8': (4, cv2.COLOR_RGBA2BGR),
                 'bgra8': (4, cv2.COLOR_BGRA2BGR)}

    def __init__(self, node, topic, timeout=2.0):
        self._node = node
        self._timeout = timeout
        self._ready = threading.Condition()
        self._frame = None
        self._size = (0, 0)
        self._sub = node.create_subscription(Image, topic, self._image_cb,
                                             qos_profile_sensor_data)

    def _image_cb(self, msg):
        channels, conversion = self.ENCODINGS.get(msg.encoding, (None, None))
        if channels is None:
            self._node.get_logger().error(
                f'unsupported image encoding {msg.encoding!r}',
                throttle_duration_sec=5.0)
            return
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.step)
        frame = rows[:, :msg.width * channels].reshape(
            msg.height, msg.width, channels)
        if conversion is not None:
            frame = cv2.cvtColor(frame, conversion)
        elif channels == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            frame = frame.copy()
        with self._ready:
            self._frame = frame
            self._size = (msg.width, msg.height)
            self._ready.notify_all()

    def isOpened(self):  # noqa: N802 -- cv2.VideoCapture's name
        return self._sub is not None

    def read(self):
        with self._ready:
            if self._frame is None:
                self._ready.wait(self._timeout)
            frame, self._frame = self._frame, None
        return frame is not None, frame

    def set(self, prop, value):
        return False

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._size[0])
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._size[1])
        return 0.0

    def release(self):
        if self._sub is not None:
            self._node.destroy_subscription(self._sub)
            self._sub = None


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
        # Camera hazards (docs/CAMERA_HAZARDS.md): rocks, craters and
        # obstacles found by a small network on the same frames, placed on the
        # ground from the camera's height and tilt, published on
        # /camera/hazards for the navigator (seek_camera_hazards). '' = off;
        # 'default' = the model shipped in this package's models/ folder.
        self.declare_parameter('hazard_model', '')
        self.declare_parameter('hazard_rate', 3.0)        # detections per second
        self.declare_parameter('hazard_size', 416)        # network input, px (320 or 416)
        # input as wide as hazard_size and only as high as the frame needs
        # (416 x 256 for 1280 x 720): the same pixels, ~60 % of the work
        self.declare_parameter('hazard_rect', True)
        # 'depth': Depth Anything V2 (depth_obstacles.py) -- anything standing
        # on the floor, no classes; 'yolo': the trained detector above.
        self.declare_parameter('hazard_source', 'yolo')
        self.declare_parameter('depth_model', 'depth_anything_v2_small_int8.onnx')
        self.declare_parameter('depth_size', [322, 182])
        self.declare_parameter('depth_auto_pitch', True)   # tilt from the floor line
        self.declare_parameter('depth_pitch_window', 10.0)  # deg either side of camera_pitch_deg
        self.declare_parameter('depth_min_height', 0.045)  # m: shorter is ground (bumps, grass)
        # what the depth detector gives out: 'obstacle', 'crater' (a hole)
        self.declare_parameter('depth_kinds', ['obstacle'])
        self.declare_parameter('crater_min_depth', 0.066)  # m below the floor around it
        self.declare_parameter('camera_roll_deg', 0.0)   # camera twist, see CameraGround
        self.declare_parameter('hazard_conf', 0.4)
        self.declare_parameter('hazard_threads', 2)       # CPU threads for it
        self.declare_parameter('hazard_max_range', 3.0)   # m from the camera
        # Measure on the rover: tools/camera_ground_calibrate.py.
        self.declare_parameter('camera_height', 0.22)     # m, lens above ground
        self.declare_parameter('camera_pitch_deg', 10.0)  # up is positive
        # The classes passed on to the navigator (the rest are only drawn).
        self.declare_parameter('hazard_classes', ['rock', 'crater', 'obstacle'])
        # The camera's turn against the LiDAR's zero, for placing hazards in
        # the LiDAR's frame; nan = camera_yaw_deg (which aims the marker).
        self.declare_parameter('hazard_camera_yaw_deg', float('nan'))
        # Real training data (docs/CAMERA_HAZARDS.md): raw frames with the
        # LiDAR scan of the same moment, as NNNNN.jpg + NNNNN.npy (body-frame
        # points). '' = off. tools/label_pairs.py labels them.
        self.declare_parameter('frame_dump_dir', '')
        self.declare_parameter('frame_dump_rate', 2.0)
        self.declare_parameter('laser_yaw_offset_deg', 180.0)
        # 'ground': manual exposure metered on the bottom of the frame
        # (exposure.py); 'auto': the webcam's own.
        self.declare_parameter('exposure_control', 'auto')
        self.declare_parameter('exposure_target', 110.0)   # ground mean, 0-255
        self.declare_parameter('exposure_max', 300.0)      # 100 us units: 30 ms, motion blur
        self.declare_parameter('exposure_band', 0.4)       # bottom fraction metered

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
        self._hazards = []
        self._hazard_frame = None
        self._hazard_frame_time = None
        self._hazard_ms = 0.0
        self._start_hazards()
        self._start_dump()

    # ----------------------------------------------------------- hazards
    def _start_hazards(self):
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        path = str(get('hazard_model')).strip()
        if not path:
            return
        from geometry_msgs.msg import PoseArray
        from rover_obstacle_avoidance.camera_ground import CameraGround
        from rover_obstacle_avoidance.hazard_detector import HazardDetector, input_height
        w, h = int(get('frame_width')), int(get('frame_height'))
        size = int(get('hazard_size'))
        height = input_height(size, w, h) if bool(get('hazard_rect')) else 0
        import os
        if os.path.basename(path) == path:          # 'default' or a bare file name: from models/
            from ament_index_python.packages import get_package_share_directory
            models = os.path.join(get_package_share_directory('rover_obstacle_avoidance'),
                                  'models')
            if path != 'default':
                path = os.path.join(models, path)
            else:
                path = os.path.join(models, f'hazards_yolo11n_{size}x{height}.onnx' if height
                                    else f'hazards_yolo11n_{size}.onnx')
                if height and not os.path.exists(path):
                    self.get_logger().warn(f'no {path}: square {size} input instead')
                    height, path = 0, os.path.join(models, f'hazards_yolo11n_{size}.onnx')
        self._auto_pitch = False
        try:
            if str(get('hazard_source')) == 'depth':
                from rover_obstacle_avoidance.depth_obstacles import DepthDetector
                import os
                from ament_index_python.packages import get_package_share_directory
                path = os.path.join(get_package_share_directory('rover_obstacle_avoidance'),
                                    'models', str(get('depth_model')))
                dw, dh = (int(v) for v in get('depth_size'))
                self._hazard_net = DepthDetector(
                    path, dw, dh, int(get('hazard_threads')),
                    min_height=float(get('depth_min_height')) / float(get('camera_height')),
                    kinds=[str(k) for k in get('depth_kinds')],
                    crater_depth=float(get('crater_min_depth')) / float(get('camera_height')))
                self._auto_pitch = bool(get('depth_auto_pitch'))
            else:
                self._hazard_net = HazardDetector(path, size=size, height=height,
                                                  conf=float(get('hazard_conf')),
                                                  threads=int(get('hazard_threads')))
        except Exception as err:   # a missing or broken model must not stop the marker
            self.get_logger().error(f'camera hazards OFF: cannot load {path}: {err}')
            return
        fx = self.locator.focal_px(w)
        self._ground = CameraGround(
            fx, fx, w / 2.0, h / 2.0, float(get('camera_height')),
            pitch_up=math.radians(float(get('camera_pitch_deg'))),
            x=float(get('camera_x')), y=float(get('camera_y')),
            yaw=math.radians(self._hazard_yaw()),
            max_range=float(get('hazard_max_range')),
            roll=math.radians(float(get('camera_roll_deg'))))
        self._hazard_classes = {str(c) for c in get('hazard_classes')}
        self._hazard_pub = self.create_publisher(PoseArray, '/camera/hazards', 10)
        self._PoseArray = PoseArray
        self._hazard_period = 1.0 / max(0.2, float(get('hazard_rate')))
        threading.Thread(target=self._hazard_loop, daemon=True).start()
        self.get_logger().info(f'camera hazards ON ({self._hazard_net.backend}): '
                               f'{path} ({self._hazard_net.size} x {self._hazard_net.height} input) '
                               f'at {get("hazard_rate")} Hz, '
                               f'camera {get("camera_height")} m up, pitched '
                               f'{get("camera_pitch_deg")} deg, turned '
                               f'{self._hazard_yaw():.1f} deg; navigator gets '
                               f'{sorted(self._hazard_classes)}')

    def _hazard_yaw(self):
        yaw = float(self.get_parameter('hazard_camera_yaw_deg').value)
        if math.isnan(yaw):
            yaw = float(self.get_parameter('camera_yaw_deg').value)
        return yaw

    # ------------------------------------------------------- frame dump
    def _start_dump(self):
        import os
        out = str(self.get_parameter('frame_dump_dir').value).strip()
        if not out:
            return
        from sensor_msgs.msg import LaserScan
        from rover_obstacle_avoidance.scan_geometry import scan_to_points
        out = os.path.expanduser(out)
        os.makedirs(out, exist_ok=True)
        self._dump_dir, self._dump_n, self._scan_pts = out, len(os.listdir(out)) // 2, None
        offset = math.radians(float(self.get_parameter('laser_yaw_offset_deg').value))

        def on_scan(msg):
            pts = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment,
                                 msg.range_min, msg.range_max, yaw_offset=offset)
            self._scan_pts = (time.monotonic(), pts.astype(np.float32))
        self.create_subscription(LaserScan, '/scan', on_scan, 10)
        rate = float(self.get_parameter('frame_dump_rate').value)
        self.create_timer(1.0 / max(0.2, rate), self._dump)
        self.get_logger().info(f'saving frames + scans to {out} at {rate} Hz')

    def _dump(self):
        import os
        with self._lock:
            frame = getattr(self, '_latest_frame', None)
        scan = self._scan_pts
        if frame is None or scan is None or time.monotonic() - scan[0] > 0.25:
            return
        name = os.path.join(self._dump_dir, f'{self._dump_n:05d}')
        cv2.imwrite(name + '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        np.save(name + '.npy', scan[1])
        self._dump_n += 1

    def _hazard_loop(self):
        from geometry_msgs.msg import Pose
        from rover_obstacle_avoidance.hazard_detector import CLASSES, hazard_groups
        while self._running:
            start = time.monotonic()
            with self._lock:
                frame, stamp = self._hazard_frame, self._hazard_frame_time
                self._hazard_frame = None
            if frame is not None:
                try:
                    if hasattr(self._hazard_net, 'min_height'):    # depth: the height test
                        seen = self._hazard_net.detect(frame, fy=self._ground.fy,
                                                       pitch=self._ground.pitch_up)
                    else:
                        seen = self._hazard_net.detect(frame)
                    if self._auto_pitch and self._hazard_net.pitch is not None:
                        # the floor line's horizon: the tilt, smoothed over frames
                        # within depth_pitch_window of camera_pitch_deg: outdoors
                        # single frames read up to 80 deg off (sun1/sun2)
                        base = math.radians(float(self.get_parameter('camera_pitch_deg').value))
                        win = math.radians(float(self.get_parameter('depth_pitch_window').value))
                        p = min(max(self._hazard_net.pitch, base - win), base + win)
                        self._ground.pitch_up += 0.3 * (p - self._ground.pitch_up)
                    found = [f for f in seen if f[0] in self._hazard_classes]
                    ids, corners = self.locator.detect(frame)
                    quad = None
                    for marker_id, q in zip(ids, corners):
                        if int(marker_id) == self.locator.marker_id:
                            quad = np.asarray(q).reshape(4, 2)
                    groups = hazard_groups(found, self._ground, quad)
                    msg = self._PoseArray()
                    msg.header.stamp = stamp.to_msg()
                    msg.header.frame_id = 'base_link'
                    # one pose per ground point; position.z = which detection
                    # it belongs to, orientation.z = its class (CLASSES index)
                    for index, (name, pts) in enumerate(groups):
                        for x, y in pts:
                            p = Pose()
                            p.position.x, p.position.y = float(x), float(y)
                            p.position.z = float(index)
                            p.orientation.z = float(CLASSES.index(name))
                            p.orientation.w = 1.0
                            msg.poses.append(p)
                    self._hazard_pub.publish(msg)
                    self._hazards = found
                    self._hazard_ms = (time.monotonic() - start) * 1000.0
                except Exception as err:
                    self.get_logger().warn(f'hazard detection failed: {err}',
                                           throttle_duration_sec=5.0)
            time.sleep(max(0.01, self._hazard_period - (time.monotonic() - start)))

    # ------------------------------------------------------------ camera
    def _open_camera(self):
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        device = str(get('video_device'))
        if device.startswith('ros:'):
            self._cap = RosImageCapture(self, device[len('ros:'):])
            self.get_logger().info(f'camera frames from topic {device[4:]}')
            return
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
        self._exposure = None
        if str(get('exposure_control')) == 'ground':
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)          # V4L2: 1 manual, 3 auto
            self._exposure = min(150.0, float(get('exposure_max')))
            cap.set(cv2.CAP_PROP_EXPOSURE, self._exposure)
            self.get_logger().info('exposure: metered on the ground band')
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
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
            self._frames_read = getattr(self, '_frames_read', 0) + 1
            if getattr(self, '_exposure', None) is not None and self._frames_read % 10 == 0:
                self._meter(frame)
            with self._lock:
                self._frame = frame
                self._frame_time = self.get_clock().now()
                self._hazard_frame = frame
                self._hazard_frame_time = self._frame_time
                self._latest_frame = frame

    def _meter(self, frame):
        from rover_obstacle_avoidance.exposure import next_exposure
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        h = frame.shape[0]
        band = frame[int(h * (1 - float(get('exposure_band')))):, ::4]   # every 4th column
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        e = next_exposure(gray, self._exposure, float(get('exposure_target')),
                          hi=float(get('exposure_max')))
        if abs(e - self._exposure) >= 1.0:
            self._exposure = e
            self._cap.set(cv2.CAP_PROP_EXPOSURE, e)
        self._ground_mean = float(gray.mean())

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
            colours = {'rock': (0, 0, 255), 'crater': (255, 0, 0),
                       'obstacle': (0, 200, 0)}
            for name, score, (u0, v0, u1, v1) in self._hazards:
                colour = colours.get(name, (0, 255, 255))
                cv2.rectangle(annotated, (int(u0), int(v0)), (int(u1), int(v1)),
                              colour, 3)
                label = f'{name} {score:.2f}'
                size = (self._ground.measure((u0, v0, u1, v1))
                        if getattr(self, '_ground', None) is not None else None)
                if size is not None:                 # ahead, size (CameraGround.measure)
                    ahead, side, width, height = size
                    label = (f'{ahead:.2f}m {side * 100:+.0f}cm  '
                             f'{width * 100:.0f}x{height * 100:.0f}cm')
                cv2.putText(annotated, label, (int(u0), max(20, int(v0) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
            if getattr(self, '_ground', None) is not None and len(self._hazards) > 1:
                # the gaps between them: does the rover fit? (camera_ground.gaps)
                from rover_obstacle_avoidance.camera_ground import gaps
                boxes_ = [b for _, _, b in self._hazards]
                sizes = [self._ground.measure(b) for b in boxes_]
                for i, j, gap, verdict in gaps(sizes):
                    a, b = boxes_[i], boxes_[j]
                    y = int(max(a[3], b[3]))
                    hue = {'fits': (0, 255, 0), 'tight': (0, 200, 255)}.get(verdict, (0, 0, 255))
                    cv2.line(annotated, (int(a[2]), y), (int(b[0]), y), hue, 3)
                    cv2.putText(annotated, f'{gap * 100:.0f}cm {verdict}',
                                (int((a[2] + b[0]) / 2) - 60, y + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, hue, 2)
            small = cv2.resize(annotated, (640, 360))
            ok, buf = cv2.imencode('.jpg', small,
                                   [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self._jpeg = buf.tobytes()

    def _report(self):
        last = self._last
        text = (f'frames={self._frames}/s seen={self._seen_count}/s '
                + (f'last={last}' if last else 'last=none')
                + (f' hazards={len(self._hazards)} ({self._hazard_ms:.0f} ms)'
                   if getattr(self, '_hazard_net', None) is not None else '')
                + (f' exposure={self._exposure:.0f} ground={getattr(self, "_ground_mean", 0):.0f}'
                   if getattr(self, '_exposure', None) is not None else ''))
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

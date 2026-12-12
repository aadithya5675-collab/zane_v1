#!/usr/bin/env python3
"""Autonomous LiDAR obstacle avoidance for the Zane rover.

Data flow:
  sllidar_node  -->  /scan        (LaserScan) --> this node
  rover_imu     -->  /imu/yaw     (Float32)   --> this node
  this node     -->  /cmd_vel_safe (Twist)    --> rover_motor_driver
  this node     -->  /rover_cmd    (String)   --> dashboards (compatibility)
  this node     -->  /nav_status   (String)   --> whatever wants to watch it

All the reasoning lives in :mod:`local_planner`, :mod:`scan_geometry` and
:mod:`rover_geometry`, none of which import ROS, so the behaviour can be
tested against recorded and simulated scans without a rover. This file is
only the wiring: parameters in, scan converted, decision published, and the
safety interlocks that a node holding a motor bus has to own.

Two defaults are deliberately inconvenient. ``shadow_mode`` starts true, so a
fresh launch plans and publishes zero until somebody decides otherwise; and
the scan watchdog stops the rover when /scan goes quiet, because a planner
steering on a stale scan is worse than one that is not steering at all.

The IMU is optional and stays that way. With /imu/yaw arriving the planner
turns to measured headings; without it, or if the topic goes stale mid-run,
the planner falls back to dead reckoning exactly as it did before there was
an IMU. A rover that refuses to move because one sensor is unplugged is not
safer than one that moves more carefully, and the LiDAR remains the authority
on what is in the way either way. Set ``require_imu`` if a run is only worth
doing with the heading measured.
"""
import math
import time

from geometry_msgs.msg import PoseArray, PoseStamped, Twist
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rover_obstacle_avoidance.local_planner import (LocalPlanner,
                                                    PlannerConfig)
from rover_obstacle_avoidance.marker_seek import (MarkerSeeker, SeekConfig,
                                                  Sighting)
from rover_obstacle_avoidance.scan_geometry import ScanFilter, SelfMask, prepare_scan
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String

#: Every PlannerConfig setting, exposed as a ROS parameter with the planner's
#: own default. Derived rather than written out, because listing them by hand
#: meant three copies of every number -- here, in PlannerConfig, and in
#: rover_params.yaml -- and the copies drifted. reverse_speed was lowered in
#: PlannerConfig to stop the rover lurching backwards, while this list and the
#: yaml both still said 0.08, so the rover never saw the change and kept
#: reversing hard. A derived list cannot disagree with the planner, and any
#: setting added to PlannerConfig becomes tunable without being remembered.
_CONFIG_DEFAULTS = PlannerConfig()
_PLANNER_PARAMS = tuple(
    (name, value) for name, value in sorted(vars(_CONFIG_DEFAULTS).items())
    if not name.startswith('_') and not isinstance(value, (tuple, list)))


class LidarNavigatorNode(Node):
    """Turn each scan into a Twist, or into a very deliberate zero."""

    def __init__(self):
        """Declare parameters, build the planner, and wire the topics up."""
        super().__init__('lidar_navigator')

        for name, default in _PLANNER_PARAMS:
            self.declare_parameter(name, default)
        self.declare_parameter('arc_radii', [0.35, 0.5, 0.8, 1.5])

        # Node-level parameters, which are not the planner's business.
        self.declare_parameter('shadow_mode', True)
        self.declare_parameter('laser_yaw_offset_deg', 180.0)
        self.declare_parameter('scan_timeout', 0.6)
        # fewer valid returns than this = a broken scan, not free space: the
        # rover's own body alone gives ~35, so 0 means the sensor failed
        self.declare_parameter('min_valid_returns', 10)
        self.declare_parameter('despeckle_radius', 0.12)
        self.declare_parameter('protect_within', 1.0)
        # m beyond the footprint still taken as the rover itself (tyres bulge)
        self.declare_parameter('lidar_self_extra', 0.02)
        # s at the start (standing still for the gyro) to learn the rover's
        # own returns just outside the footprint (SelfMask); 0 = off
        self.declare_parameter('self_mask_learn', 0.0)
        # 'grid' (default) or 'matrix'. Identical output; grid is 7-13x
        # faster at 450-1800 points on the laptop (tools/benchmark_nav.py).
        self.declare_parameter('despeckle_method', 'grid')
        # Far returns (beyond protect_within) must appear in two consecutive
        # scans. Near returns are never delayed. Unverified on hardware.
        self.declare_parameter('temporal_filter', True)
        self.declare_parameter('temporal_radius', 0.15)
        # A scan gap longer than this resets the temporal history, so the
        # first scan after a dropout is taken at face value.
        self.declare_parameter('temporal_reset_gap', 0.3)
        self.declare_parameter('stop_on_hand', True)
        self.declare_parameter('status_period', 0.5)
        self.declare_parameter('log_period', 1.0)
        # Log why every manoeuvre was rejected, each time the planner
        # re-plans. Off by default because it is a line per decision, but it
        # is the only thing that answers "why did it back off instead of
        # turning?" without guessing -- the choice is only as good as the
        # options, and the rejections say what the options were.
        self.declare_parameter('log_evaluations', False)
        # A heading older than this is not a heading. It is deliberately
        # tighter than the scan watchdog: the IMU publishes at 100 Hz, so
        # half a second of silence is fifty missed samples, and a turn driven
        # against a stale heading overshoots for as long as it is believed.
        self.declare_parameter('imu_timeout', 0.5)
        # Refuse to drive at all without a measured heading. Off by default:
        # the planner degrades to dead reckoning rather than failing.
        self.declare_parameter('require_imu', False)
        # Hold still at start-up until the IMU has published its first
        # heading -- which it only does once its gyro calibration has passed
        # -- or this many seconds have gone by. Driving during calibration
        # ruins it (floor run 2026-10-24: bias +6.7 deg/s, the rover curved
        # away from the marker). After the timeout it runs dead-reckoned, as
        # it always could. 0 disables the hold.
        self.declare_parameter('wait_for_imu', 15.0)
        # Drive to the ArUco marker seen on /target/ray (marker_node)
        # instead of along the starting line: gyro headings, camera bearing,
        # LiDAR for room. Searches on the spot until it first sees it; never
        # wanders forward blind. See marker_seek.py.
        self.declare_parameter('seek_marker', False)
        # top-down map (map_view.py) as MJPEG on this port; 0 = off
        self.declare_parameter('map_port', 0)
        # mission.py (2026-12-11): '' = none, 'dig_dump' = mission_steps
        # ('go 6 0; dig; go 4 -90; dump'). The path is saved to
        # mission_file; mission_replay follows the saved one instead.
        # start paused (/nav_enable true to go): the dashboard's manual mode
        self.declare_parameter('start_paused', False)
        # camera hazards ignored for this long after start, and while the gyro
        # calibrates / the LiDAR learns itself: auto exposure is still settling
        # and its first frames mapped phantoms (operator 2026-12-12)
        self.declare_parameter('camera_warmup', 15.0)
        self.declare_parameter('mission', '')
        self.declare_parameter('mission_steps', 'go 6 0; dig; go 4 -90; dump')
        self.declare_parameter('mission_file', '/home/zane/bags/mission_path.json')
        self.declare_parameter('mission_replay', False)
        for name, default in sorted(vars(SeekConfig()).items()):
            self.declare_parameter('seek_' + name, default)

        self.seek_marker = bool(self.get_parameter('seek_marker').value)
        self.seeker = None
        if self.seek_marker:
            seek = SeekConfig(**{
                name: self.get_parameter('seek_' + name).value
                for name in vars(SeekConfig())})
            self.seeker = MarkerSeeker(self._planner_config(), seek)
            self.planner = None
            self.footprint = self.seeker.footprint
        else:
            self.planner = LocalPlanner(self._planner_config())
            self.footprint = self.planner.footprint
        self.max_range = float(
            self.get_parameter('max_consider_range').value)
        self.last_sighting = None
        self.last_sighting_stamp = None
        self.shadow_mode = bool(self.get_parameter('shadow_mode').value)
        self.yaw_offset = math.radians(
            float(self.get_parameter('laser_yaw_offset_deg').value))
        self.scan_timeout = float(self.get_parameter('scan_timeout').value)
        self.stop_on_hand = bool(self.get_parameter('stop_on_hand').value)
        self.log_evaluations = bool(self.get_parameter('log_evaluations').value)
        self.imu_timeout = float(self.get_parameter('imu_timeout').value)
        self.require_imu = bool(self.get_parameter('require_imu').value)
        self.wait_for_imu = float(self.get_parameter('wait_for_imu').value)
        self._started = self.get_clock().now()
        self.despeckle_method = str(
            self.get_parameter('despeckle_method').value)
        self.scan_filter = None
        if bool(self.get_parameter('temporal_filter').value):
            self.scan_filter = ScanFilter(
                radius=float(self.get_parameter('temporal_radius').value),
                protect_within=float(
                    self.get_parameter('protect_within').value))
        self.temporal_reset_gap = float(
            self.get_parameter('temporal_reset_gap').value)
        self._filter_yaw = None
        learn = float(self.get_parameter('self_mask_learn').value)
        self._self_mask = SelfMask(self.footprint) if learn > 0 else None
        self._self_learn, self._self_frozen = learn, False

        self.hand_detected = False
        self.enabled = not bool(self.get_parameter('start_paused').value)
        self._paused_stop_sent = False
        self._born = time.monotonic()
        self.last_scan_time = None
        self.last_decision = None
        self.last_yaw = None
        self.last_yaw_time = None
        self._imu_seen = False
        self._last_log = self.get_clock().now()
        self._last_step = None

        self.create_subscription(LaserScan, '/scan', self._scan_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Float32, '/imu/yaw', self._yaw_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, '/hand_detected', self._hand_cb, 10)
        self.create_subscription(Bool, '/nav_enable', self._enable_cb, 10)
        if self.seek_marker:
            self.create_subscription(PoseStamped, '/target/ray',
                                     self._target_cb, 10)
            # Rocks and craters the camera placed on the ground
            # (docs/CAMERA_HAZARDS.md); used only with seek_camera_hazards.
            self.create_subscription(PoseArray, '/camera/hazards',
                                     self._hazards_cb, 10)

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel_safe', 10)
        if self.seeker is not None:                   # ToF crater check (tof_node)
            self.create_subscription(Float32, '/tof/range',
                                     lambda m: self.seeker.set_tof(m.data), qos_profile_sensor_data)
        self.mission = None
        if self.seeker is not None and self.get_parameter('mission').value == 'dig_dump':
            from rover_obstacle_avoidance.mission import Mission
            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self._mission_file = str(g('mission_file'))
            replay = Mission.load(self._mission_file) if g('mission_replay') else None
            self.mission = Mission(str(g('mission_steps')), replay=replay)
            self._bucket = None
            self._bucket_pub = self.create_publisher(String, '/excavator/cmd', 10)
            self.create_subscription(String, '/excavator/status',
                                     lambda m: setattr(self, '_bucket', m.data.split()[0]), 10)
            self._held = False
            self.get_logger().info(
                f'mission: {g("mission_steps")}' + (f'; replaying {self._mission_file}' if replay else ''))
        self._map, self._trail, self._map_drawn = None, [], 0.0
        port = int(self.get_parameter('map_port').value)
        if port > 0 and self.seeker is not None:
            from rover_obstacle_avoidance.map_view import MapServer
            self._map = MapServer(port, log=self.get_logger().info)
            if self._map.httpd is None:
                self._map = None
        self._legacy_pub = self.create_publisher(String, '/rover_cmd', 10)
        self._status_pub = self.create_publisher(String, '/nav_status', 10)

        # Independent of the scan: if scans stop arriving, something still has
        # to command zero, and it cannot be the scan callback.
        self.create_timer(0.1, self._watchdog)
        self.create_timer(float(self.get_parameter('status_period').value),
                          self._publish_status)

        footprint = self.footprint
        self.get_logger().info(
            f'LiDAR navigator up{" (seeking the marker)" if self.seeker else ""}.'
            f' Body {footprint.length:.2f}x{footprint.width:.2f}m, margin '
            f'{footprint.margin:.2f}m, turning circle '
            f'{footprint.rotation_radius * 2:.2f}m. '
            f'Laser yaw offset {math.degrees(self.yaw_offset):.0f}deg.')
        self.get_logger().info(
            'Waiting for /imu/yaw. Until it arrives, turns are dead-reckoned '
            f'from the commanded rate. require_imu={self.require_imu}.')
        if self.shadow_mode:
            self.get_logger().warn(
                'SHADOW MODE: planning normally but publishing zero. '
                'Set shadow_mode:=false to let it drive.')

    def _planner_config(self):
        """Build a :class:`PlannerConfig` from the declared parameters."""
        values = {name: self.get_parameter(name).value
                  for name, _ in _PLANNER_PARAMS}
        radii = tuple(float(r) for r in self.get_parameter('arc_radii').value)
        if not radii or any(r <= 0.0 for r in radii):
            raise ValueError('arc_radii must all be positive')
        values['arc_radii'] = radii
        return PlannerConfig(**values)

    # ------------------------------------------------------------ callbacks
    def _hand_cb(self, msg):
        """Cache hand detection; the camera pairing builds on this."""
        self.hand_detected = bool(msg.data)

    def _yaw_cb(self, msg):
        """Cache the measured heading and when it arrived."""
        self.last_yaw = float(msg.data)
        self.last_yaw_time = self.get_clock().now()
        if not self._imu_seen:
            self._imu_seen = True
            self.get_logger().info(
                'IMU heading received: turns will be measured, not guessed.')

    def _fresh_yaw(self):
        """Return the heading if it can still be trusted, else None."""
        if self.last_yaw_time is None:
            return None
        age = (self.get_clock().now() - self.last_yaw_time).nanoseconds / 1e9
        if age > self.imu_timeout:
            self.get_logger().error(
                f'no IMU heading for {age:.2f}s: falling back to dead '
                f'reckoning, turns will be approximate',
                throttle_duration_sec=5.0)
            return None
        return self.last_yaw

    def _target_cb(self, msg):
        """Cache the line of sight to the marker and when it was seen.

        The ray's yaw is the bearing; its position is the camera. The stamp
        is the frame's capture time, or arrival if the camera left it unset.
        """
        q = msg.pose.orientation
        bearing = 2.0 * math.atan2(q.z, q.w)
        self.last_sighting = Sighting(
            bearing, (msg.pose.position.x, msg.pose.position.y))
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds == 0:
            stamp = self.get_clock().now()
        self.last_sighting_stamp = stamp

    def _hazards_cb(self, msg):
        """Hazard points in the body frame of the frame they came from."""
        if self.seeker is None:            # an empty frame still clears (hazard_clear_view)
            return
        if not self.camera_ready():
            return
        age = (self.get_clock().now()
               - Time.from_msg(msg.header.stamp)).nanoseconds / 1e9
        points = [(p.position.x, p.position.y) for p in msg.poses]
        groups = [int(round(p.position.z)) for p in msg.poses]
        kinds = [int(round(p.orientation.z)) for p in msg.poses]
        self.seeker.add_hazards(points, age=min(1.0, max(0.0, age)),
                                groups=groups, kinds=kinds)

    def camera_ready(self):
        warm = float(self.get_parameter('camera_warmup').value)
        return time.monotonic() - self._born >= warm and not getattr(self, '_starting', True)

    def _sighting(self):
        """Latest sighting and how long ago it was captured (s)."""
        if self.last_sighting_stamp is None:
            return None, None
        age = (self.get_clock().now()
               - self.last_sighting_stamp).nanoseconds / 1e9
        return self.last_sighting, max(0.0, age)

    def _enable_cb(self, msg):
        """Allow anything to pause the rover without killing the node."""
        enabled = bool(msg.data)
        if enabled != self.enabled:
            self.get_logger().warn(
                f'navigation {"ENABLED" if enabled else "PAUSED"} by /nav_enable')
            # Coming back from a pause with a stale committed manoeuvre would
            # resume a move planned against a scan from before the pause.
            if enabled:
                if self.seeker is not None:
                    self.seeker.resume()
                else:
                    self.planner.reset(keep_heading=True)
        self.enabled = enabled

    def _draw_map(self, points, decision):
        """The top-down map (map_view.py) at ~3 Hz: scan, remembered hazards,
        footprint, trail, path -- all in the start frame."""
        sk = self.seeker
        if sk._yaw is None:
            return
        x, y, yaw = float(sk._pose[0]), float(sk._pose[1]), float(sk._yaw)
        if not self._trail or math.hypot(x - self._trail[-1][0], y - self._trail[-1][1]) > 0.03:
            self._trail.append((x, y))
            del self._trail[:-600]
        now = time.monotonic()
        if now - self._map_drawn < 0.3:
            return
        self._map_drawn = now
        from rover_obstacle_avoidance.map_view import render
        c, s = math.cos(yaw), math.sin(yaw)
        scan = [(x + c * a - s * b, y + s * a + c * b) for a, b in points[:2000]]
        memory = [(v[0], v[1]) for v in list(sk.hazards._cells.values()) if v[4]]
        fp = [(sk.footprint.front, sk.footprint.half_width), (sk.footprint.front, -sk.footprint.half_width),
              (-sk.footprint.rear, -sk.footprint.half_width), (-sk.footprint.rear, sk.footprint.half_width)]
        cfg = sk.config
        tof = None
        if sk._tof is not None:
            reach = cfg.tof_x + cfg.tof_height / math.tan(math.radians(cfg.tof_angle_deg))
            tof = ((x + c * reach, y + s * reach), sk._tof, sk.tof_flat(), cfg.tof_drop)
        cands = [tuple(p) for _, pts in sk._cam_craters for p in pts]
        self._map.show(render((x, y, yaw), fp, scan=scan, memory=memory, trail=self._trail,
                              path=getattr(sk, 'path_world', []), status=decision.reason,
                              candidates=cands, tof=tof))

    def _scan_cb(self, msg):
        """Plan from one scan and publish the result."""
        now = self.get_clock().now()
        if self.last_scan_time is None:
            dt = float(msg.scan_time) or 0.1
        else:
            dt = (now - self.last_scan_time).nanoseconds / 1e9
        self.last_scan_time = now
        valid = sum(1 for r in msg.ranges if math.isfinite(r) and r > msg.range_min)
        if valid < int(self.get_parameter('min_valid_returns').value):
            self._cmd_pub.publish(Twist())
            self.get_logger().error(f'LiDAR scan with {valid} valid returns: holding still '
                                    f'(a broken scan is not free space)', throttle_duration_sec=2.0)
            return
        if self.scan_filter is not None and dt > self.temporal_reset_gap:
            self.scan_filter.reset()
        # A wild dt corrupts both the dead reckoning and the settle timers.
        dt = min(max(dt, 0.01), 0.5)
        rotation = self._rotation_since_last_scan(dt)

        points = prepare_scan(
            msg.ranges, msg.angle_min, msg.angle_increment,
            msg.range_min, msg.range_max, self.footprint,
            yaw_offset=self.yaw_offset, max_range=self.max_range,
            despeckle_radius=float(self.get_parameter('despeckle_radius').value),
            protect_within=float(self.get_parameter('protect_within').value),
            self_extra=float(self.get_parameter('lidar_self_extra').value),
            despeckle_method=self.despeckle_method,
            scan_filter=self.scan_filter, rotation=rotation)

        waited = (now - self._started).nanoseconds / 1e9
        if self._self_mask is not None:
            if waited < self._self_learn:
                self._self_mask.learn(points)
            elif not self._self_frozen:
                self._self_frozen = True
                n = self._self_mask.freeze()
                self.get_logger().info(f'self mask: {n} cells of the rover itself ignored')
            points = self._self_mask.apply(points)
        # Anything that will swallow the command has to be known before
        # planning, so the planner is told whether its decision will actually
        # reach the wheels rather than assuming it did.
        yaw = self._fresh_yaw()
        waiting_for_imu = (not self._imu_seen
                           and waited < self.wait_for_imu)
        blocked_by_imu = (self.require_imu and yaw is None) or waiting_for_imu
        learning = self._self_mask is not None and not self._self_frozen
        self._starting = waiting_for_imu or blocked_by_imu or learning
        suppressed = (self.shadow_mode or not self.enabled or blocked_by_imu or learning
                      or (self.hand_detected and self.stop_on_hand))
        if self.seeker is not None:
            sighting, age = self._sighting()
            decision = self.seeker.update(points, dt, yaw=yaw,
                                          sighting=sighting, sighting_age=age,
                                          executed=not suppressed)
        else:
            decision = self.planner.plan(points, dt=dt,
                                         executed=not suppressed, yaw=yaw)
        self.last_decision = decision
        if self.mission is not None and self.seeker._yaw is not None and not suppressed:
            sk = self.seeker
            goals, command, hold = self.mission.step(
                (sk._pose[0], sk._pose[1], sk._yaw), sk.goal_reached, self._bucket, dt)
            if goals is not None:
                sk.resume()
                sk.set_goals(goals)
                self.get_logger().info(f'mission {self.mission.phase}: goals {goals}')
            if command is not None:
                self._cmd_pub.publish(Twist())
                self._bucket_pub.publish(String(data=command))
                self.get_logger().info(f'mission {self.mission.phase}: {command}')
                try:
                    self.mission.save(self._mission_file)
                except OSError as err:
                    self.get_logger().error(f'mission path not saved: {err}')
            if hold:                                  # the bucket drives the wheels (or done)
                if not self._held:
                    self._cmd_pub.publish(Twist())
                self._held = True
                if self._map is not None:
                    self._draw_map(points, decision)
                self._publish_status()
                return
            self._held = False
        if self._map is not None and self.seeker is not None:
            self._draw_map(points, decision)
        # evaluations are only attached when the planner actually re-planned,
        # so this stays quiet while a manoeuvre is being held.
        if self.log_evaluations and decision.evaluations:
            self._log_evaluations(decision)
        if self.seeker is not None:
            # Seek steps last a fraction of a second: status every change, so
            # a recording has every step, not one in five.
            step = (decision.state, decision.action)
            now_s = time.monotonic()
            if step != self._last_step or now_s - getattr(self, '_status_at', 0.0) > 0.5:
                self._status_at = now_s
                self._publish_status()
            if step != self._last_step:
                self._last_step = step
                self.get_logger().info(
                    f'[{decision.state}] {decision.action} :: '
                    f'{decision.reason}')

        if self.hand_detected and self.stop_on_hand:
            self._publish(0.0, 0.0, decision, 'HAND DETECTED: holding still')
            return
        if waiting_for_imu:
            self._publish(0.0, 0.0, decision,
                          f'holding still while the gyro calibrates '
                          f'({waited:.0f}/{self.wait_for_imu:.0f}s)')
            return
        if blocked_by_imu:
            self._publish(0.0, 0.0, decision,
                          'require_imu is set and no fresh heading: holding')
            return
        if learning:
            self._publish(0.0, 0.0, decision,
                          f'holding still: learning its own LiDAR returns '
                          f'({waited:.0f}/{self._self_learn:.0f}s)')
            return
        if not self.enabled:
            # one stop, then quiet: the dashboard drives by hand while paused
            if not self._paused_stop_sent:
                self._publish(0.0, 0.0, decision, 'paused by /nav_enable')
                self._paused_stop_sent = True
            else:
                self._publish_status()
            return
        self._paused_stop_sent = False
        if self.shadow_mode:
            self._publish(0.0, 0.0, decision,
                          f'SHADOW: would {decision.action} '
                          f'(v={decision.linear:.2f} w={decision.angular:.2f})')
            return
        self._publish(decision.linear, decision.angular, decision,
                      decision.reason)

    def _rotation_since_last_scan(self, dt):
        """Yaw change since the previous scan, for the temporal filter.

        Measured from /imu/yaw when it is fresh; otherwise the last
        commanded rate times dt, which is what the planner itself assumes.
        """
        yaw = self._fresh_yaw()
        previous, self._filter_yaw = self._filter_yaw, yaw
        if yaw is not None and previous is not None:
            return math.atan2(math.sin(yaw - previous),
                              math.cos(yaw - previous))
        decision = self.last_decision
        if decision is None or self.shadow_mode or not self.enabled:
            return 0.0
        return decision.angular * dt

    def _log_evaluations(self, decision):
        """Say what every candidate manoeuvre offered, and why it lost."""
        parts = []
        for evaluation in decision.evaluations:
            name = evaluation.primitive.name
            if evaluation.feasible:
                parts.append(f'{name}=OK[score {evaluation.score:.2f} '
                             f'd{evaluation.free_distance:.2f} '
                             f'clr{evaluation.min_clearance:.2f}]')
            else:
                parts.append(f'{name}=no[{evaluation.reason}]')
        self.get_logger().info(
            f'CHOSE {decision.action} ({decision.state}) from: '
            + ' '.join(parts))

    def _watchdog(self):
        """Stop the rover when the LiDAR goes quiet."""
        if self.last_scan_time is None:
            return
        age = (self.get_clock().now() - self.last_scan_time).nanoseconds / 1e9
        if age > self.scan_timeout:
            twist = Twist()
            self._cmd_pub.publish(twist)
            self._legacy_pub.publish(String(data='STOP'))
            self.get_logger().error(
                f'no scan for {age:.2f}s: stopping (planner blind)',
                throttle_duration_sec=2.0)

    # ------------------------------------------------------------- plumbing
    def _publish(self, linear, angular, decision, reason):
        """Publish the command, the legacy string, and a throttled log line."""
        twist = Twist()
        twist.linear.x = float(linear)
        twist.angular.z = float(angular)
        self._cmd_pub.publish(twist)
        self._legacy_pub.publish(String(data=self._legacy_word(linear, angular)))

        now = self.get_clock().now()
        period = float(self.get_parameter('log_period').value)
        if (now - self._last_log).nanoseconds / 1e9 >= period:
            self._last_log = now
            self.get_logger().info(
                f'[{decision.state}] {decision.action} '
                f'v={linear:+.2f} w={angular:+.2f} '
                f'front={decision.front_distance:.2f}m :: {reason}')

    @staticmethod
    def _legacy_word(linear, angular):
        """Collapse a Twist into the String the old dashboard understands."""
        if linear == 0.0 and angular == 0.0:
            return 'STOP'
        if abs(linear) >= abs(angular) * 0.2:
            return 'FORWARD' if linear > 0.0 else 'BACKWARD'
        return 'LEFT' if angular > 0.0 else 'RIGHT'

    def _publish_status(self):
        """Emit a one-line machine-readable summary of the last decision."""
        decision = self.last_decision
        if decision is None:
            return
        turn_text = ('-' if decision.turn_remaining is None else
                     f'{math.degrees(decision.turn_remaining):+.0f}deg')
        if self.seeker is not None:
            def degrees(angle):
                return ('none' if angle is None else
                        f'{math.degrees(angle):+.1f}deg')
            seen = 'in_view' if self.seeker.marker_in_view else 'remembered'
            where = (f'seek={self.seeker.state} '
                     f'target={degrees(self.seeker.target)} '
                     f'yaw={degrees(self.last_yaw)} marker={seen} '
                     f'enabled={self.enabled} starting={getattr(self, "_starting", True)} '
                     f'camera={"on" if self.camera_ready() else "warming"} ')
            if self.mission is not None:
                step = (self.mission.phase or 'waiting').replace(' ', '_')
                where += f'step={step} pose={self.seeker._pose[0]:.2f},{self.seeker._pose[1]:.2f} '
        else:
            gap = decision.gap
            gap_text = ('none' if gap is None else
                        f'{gap.width:.2f}m@'
                        f'{math.degrees(gap.centre_angle):+.0f}deg')
            where = (f'gap={gap_text} heading_off='
                     f'{math.degrees(self.planner.heading_offset):+.0f}deg '
                     f'imu={"yes" if self.planner.has_imu else "no"} ')
        self._status_pub.publish(String(
            data=(f'state={decision.state} action={decision.action} '
                  f'v={decision.linear:.3f} w={decision.angular:.3f} '
                  f'front={decision.front_distance:.2f} ' + where
                  + f'turn_left={turn_text} '
                  f'shadow={self.shadow_mode} hand={self.hand_detected} '
                  f'reason={decision.reason}')))

    def destroy_node(self):
        """Leave the motor bus holding a zero, whatever happens above."""
        try:
            self._cmd_pub.publish(Twist())
            self._legacy_pub.publish(String(data='STOP'))
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    """Run the LiDAR navigator node."""
    rclpy.init(args=args)
    node = LidarNavigatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('interrupted, stopping rover')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

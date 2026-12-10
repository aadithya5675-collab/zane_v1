r"""Bring up the rover.

Two mutually exclusive driving modes, selected with ``mode``:

``teleop``      the original stack -- rover_teleop issues String commands,
                obstacle_avoidance_node vetoes them against the scan.
``autonomous``  lidar_navigator_node drives on its own from the scan.

They are exclusive on purpose. Both publish Twist to /cmd_vel_safe, and two
publishers on the topic that reaches the motors means the rover obeys
whichever message arrived last -- which is to say, neither of them. Launching
one or the other is the only safe arrangement.

The navigator starts in shadow mode unless ``shadow_mode:=false`` is passed,
so ``mode:=autonomous`` on its own plans and publishes zero. Letting it drive
is a second, separate decision.

Examples:
  ros2 launch rover_obstacle_avoidance rover_navigation.launch.py
  ros2 launch rover_obstacle_avoidance rover_navigation.launch.py \\
      mode:=autonomous
  ros2 launch rover_obstacle_avoidance rover_navigation.launch.py \\
      mode:=autonomous shadow_mode:=false enable_motor_output:=true
  ros2 launch rover_obstacle_avoidance rover_navigation.launch.py \\
      mode:=autonomous log_evaluations:=true

Launch arguments are passed as ``name:=value``. ``ros2 launch`` has no ``-p``
flag -- that belongs to ``ros2 run`` -- and passing one here launches the
defaults instead of what was asked for.

The Gazebo simulation (sim/gazebo) runs this same file with
``use_sim_time:=true start_lidar:=false`` and its own ``params_file``: this
config plus the one sim-only line (the camera comes from a topic).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    """Build the launch description for the selected mode."""
    pkg_dir = get_package_share_directory('rover_obstacle_avoidance')
    config_file = LaunchConfiguration('params_file')

    mode = LaunchConfiguration('mode')
    autonomous = PythonExpression(["'", mode, "' == 'autonomous'"])
    teleop = PythonExpression(["'", mode, "' == 'teleop'"])

    arguments = [
        DeclareLaunchArgument(
            'mode', default_value='teleop',
            choices=['teleop', 'autonomous'],
            description='teleop: operator drives with scan veto. '
                        'autonomous: the LiDAR navigator drives.'),
        DeclareLaunchArgument(
            'enable_motor_output', default_value='false',
            description='Activate PWM motor output. Leave false on a bench.'),
        DeclareLaunchArgument(
            'shadow_mode', default_value='true',
            description='Autonomous mode only: plan but publish zero.'),
        DeclareLaunchArgument(
            'serial_port', default_value='/dev/ttyUSB0',
            description='Serial port for the RPLIDAR.'),
        DeclareLaunchArgument(
            # Measured 2026-09-18: Standard returns ~25 of 360 beams and sees
            # 4.3 m; Sensitivity returns ~700 of 1080 and sees 15.8 m. The
            # planner was being starved of two thirds of the room.
            'scan_mode', default_value='Sensitivity',
            description='RPLIDAR scan mode. Sensitivity gives by far the '
                        'densest returns on this unit.'),
        DeclareLaunchArgument(
            'seek_marker', default_value='false',
            description='Autonomous mode: find the ArUco marker and drive '
                        'to it (runs marker_node on the webcam).'),
        DeclareLaunchArgument(
            'camera_hazards', default_value='true',
            description='Seek: plan round the rocks, craters and obstacles the '
                        'camera finds (/camera/hazards, docs/CAMERA_HAZARDS.md). '
                        'false: the camera still detects and draws them on the '
                        'debug stream, the navigator ignores them.'),
        DeclareLaunchArgument(
            'frame_dump', default_value='',
            description='marker_node: save raw frames + LiDAR scans here for '
                        'the hazard detector real training data '
                        '(tools/label_pairs.py); empty = off.'),
        DeclareLaunchArgument(
            'use_camera', default_value='true',
            description='Run the camera node.'),
        DeclareLaunchArgument(
            'realtime_motor', default_value='true',
            description='Run the motor driver at SCHED_FIFO pinned to one '
                        'core. Set false if the motors buzz or creep at a '
                        'standstill: see _request_realtime_scheduling.'),
        DeclareLaunchArgument(
            'log_evaluations', default_value='false',
            description='Log every candidate manoeuvre and why it was '
                        'rejected, each time the planner re-plans.'),
        DeclareLaunchArgument(
            'use_imu', default_value='true',
            description='Run the MPU6050 node, so turns are measured rather '
                        'than dead-reckoned. The rover will start and drive '
                        'without it; the turns are just less exact.'),
        DeclareLaunchArgument(
            'require_imu', default_value='false',
            description='Hold the rover still unless a fresh IMU heading is '
                        'arriving. For runs only worth doing measured.'),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(pkg_dir, 'config', 'rover_params.yaml'),
            description='Parameter file for every node.'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Run every node on /clock (the Gazebo simulation).'),
        DeclareLaunchArgument(
            'start_lidar', default_value='true',
            description='Start sllidar_node. False when something else '
                        'publishes /scan (the Gazebo simulation).'),
        DeclareLaunchArgument(
            'scan_clock', default_value='false',
            description='Camera-only rover (no LiDAR): publish empty /scan at '
                        '10 Hz so the navigator loop runs (empty_scan).'),
        DeclareLaunchArgument(
            'excavator', default_value='true',
            description='Start the bucket servos node (excavator_node, GPIO 18/19).'),
    ]

    # The LiDAR sits at the centre of the deck, so the only transform between
    # base_link and laser is its height and its 180 degree mounting yaw.
    tf_laser_node = Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='base_link_to_laser',
        arguments=['0.0', '0.04', '0.30', '0.0', '0.0', '0.0',   # 2026-12-09 mount
                   'base_link', 'laser'])

    lidar_node = Node(
        package='sllidar_ros2', executable='sllidar_node', name='sllidar_node',
        parameters=[{
            'serial_port': LaunchConfiguration('serial_port'),
            'serial_baudrate': 115200,
            'frame_id': 'laser',
            'inverted': False,
            'angle_compensate': True,
            'scan_mode': LaunchConfiguration('scan_mode'),
        }], output='screen',
        condition=IfCondition(LaunchConfiguration('start_lidar')))

    # The core pinning and the real-time priority travel together: pinning
    # only matters because the thread is real-time, and a real-time thread
    # sharing one core with the ROS executor is what makes them suspect. Both
    # are switched by the same argument so a test cannot half-apply them.
    realtime_motor = LaunchConfiguration('realtime_motor')
    motor_driver_node = Node(
        package='rover_obstacle_avoidance', executable='rover_motor_driver',
        name='rover_motor_driver',
        parameters=[config_file,
                    {'enable_motor_output':
                     LaunchConfiguration('enable_motor_output'),
                     'realtime_scheduling': realtime_motor}],
        output='screen',
        prefix=['taskset -c 3'],
        condition=IfCondition(realtime_motor))

    motor_driver_node_plain = Node(
        package='rover_obstacle_avoidance', executable='rover_motor_driver',
        name='rover_motor_driver',
        parameters=[config_file,
                    {'enable_motor_output':
                     LaunchConfiguration('enable_motor_output'),
                     'realtime_scheduling': False}],
        output='screen',
        condition=UnlessCondition(realtime_motor))

    # The IMU node calibrates the gyro's zero at startup and the rover must be
    # still while it does, so it is brought up with everything else rather
    # than started by hand after the rover has been nudged into place.
    imu_node = Node(
        package='rover_obstacle_avoidance', executable='imu_node',
        name='rover_imu',
        parameters=[config_file], output='screen',
        condition=IfCondition(LaunchConfiguration('use_imu')))

    navigator_node = Node(
        package='rover_obstacle_avoidance', executable='lidar_navigator_node',
        name='lidar_navigator',
        on_exit=Shutdown(reason='navigator died: stopping everything, motors included'),
        parameters=[config_file,
                    {'shadow_mode': LaunchConfiguration('shadow_mode'),
                     'require_imu': LaunchConfiguration('require_imu'),
                     'seek_marker': LaunchConfiguration('seek_marker'),
                     'seek_camera_hazards':
                         LaunchConfiguration('camera_hazards'),
                     'log_evaluations':
                         LaunchConfiguration('log_evaluations')}],
        output='screen',
        condition=IfCondition(autonomous))

    avoidance_node = Node(
        package='rover_obstacle_avoidance', executable='obstacle_avoidance_node',
        name='obstacle_avoidance_node',
        parameters=[config_file], output='screen',
        condition=IfCondition(teleop))

    teleop_node = Node(
        package='rover_obstacle_avoidance', executable='rover_teleop',
        name='rover_teleop', output='screen',
        condition=IfCondition(teleop))

    seek = LaunchConfiguration('seek_marker')
    image_node = Node(
        package='rover_obstacle_avoidance', executable='image_processing_node',
        name='image_processing_node', output='screen',
        prefix=['taskset -c 0,1,2'],
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('use_camera'), "' == 'true' and '",
            seek, "' != 'true'"])))

    marker_node = Node(
        package='rover_obstacle_avoidance', executable='marker_node',
        name='marker_node',
        parameters=[config_file,
                    {'frame_dump_dir': LaunchConfiguration('frame_dump')}],
        output='screen',
        prefix=['taskset -c 0,1,2'],
        condition=IfCondition(seek))

    scan_clock_node = Node(
        package='rover_obstacle_avoidance', executable='empty_scan',
        name='empty_scan', output='screen',
        condition=IfCondition(LaunchConfiguration('scan_clock')))

    tof_node = Node(
        package='rover_obstacle_avoidance', executable='tof_node',
        name='tof', output='screen')
    excavator_node = Node(
        package='rover_obstacle_avoidance', executable='excavator_node',
        name='excavator', parameters=[config_file], output='screen',
        prefix=['taskset -c 3'],    # with the motor driver, away from the camera's cores
        condition=IfCondition(LaunchConfiguration('excavator')))

    return LaunchDescription(arguments + [
        SetParameter(name='use_sim_time',
                     value=LaunchConfiguration('use_sim_time')),
        tf_laser_node, lidar_node, motor_driver_node, motor_driver_node_plain,
        imu_node, navigator_node, avoidance_node, teleop_node, image_node,
        marker_node, scan_clock_node, excavator_node, tof_node,
    ])

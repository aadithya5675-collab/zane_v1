"""Drive to the ArUco marker, avoiding obstacles. Motors ON, no shadow mode.

    ros2 launch rover_obstacle_avoidance seek.launch.py

If marker id 0 is not in view at the start, the rover turns on the spot
until the camera sees it -- that first time only. It then drives to it by
gyro heading, sidestepping obstacles the LiDAR finds, and stops 15 cm short
of the marker's board. A lost marker is not searched for again: the
remembered heading (and, once the LiDAR has found the board, its position)
carries on. See marker_seek.py.

This is rover_navigation.launch.py with mode:=autonomous seek_marker:=true
shadow_mode:=false enable_motor_output:=true use_camera:=false. Any of those
can still be overridden on the command line, e.g. shadow_mode:=true for a
dry run. The scan watchdog, command watchdog and IMU fallback are unchanged.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Bring up the full stack in drive-to-marker mode."""
    main = os.path.join(get_package_share_directory('rover_obstacle_avoidance'),
                        'launch', 'rover_navigation.launch.py')
    defaults = {
        'mode': 'autonomous',
        'seek_marker': 'true',
        'shadow_mode': 'false',
        'enable_motor_output': 'true',
        'use_camera': 'false',
        # plan round what the camera finds (operator 2026-11-19: the next run
        # uses the camera); false = watch only: it still detects and draws on
        # http://<pi>:8080/
        'camera_hazards': 'true',
        # save raw frames + scans here (training data); '' = off
        'frame_dump': '',
    }
    arguments = [DeclareLaunchArgument(name, default_value=value)
                 for name, value in defaults.items()]
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(main),
        launch_arguments={name: LaunchConfiguration(name)
                          for name in defaults}.items())
    return LaunchDescription(arguments + [include])

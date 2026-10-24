"""Drive to the ArUco marker, avoiding obstacles. Motors ON, no shadow mode.

    ros2 launch rover_obstacle_avoidance seek.launch.py

The rover turns on the spot until the camera sees marker id 0, then drives to
it round obstacles and stops about 1 m short. If it loses the marker it keeps
heading where it was for a few seconds, then searches again.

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
    }
    arguments = [DeclareLaunchArgument(name, default_value=value)
                 for name, value in defaults.items()]
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(main),
        launch_arguments={name: LaunchConfiguration(name)
                          for name in defaults}.items())
    return LaunchDescription(arguments + [include])

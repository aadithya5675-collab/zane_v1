import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_dir = get_package_share_directory('rover_obstacle_avoidance')
    config_file = os.path.join(pkg_dir, 'config', 'rover_params.yaml')

    enable_motor_arg = DeclareLaunchArgument(
        'enable_motor_output', default_value='true',
        description='Set true to activate GPIO PWM motor output.'
    )

    serial_port_arg = DeclareLaunchArgument(
        'serial_port', default_value='/dev/ttyUSB0',
        description='Serial port for RPLIDAR'
    )

    tf_laser_node = Node(
        package='tf2_ros', executable='static_transform_publisher',
        arguments=['0.16', '0.0', '0.15', '3.14159', '0.0', '0.0', 'base_link', 'laser']
    )

    lidar_node = Node(
        package='sllidar_ros2', executable='sllidar_node',
        parameters=[{
            'serial_port': LaunchConfiguration('serial_port'),
            'serial_baudrate': 115200, 'frame_id': 'laser',
            'inverted': False, 'angle_compensate': True, 'scan_mode': 'Standard'
        }], output='screen'
    )

    avoidance_node = Node(
        package='rover_obstacle_avoidance', executable='obstacle_avoidance_node',
        parameters=[config_file], output='screen'
    )

    motor_driver_node = Node(
        package='rover_obstacle_avoidance', executable='rover_motor_driver',
        parameters=[config_file, {'enable_motor_output': LaunchConfiguration('enable_motor_output')}],
        output='screen',
        prefix=['taskset -c 3']
    )

    teleop_node = Node(
        package='rover_obstacle_avoidance', executable='rover_teleop',
        output='screen',
    )

    image_node = Node(
        package='rover_obstacle_avoidance', executable='image_processing_node',
        output='screen',
        prefix=['taskset -c 0,1,2']
    )

    return LaunchDescription([
        enable_motor_arg, serial_port_arg,
        tf_laser_node, lidar_node, avoidance_node, motor_driver_node, teleop_node, image_node
    ])

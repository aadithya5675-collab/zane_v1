from glob import glob
from setuptools import find_packages, setup

package_name = 'rover_obstacle_avoidance'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/rover_navigation.launch.py',
            'launch/seek.launch.py',
        ]),
        ('share/' + package_name + '/config', [
            'config/rover_params.yaml',
        ]),
        # the camera hazard detector (docs/CAMERA_HAZARDS.md)
        ('share/' + package_name + '/models', glob('models/*.onnx')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zane',
    maintainer_email='zane@todo.todo',
    description='Rover LiDAR obstacle avoidance and autonomous local planning',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'obstacle_avoidance_node = rover_obstacle_avoidance.obstacle_avoidance_node:main',
            'rover_teleop = rover_obstacle_avoidance.rover_teleop:main',
            'image_processing_node = rover_obstacle_avoidance.image_processing_node:main',
            'rover_motor_driver = rover_obstacle_avoidance.rover_motor_driver:main',
            'lidar_navigator_node = rover_obstacle_avoidance.lidar_navigator_node:main',
            'imu_node = rover_obstacle_avoidance.imu_node:main',
            'marker_node = rover_obstacle_avoidance.marker_node:main',
            'tof_node = rover_obstacle_avoidance.tof_node:main',
            'excavator_node = rover_obstacle_avoidance.excavator_node:main',
            'empty_scan = rover_obstacle_avoidance.empty_scan:main',
        ],
    },
)

# Zane v1 (Rover Obstacle Avoidance)

This repository contains the ROS 2 package for the Zane v1 rover's obstacle avoidance and navigation stack.

## Contents
* `obstacle_avoidance_node.py`: Core node that processes LiDAR data (via `/scan` topic) and outputs navigation commands.
* `rover_motor_driver.py`: Interfaces with the physical motor driver using PWM.
* `rover_teleop.py`: Provides teleoperation capabilities.
* `image_processing_node.py`: Node for processing camera data.
* `launch/rover_navigation.launch.py`: Main launch file to bring up the entire stack.

## How to Build

Make sure you are in the workspace root and have sourced your base ROS 2 installation:
```bash
source /opt/ros/jazzy/setup.bash
colcon build
```

## How to Run

After building, source the local install overlay and launch the navigation stack:
```bash
source install/setup.bash
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py
```
> **Note:** By default, the launch file does not enable motor output to prevent unintended movement. 


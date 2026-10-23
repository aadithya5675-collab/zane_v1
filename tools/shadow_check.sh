#!/bin/bash
source /opt/ros/jazzy/setup.bash
source ~/zane_v1/install/setup.bash
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py   mode:=autonomous use_camera:=false > ~/shadow_check.log 2>&1 &
LAUNCH=$!
sleep 20
echo '===== nav_status ====='
timeout 6 ros2 topic echo /nav_status --once 2>&1 | head -3
echo '===== imu_status ====='
timeout 6 ros2 topic echo /imu/status --once 2>&1 | head -3
echo '===== imu node still alive? ====='
pgrep -c -f 'imu_node' || echo '0 (node exited - BAD)'
echo '===== retry messages ====='
grep -c 'retrying' ~/shadow_check.log
kill $LAUNCH 2>/dev/null
sleep 3

#!/bin/bash
source /opt/ros/jazzy/setup.bash
source ~/rover_ws/install/setup.bash
for MODE in Standard Express Boost Sensitivity Stability; do
  pkill -f sllidar_node 2>/dev/null; sleep 2
  nohup ros2 run sllidar_ros2 sllidar_node --ros-args \
    -p serial_port:=/dev/ttyUSB0 -p serial_baudrate:=115200 \
    -p frame_id:=laser -p angle_compensate:=true \
    -p scan_mode:=$MODE > /tmp/lidar_$MODE.log 2>&1 &
  sleep 7
  echo "===== $MODE ====="
  grep -h "current scan mode" /tmp/lidar_$MODE.log | tail -1
  grep -ih "error\|fail\|unsupport" /tmp/lidar_$MODE.log | tail -2
  python3 ~/zane_v1/tools/scan_density.py 15
done
pkill -f sllidar_node 2>/dev/null

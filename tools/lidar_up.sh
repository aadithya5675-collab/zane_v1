#!/bin/bash
# Start (or restart) the LiDAR in a detached tmux session.
MODE="${1:-Sensitivity}"
tmux kill-session -t lidar 2>/dev/null
pkill -f sllidar_node 2>/dev/null
sleep 2
tmux new-session -d -s lidar "source /opt/ros/jazzy/setup.bash; \
source ~/zane_v1/install/setup.bash; \
ros2 run sllidar_ros2 sllidar_node --ros-args \
 -p serial_port:=/dev/ttyUSB0 -p serial_baudrate:=115200 \
 -p frame_id:=laser -p angle_compensate:=true \
 -p scan_mode:=$MODE 2>&1 | tee /tmp/lidar.log"
sleep 7
grep -h "current scan mode" /tmp/lidar.log | tail -1
tmux ls

#!/bin/bash
# Bring the rover stack up in a detached tmux session named "stack".
#
# Runs from a file rather than an ssh command line on purpose: pkill -f
# matches any process whose command line contains the pattern, and an ssh
# invocation carrying the node name in its arguments matches itself, so the
# cleanup kills the very shell doing the cleanup.
MODE="${1:-autonomous}"
MOTORS="${2:-false}"
SHADOW="${3:-true}"
CAMERA="${4:-false}"

tmux kill-session -t stack 2>/dev/null
tmux kill-session -t lidar 2>/dev/null
tmux kill-session -t nav 2>/dev/null
pkill -x sllidar_node 2>/dev/null
pkill -f "ros2 launch rover_obstacle_avoidance" 2>/dev/null
sleep 3

tmux new-session -d -s stack "source /opt/ros/jazzy/setup.bash; \
source ~/rover_ws/install/setup.bash; \
source ~/zane_v1/install/setup.bash; \
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py \
  mode:=$MODE enable_motor_output:=$MOTORS shadow_mode:=$SHADOW \
  use_camera:=$CAMERA 2>&1 | tee /tmp/stack.log"

echo "launched mode=$MODE motors=$MOTORS shadow=$SHADOW camera=$CAMERA"
sleep 16
tmux ls

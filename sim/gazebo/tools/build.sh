#!/usr/bin/env bash
# Build the rover's package and the simulation in ~/zane_sim/ws.
#   wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/build.sh
set -eo pipefail
source /opt/ros/jazzy/setup.bash
cd "$HOME/zane_sim/ws"
colcon build --symlink-install --packages-select rover_obstacle_avoidance zane_gazebo \
  --event-handlers console_direct- 2>&1 | tail -15

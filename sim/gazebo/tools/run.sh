#!/usr/bin/env bash
# Run the simulation: Gazebo, the emulated hardware, then the rover's own code driving to the marker.
#   wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh                 (GUI)
#   wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh gui:=false      (headless)
# Stop with Ctrl+C, or from another shell: bash ~/zane_sim/tools/kill_all.sh
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
bash "$HERE/kill_all.sh" >/dev/null 2>&1 || true
mkdir -p "$HOME/zane_sim/logs"
ros2 launch zane_gazebo sim.launch.py "$@" 2>&1 | tee "$HOME/zane_sim/logs/last_run.log"

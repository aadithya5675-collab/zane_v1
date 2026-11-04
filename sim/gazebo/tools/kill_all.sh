#!/usr/bin/env bash
# Stop the simulation and everything it started. Matches only this simulation's processes:
# the launch, anything run from ~/zane_sim (Gazebo with its world and GUI config, the
# emulated hardware, the rover's nodes) and the two nodes it names itself.
pats=("zane_gazebo sim.launch.py" "$HOME/zane_sim/" "__node:=zane_gz_bridge" "__node:=base_link_to_laser")
mine() {
  for p in "${pats[@]}"; do pgrep -af -- "$p"; done | grep -v "zane_sim/tools/" | awk '{print $1}' | sort -u
}
gone() {  # wait up to $1 s for everything to exit
  for _ in $(seq $(($1 * 2))); do [ -z "$(mine)" ] && return 0; sleep 0.5; done; return 1
}
[ -z "$(mine)" ] && { echo "nothing running"; exit 0; }
# Ctrl+C first; a launch started in the background of a script ignores SIGINT, so then
# SIGTERM, which ros2 launch also shuts down cleanly on; SIGKILL only for what is left.
pkill -INT -f "zane_gazebo sim.launch.py"
gone 6 || { pkill -TERM -f "zane_gazebo sim.launch.py"; gone 10; }
left=$(mine)
[ -n "$left" ] && kill -9 $left 2>/dev/null
rm -rf "${ZANE_SIM_ROOT:-/dev/shm/zane_sim}"
echo "stopped"

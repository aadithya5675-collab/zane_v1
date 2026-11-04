#!/usr/bin/env bash
# Copy the rover's package and the simulation into WSL (~/zane_sim), where they build and run.
#   from the repo root in PowerShell:  wsl -d Ubuntu-24.04 -- bash sim/gazebo/tools/sync.sh
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
[ -d "$REPO/src/rover_obstacle_avoidance" ] || { echo "not the zane_v1 repo: $REPO" >&2; exit 1; }
DEST=$HOME/zane_sim
mkdir -p "$DEST/ws/src" "$DEST/runs" "$DEST/logs"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' \
  "$REPO/src/rover_obstacle_avoidance/" "$DEST/ws/src/rover_obstacle_avoidance/"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude /models/zane_rover/meshes/ \
  "$REPO/sim/gazebo/zane_gazebo/" "$DEST/ws/src/zane_gazebo/"
# the rover's CAD meshes (sim/assets/rover_v2), which the model draws
mkdir -p "$DEST/ws/src/zane_gazebo/models/zane_rover/meshes"
rsync -a "$REPO"/sim/assets/rover_v2/*.stl "$DEST/ws/src/zane_gazebo/models/zane_rover/meshes/"
rsync -a --delete --exclude __pycache__ "$REPO/sim/gazebo/tools/" "$DEST/tools/"
sed -i 's/\r$//' "$DEST"/tools/*.sh
echo "synced $REPO -> $DEST"

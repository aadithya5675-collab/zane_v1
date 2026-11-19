#!/bin/bash
# A recorded seek drive: the launch, a bag and the camera's frame + scan pairs.
#   bash tools/drive_record.sh start NAME [camera_hazards=true]  (false = camera watch-only)
#   bash tools/drive_record.sh stop
# NAME -> ~/pairs/NAME (marker_node frame_dump), ~/bags/NAME, /tmp/seek_NAME.log.
# Runs in tmux sessions "seek" and "bag"; stop sends Ctrl-C to both (the
# launch forwards SIGINT; the motor driver goes to neutral).
set -u
case "${1:-}" in
start)
    NAME=$2
    HAZ=${3:-true}
    tmux kill-session -t lidar 2>/dev/null
    tmux kill-session -t seek 2>/dev/null
    tmux kill-session -t bag 2>/dev/null
    sleep 2
    mkdir -p ~/bags ~/pairs
    tmux new-session -d -s seek "source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash; \
ros2 launch rover_obstacle_avoidance seek.launch.py camera_hazards:=$HAZ frame_dump:=$HOME/pairs/$NAME 2>&1 | tee /tmp/seek_$NAME.log"
    sleep 3
    tmux new-session -d -s bag "source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash; \
ros2 bag record -o $HOME/bags/$NAME /scan /imu/yaw /cmd_vel_safe /nav_status /camera/hazards /target/ray /target/status"
    echo "started $NAME (camera_hazards:=$HAZ)"
    ;;
stop)
    tmux send-keys -t seek C-c 2>/dev/null
    tmux send-keys -t bag C-c 2>/dev/null
    sleep 5
    tmux kill-session -t seek 2>/dev/null
    tmux kill-session -t bag 2>/dev/null
    echo stopped
    ;;
*)
    echo "usage: $0 start NAME [camera_hazards] | stop" >&2
    exit 1
    ;;
esac

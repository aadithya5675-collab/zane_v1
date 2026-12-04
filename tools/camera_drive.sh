#!/bin/bash
# Camera-only drive on the 2026-12-04 rover: forward along the start heading at
# the seek's slow speed, steering round what the camera finds; no LiDAR (an
# empty /scan paces the navigator), no marker, no search turn. Runs until stopped.
#   bash tools/camera_drive.sh start NAME     (bag + frame dump under NAME)
#   bash tools/camera_drive.sh stop
# Annotated camera view: http://<pi>:8080/
case "${1:-}" in
start)
    NAME=${2:-cam$(date +%H%M)}
    tmux kill-session -t drive 2>/dev/null; tmux kill-session -t bag 2>/dev/null
    mkdir -p ~/bags ~/pairs
    tmux new-session -d -s drive "source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash; \
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py mode:=autonomous seek_marker:=true \
shadow_mode:=false enable_motor_output:=true use_camera:=false camera_hazards:=true \
start_lidar:=false scan_clock:=true excavator:=false frame_dump:=$HOME/pairs/$NAME 2>&1 | tee /tmp/drive_$NAME.log"
    sleep 3
    tmux new-session -d -s bag "source /opt/ros/jazzy/setup.bash; \
ros2 bag record -o $HOME/bags/$NAME /imu/yaw /cmd_vel_safe /nav_status /camera/hazards /target/status"
    echo "started $NAME"
    ;;
stop)
    tmux send-keys -t drive C-c 2>/dev/null; tmux send-keys -t bag C-c 2>/dev/null
    sleep 5
    tmux kill-session -t drive 2>/dev/null; tmux kill-session -t bag 2>/dev/null
    echo stopped
    ;;
*) echo "usage: $0 start [NAME] | stop" >&2; exit 1 ;;
esac

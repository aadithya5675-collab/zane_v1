#!/bin/bash
# LiDAR drive on the 2026-12 rover: forward along the start heading at the
# seek's slow speed, steering round what the LiDAR sees (its plane 30 cm up:
# the big things, all round -- turns are checked on it) and what the camera
# finds under that plane: low obstacles and craters (operator 2026-12-09;
# camera obstacles next to a LiDAR return are dropped, hazard_lidar_gate;
# nothing the camera saw is forgotten for not being seen again -- a low rock
# off to the side near the frame's edge was, and was driven into, fuse3) --
# the November LiDAR seek (camera only found the marker then) on today's
# body (bucket at the back) and LiDAR mount (beam zero forward, 2026-12-09).
#   bash tools/lidar_drive.sh start NAME     (bag + log under NAME)
#   bash tools/lidar_drive.sh stop
#   SHADOW=true bash tools/lidar_drive.sh start NAME   (sense + plan, motors off)
#   MISSION=1 bash tools/lidar_drive.sh start NAME     (6 m, dig, right 90, 4 m, dump; saves the path)
#   MISSION=1 REPLAY=1 bash tools/lidar_drive.sh start NAME   (the saved path, camera off)
#   SETFILE=overrides.yaml ... start NAME   ("key: value" lines; tools/rover_dashboard.py)
# Replay a run off the rover: tools/bag_export.py, then tools/replay_seek.py.
case "${1:-}" in
start)
    NAME=${2:-lidar$(date +%H%M)}
    tmux kill-session -t drive 2>/dev/null; tmux kill-session -t bag 2>/dev/null
    mkdir -p ~/bags
    P=$HOME/zane_v1/install/rover_obstacle_avoidance/share/rover_obstacle_avoidance/config/rover_params.yaml
    # the camera-only seek settings, back to the LiDAR ones (ROS -p loses to
    # the node-scoped yaml, so an edited copy)
    sed -E -e 's/^(    seek_camera_only_obstacles:).*/\1 false/' \
           -e 's/^(    seek_lidar_bumper:).*/\1 0.45/' \
           -e 's/^(    seek_max_backups:).*/\1 1/' \
           -e 's/^(    seek_hazard_clear_view:).*/\1 [0.0, 0.0, 0.0]/' \
           -e 's/^(    seek_grid_path:).*/\1 true/' \
           -e 's/^(    seek_grid_oriented:).*/\1 false/' \
           -e 's/^(    seek_hazard_max_age:).*/\1 1.0e9/' \
           -e 's/^(    seek_boxed_forget:).*/\1 0.0/' \
           -e 's/^(    seek_hazard_confirm:).*/\1 3/' \
           -e 's/^(    depth_kinds:).*/\1 [obstacle, crater]/' \
           -e 's/^(    hazard_classes:).*/\1 [obstacle, crater]/' "$P" > /tmp/lidar_params.yaml
    # recording first (and the run's exact settings beside it), so the
    # planner's first decisions are in the bag: tools/replay_seek.py
    # MISSION=1: the dig-and-dump mission (mission.py); REPLAY=1 as well:
    # follow the path saved by the last mission run, camera off
    RP=false; CAM=true; MS=false
    [ -n "${REPLAY:-}" ] && { RP=true; CAM=false; }
    [ -n "${MISSION:-}" ] && MS=true
    if [ "$MS" = true ]; then
        sed -i -E "s/^(    seek_tof_crater:.*)/\1\n    mission: dig_dump\n    mission_replay: $RP/" /tmp/lidar_params.yaml
    fi
    # SETFILE=path: "key: value" lines (tools/rover_dashboard.py) replace
    # those keys; keys not in the file go to the navigator (mission_steps,
    # start_paused, ...)
    if [ -n "${SETFILE:-}" ] && [ -f "$SETFILE" ]; then
        while IFS= read -r line; do
            k=${line%%:*}; v=${line#*: }
            [ -z "$k" ] || [ "$k" = "$line" ] && continue
            if grep -qE "^    $k:" /tmp/lidar_params.yaml; then
                python3 - "$k" "$v" <<'PY'
import re, sys
k, v = sys.argv[1], sys.argv[2]
p = '/tmp/lidar_params.yaml'
s = open(p).read()
open(p, 'w').write(re.sub(r'(?m)^(    ' + re.escape(k) + r':).*$', lambda m: m.group(1) + ' ' + v, s))
PY
            else
                python3 - "$k" "$v" <<'PY'
import sys
k, v = sys.argv[1], sys.argv[2]
p = '/tmp/lidar_params.yaml'
s = open(p).read()
a = '    seek_tof_crater:'
i = s.index('\n', s.index(a)) + 1
open(p, 'w').write(s[:i] + f'    {k}: {v}\n' + s[i:])
PY
            fi
        done < "$SETFILE"
    fi
    cp /tmp/lidar_params.yaml $HOME/bags/${NAME}_params.yaml
    # the bucket on its own first: its servos jump to idle at start, and with
    # the LiDAR, camera and depth model starting too the Pi browned out
    # (mission2, 2026-12-11)
    if [ "$MS" = true ]; then
        tmux kill-session -t bucket 2>/dev/null
        tmux new-session -d -s bucket "source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash; \
ros2 run rover_obstacle_avoidance excavator_node --ros-args -r __node:=excavator --params-file /tmp/lidar_params.yaml"
        sleep 8
    fi
    tmux new-session -d -s bag "source /opt/ros/jazzy/setup.bash; \
ros2 bag record -o $HOME/bags/$NAME /scan /imu/yaw /cmd_vel_safe /nav_status /camera/hazards /tof/range"
    sleep 2
    tmux new-session -d -s drive "source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash; \
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py mode:=autonomous seek_marker:=true \
shadow_mode:=${SHADOW:-false} enable_motor_output:=$([ "${SHADOW:-false}" = true ] && echo false || echo true) use_camera:=$CAM camera_hazards:=$CAM \
start_lidar:=true require_imu:=true excavator:=false params_file:=/tmp/lidar_params.yaml frame_dump:=$HOME/pairs/$NAME 2>&1 | tee /tmp/drive_$NAME.log"
    echo "started $NAME"
    ;;
stop)
    tmux send-keys -t drive C-c 2>/dev/null; tmux send-keys -t bag C-c 2>/dev/null
    sleep 5
    tmux kill-session -t drive 2>/dev/null; tmux kill-session -t bag 2>/dev/null
    tmux kill-session -t bucket 2>/dev/null
    echo stopped
    ;;
*) echo "usage: $0 start [NAME] | stop" >&2; exit 1 ;;
esac

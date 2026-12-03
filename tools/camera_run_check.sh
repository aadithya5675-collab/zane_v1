#!/bin/bash
# Before a camera run (docs/MORNING_TEST.md): the whole seek stack with the
# motors OFF (shadow_mode, motor output disabled) for ~25 s, then what the
# camera run depends on, on one screen. Nothing moves; run it anywhere.
#   bash tools/camera_run_check.sh
# * /target/status "hazards=N (T ms)": the detector's time per frame on this
#   Pi at hazard_size (640). Under ~250 ms keep it; else hazard_model
#   arena_v6_416x256.onnx with hazard_size: 416.
# * rates of /scan (~10 Hz), /imu/yaw, /camera/hazards (~3 Hz when it sees
#   something; silence = nothing detected or the detector is off)
# * the camera pose and the switches the nodes actually run with
set -u
source /opt/ros/jazzy/setup.bash
source ~/zane_v1/install/setup.bash
# our own sessions (tools/lidar_up.sh, tools/drive_record.sh) hold the LiDAR/camera
for s in lidar seek bag; do tmux kill-session -t $s 2>/dev/null; done
LOG=/tmp/camera_run_check.log
ros2 launch rover_obstacle_avoidance seek.launch.py shadow_mode:=true \
    enable_motor_output:=false > $LOG 2>&1 &
LAUNCH=$!
sleep 25
echo '== camera and detector (launch log)'
grep -E "camera hazards|camera /dev|camera .*fps|cannot open|cannot load" $LOG | sed 's/.*\] //' | head -6
echo '== /target/status -- hazards=N (ms) is the detection time'
for i in 1 2 3; do timeout 4 ros2 topic echo /target/status --once --field data 2>/dev/null | head -1; done
echo '== rates'
for t in /scan /imu/yaw /camera/hazards; do
    r=$(timeout 7 ros2 topic hz $t 2>/dev/null | grep -m1 "average rate")
    echo "$t ${r:-no messages}"
done
echo '== seek'
timeout 4 ros2 topic echo /nav_status --once --field data 2>/dev/null | head -1
echo '== camera pose in use (marker_node)'
for p in camera_height camera_pitch_deg camera_yaw_deg hazard_size hazard_conf; do
    echo "$p: $(ros2 param get /marker_node $p 2>/dev/null | sed 's/.*value is: //')"
done
echo '== switches (lidar_navigator)'
for p in seek_camera_hazards seek_lidar_odometry shadow_mode; do
    echo "$p: $(ros2 param get /lidar_navigator $p 2>/dev/null | sed 's/.*value is: //')"
done
echo '== errors in the log'
grep -iE "error|traceback|exception" $LOG | head -5
echo '== load'
uptime
kill -INT $LAUNCH 2>/dev/null
sleep 5
kill $LAUNCH 2>/dev/null
echo "full log: $LOG"

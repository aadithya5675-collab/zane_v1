#!/bin/bash
# Bench check of the core controller on the 2026-12-04 rover (docs/WIRING.md):
# motor driver, MPU6050 and the bucket servos, no autonomy. WHEELS OFF THE
# GROUND and the bucket clear: the servos move when you send them a command.
#   bash tools/core_check.sh            start the core in tmux "core", show status
#   bash tools/core_check.sh stop       stop it (servos go limp, ESCs neutral)
# Then, in another shell (source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash):
#   ros2 topic pub --once /excavator/cmd std_msgs/String "data: 'SET LIFT 150'"
#   ros2 topic pub --once /excavator/cmd std_msgs/String "data: 'STOW'"   (CARRY, DIG 2, DUMP, STOP, RELAX)
#   ros2 topic echo /excavator/status
#   ros2 topic echo /imu/yaw                      (turn the rover by hand: it changes)
#   ros2 topic pub -r 10 /cmd_vel_safe geometry_msgs/Twist "{linear: {x: 0.1}}"   (Ctrl-C: stops in 0.5 s)
set -u
if [ "${1:-}" = stop ]; then
    tmux send-keys -t core C-c 2>/dev/null; sleep 3; tmux kill-session -t core 2>/dev/null
    echo stopped; exit 0
fi
tmux kill-session -t core 2>/dev/null
# only the three core nodes: nothing else publishes wheel commands
P=$HOME/zane_v1/install/rover_obstacle_avoidance/share/rover_obstacle_avoidance/config/rover_params.yaml
R="ros2 run rover_obstacle_avoidance"
tmux new-session -d -s core "source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash; \
($R rover_motor_driver --ros-args --params-file $P -p enable_motor_output:=true & \
 $R imu_node --ros-args --params-file $P -r __node:=rover_imu & \
 $R excavator_node --ros-args --params-file $P -r __node:=excavator & wait) 2>&1 | tee /tmp/core.log"
sleep 12
source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash
echo '== nodes'; ros2 node list 2>/dev/null
echo '== /imu/yaw'; timeout 6 ros2 topic hz /imu/yaw 2>/dev/null | grep -m1 average || echo 'no gyro: check pins 1/3/5/6'
echo '== excavator'; timeout 4 ros2 topic echo /excavator/status --once --field data 2>/dev/null || echo 'no excavator status'
echo '== errors'; grep -iE 'error|fatal|traceback' /tmp/core.log | head -5
echo 'core running in tmux "core"; stop with: bash tools/core_check.sh stop'

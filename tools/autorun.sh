#!/bin/bash
# Power-on autonomous run (operator 2026-12-12), started by zane-autorun.service:
#   sensors + bucket + motors up PAUSED -> gyro calibrated and LiDAR self-mask
#   learned -> 20 s to step back -> GO: go 9 0; dig; go 4 -90; dump.
# LiDAR: obstacles. Camera: craters only (place and size), the ToF confirms.
# Watch / STOP ALL: http://<pi>:8095/   Stop: bash tools/lidar_drive.sh stop
# Off at boot: sudo systemctl disable zane-autorun
STEPS="${AUTORUN_STEPS:-go 9 0; dig; go 4 -90; dump}"
WAIT="${AUTORUN_WAIT:-20}"
source /opt/ros/jazzy/setup.bash
source "$HOME/zane_v1/install/setup.bash"
SET=/tmp/autorun_overrides.yaml
cat > "$SET" <<EOF
start_paused: true
mission_steps: "$STEPS"
seek_camera_hazards: true
depth_kinds: [crater]
hazard_classes: [crater]
seek_tof_crater: true
EOF
NAME="autorun_$(date +%m%d_%H%M%S)"
echo "$(date) autorun $NAME: $STEPS"
MISSION=1 SETFILE="$SET" bash "$HOME/zane_v1/tools/lidar_drive.sh" start "$NAME"
tmux new-session -d -s dash "source /opt/ros/jazzy/setup.bash; source $HOME/zane_v1/install/setup.bash; python3 $HOME/zane_v1/tools/rover_dashboard.py"
# start-up done (navigator status starting=False), then the wait, then GO
python3 - "$WAIT" <<'PY'
import sys, time
import rclpy
from std_msgs.msg import Bool, String
wait = float(sys.argv[1])
rclpy.init()
n = rclpy.create_node('autorun_go')
ready = {'ok': False}
n.create_subscription(String, '/nav_status', lambda m: ready.__setitem__('ok', 'starting=False' in m.data), 10)
go = n.create_publisher(Bool, '/nav_enable', 10)
start = time.monotonic()
while not ready['ok']:
    rclpy.spin_once(n, timeout_sec=0.5)
    if time.monotonic() - start > 180:
        print('navigator never became ready: not starting', flush=True)
        sys.exit(1)
print(f'ready after {time.monotonic() - start:.0f} s; GO in {wait:.0f} s', flush=True)
time.sleep(wait)
for _ in range(5):
    go.publish(Bool(data=True))
    rclpy.spin_once(n, timeout_sec=0.1)
print('GO', flush=True)
PY

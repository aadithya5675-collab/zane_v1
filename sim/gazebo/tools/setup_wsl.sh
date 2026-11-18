#!/usr/bin/env bash
# Fresh WSL Ubuntu 24.04 -> everything the simulation needs (ROS 2 Jazzy,
# Gazebo Harmonic via ros-gz, the Python modules the tools use), then sync +
# build the workspace. Re-runnable. From the repo root in PowerShell:
#   wsl -d Ubuntu-24.04 -- bash sim/gazebo/tools/setup_wsl.sh
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -q
sudo apt-get install -y -q software-properties-common curl rsync
sudo add-apt-repository -y universe
if [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu noble main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
  sudo apt-get update -q
fi
sudo apt-get install -y -q ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-tf2-ros \
  ros-jazzy-rosbag2-storage-mcap ros-jazzy-ament-index-python \
  python3-colcon-common-extensions python3-pytest python3-opencv python3-scipy \
  python3-matplotlib python3-yaml python3-flask python3-pip mesa-utils
# ONNX Runtime for the camera hazard detector (keeps Ubuntu's numpy 1.26, as on the Pi)
pip3 install --user --break-system-packages -q onnxruntime
# OpenCV with the current ArUco API (generateImageMarker, ArucoDetector), as on
# the Pi (5.0); Ubuntu's 4.6 lacks it. 4.10 still works with numpy 1.26.
pip3 install --user --break-system-packages -q "opencv-contrib-python==4.10.0.84" "numpy<2"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
bash "$REPO/sim/gazebo/tools/sync.sh"
bash "$HOME/zane_sim/tools/build.sh"
source "$HOME/zane_sim/tools/env.sh"
python3 -c "import cv2, numpy, scipy, onnxruntime; print('python ok', cv2.__version__, numpy.__version__)"
gz sim --versions
glxinfo -B 2>/dev/null | grep -E "renderer string" || true

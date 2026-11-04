# Source me: the environment the simulation runs in (WSL Ubuntu 24.04).
#   source ~/zane_sim/tools/env.sh
source /opt/ros/jazzy/setup.bash
[ -f "$HOME/zane_sim/ws/install/setup.bash" ] && source "$HOME/zane_sim/ws/install/setup.bash"
# gz-transport stays on this machine, apart from any other Gazebo running here
export GZ_IP=127.0.0.1 GZ_PARTITION=zane_sim
# render on the NVIDIA GPU through WSL's D3D12 bridge (the default is llvmpipe, the CPU)
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-} GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
# where the emulated GPIO chip and I2C bus live (a tmpfs)
export ZANE_SIM_ROOT=/dev/shm/zane_sim

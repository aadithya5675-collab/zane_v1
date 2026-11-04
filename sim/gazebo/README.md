# Zane in Gazebo

The rover's own ROS 2 code, unchanged, driving a simulated Zane through the marker course
of drives 11–13. Gazebo Harmonic does the physics and renders the sensors; the rover's
hardware is emulated underneath its real drivers, the way PX4 SITL runs the real flight
stack in the drone-swarm project (`HackOrbital-DroneSwarm/sim`):

```
 rover_obstacle_avoidance (unchanged)            emulated hardware (zane_gazebo)        Gazebo Harmonic
 ─────────────────────────────────────           ────────────────────────────────       ───────────────
 lidar_navigator_node ── /cmd_vel_safe ──▶ rover_motor_driver
                                            │ lgpio.tx_pwm(12|13, 50 Hz, duty)
                                            ▼
                                    hw/lgpio.py ─▶ /dev/shm/zane_sim/gpiochip4/gpio12,13
                                                   esc_sim: one pulse per 20 ms ──▶ /zane/esc/left|right
                                                   (ESC duty→volts, fitted to the floor)    4 × JointController
                                                                                             τ = kt·ke/R·(V/ke − ω)
                                                                                             (the OG555's own line)
 imu_node ── MPU6050 driver ── smbus2.i2c_rdwr
                                    hw/smbus2 ─▶ /dev/shm/zane_sim/i2c-1
                                                 mpu6050_sim: registers, reset, DLPF,  ◀── IMU sensor, 200 Hz
                                                 bias, noise, ±500 °/s, 16 bit
 (sllidar_node's place) ◀── /scan ──────────── rplidar_sim: 13.6 rev/s, 8 kHz        ◀── gpu_lidar, 40 Hz
                                                 samples, 5 mm noise, 8 % dropout,
                                                 sllidar's 1080-bin compensation
 marker_node ◀── ros:/sim/camera/image ─────── ros_gz_bridge                         ◀── camera 1280×720,
                                                                                         fx 690 px, 15 fps
```

| Gazebo | The rover's webcam (annotated by its own `aruco_target`) | A calibrated run, from ground truth |
|---|---|---|
| ![Gazebo](media/gazebo.png) | ![webcam](media/webcam.png) | ![run](media/calibrated_run.png) |

What runs as on the rover: `seek.launch.py` → `rover_navigation.launch.py`, the static
`base_link → laser` transform with its 180° yaw, `rover_motor_driver` (software PWM through
lgpio, exactly as `rover_params.yaml` configures it), `imu_node` with the `MPU6050` class
(reset, wake on the internal oscillator, accelerometer standby, 21 Hz low-pass, 500-sample
calibration, bias tracking), `lidar_navigator_node` with the heading seek, and
`marker_node` with the ArUco detector. Every parameter is `rover_params.yaml`'s; the
simulation lays exactly one line over it (`config/sim_overrides.yaml`: the camera is a
topic, `video_device: ros:/sim/camera/image`).

What is *not* the real thing:

| Part | Here | Why |
|---|---|---|
| RPLIDAR driver | `rplidar_sim` publishes `/scan` as `sllidar_node` would (its binning code ported) | emulating the A1's 8 kHz serial protocol (ultra capsules) was not worth it; everything from `/scan` on is real |
| Webcam capture | frames from a topic instead of V4L2 | WSL has no V4L2 loopback |
| OpenCV | 4.6 (Ubuntu's) — `aruco_target` falls back to `cv2.aruco.detectMarkers` | the Pi's has `ArucoDetector`; same detector |
| Body mass, CoM | 3.71 kg itemised estimate (`sim/arena3d.py`) | nobody has weighed the rover |
| Camera height and tilt | 0.22 m, 10° up | estimated; the yaw (3.9° left) and fx (690 px) are measured |
| Block and board heights | blocks 0.20 m, board 0.45 m with the marker centre at 0.30 m | the course is rebuilt from a LiDAR scan, which only sees the scan plane |

## The world

`worlds/marker_course.sdf` is generated from the first LiDAR scan of drive 12
(`src/rover_obstacle_avoidance/test/data/drive12_start.json`), the same data
`test/course_sim.py` drives: every surface becomes a solid (its face, 10 cm deep), paver
blocks 20 cm tall, walls and furniture 60 cm. The board is 0.31 m wide (drive 10's
measurement), with ArUco 4X4_50 id 0, 180 mm, on an A4 page, where the camera's line of
sight (corrected for the 3.9° mounting yaw) meets it. The rover starts where it stood:
origin, facing +x.

## The rover

`models/zane_rover`: the body is the tape measurement the planner uses — 51 cm from the
back to the bucket tip, 46 cm across the wheels, the LiDAR 30 cm behind the tip and 21 cm
from the back — with the CAD's 131 mm × 59 mm tyres on its 0.38 m wheelbase. The CAD
meshes (`sim/assets/rover_v2`) are the look only; the CAD assembly is 59.5 cm long, so
aligned on the wheels its deck and bucket reach ~7 cm past the measured front, where
nothing collides. Each wheel is driven by its own JointController in force mode, which is
the DC motor law: `p_gain` is the OG555's stiffness kt·ke/R (0.035 N m s/rad), the target
its no-load speed V/ke, `cmd_max` the ESC's current limit per motor (10 A, 1.25 N m); the
gearbox friction (kt × no-load current, 0.05 N m) is the joint's Coulomb friction and the
rotor's inertia (×20²) is in the wheel.

## Calibration

`config/esc_calibration.yaml` is fitted by `tools/calibrate.py` to what the rover did on
the floor. It drives the simulated rover the way the rover drives itself — a Twist through
the real `DutyProfile` to duties, duties through the ESC model to the wheels — on a flat
floor, and compares Gazebo's ground truth with the measurements:

| Floor measurement | Floor | Simulated |
|---|---|---|
| Straight, 7.81 / 7.85 / 7.90 / 8.00 % (2026-10-24, LiDAR-timed) | 0.07 / 0.25 / 0.40 / 0.55 m/s | 0.07 / 0.25 / 0.40 / 0.55 |
| Reverse, 7.18 / 7.15 / 7.10 % | 0.29 / 0.54 / 0.62 m/s | 0.29 / 0.54 / 0.62 |
| Pivot, commanded 0.30 / 0.38 / 0.45 / 0.60 / 0.80 rad/s (drive 11's turn table) | 0.048 / 0.176 / 0.288 / 0.528 / 0.848 rad/s | 0.054 / 0.190 / 0.308 / 0.562 / 0.851 |

The ESC's voltage at each measured duty is the fitted quantity for straight runs (the
first guess, back-EMF plus gearbox friction, already landed within a millimetre per second
— the motor model and the measurements agree). Pivots needed the tyre: with a rigid
Coulomb tyre the simulated rover turned 2.2–2.6× faster than the real one, because a tyre
that cannot slip turns every extra bit of wheel speed into rotation. On the floor the
tyres slip hard in a pivot. Gazebo's WheelSlip model (slip = 0.64 × F/N of the rolling
speed) with sideways friction μ 0.46 reproduces the turn table; straight runs, where the
tyres hardly push, are unaffected. An older pivot table (0.07 / 0.40 / 0.80 rad/s at
0.33 / 0.60 / 0.90 m/s a side) disagrees with drive 11's and is shown in the file, not
fitted.

## Install (Windows 11, WSL Ubuntu 24.04)

The drone-swarm setup (`HackOrbital-DroneSwarm/sim/setup/01_ros_gazebo.sh`) already
installed ROS 2 Jazzy with Gazebo Harmonic (`ros-jazzy-ros-gz`); nothing else is needed.
From the repo root in PowerShell:

```
wsl -d Ubuntu-24.04 -- bash sim/gazebo/tools/sync.sh       # after any change on the Windows side
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/build.sh
```

## Run

```
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh                  # Gazebo GUI + the webcam view
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh gui:=false       # headless
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/kill_all.sh             # stop it
```

The rover starts by itself once the simulation is live: the gyro calibrates, the camera
finds the marker, and the seek drives. With the calibrated model it goes 20° right past
row 1, 60° left round row 2, 25° right past row 3 and stops at the board after about 46 s
of simulated time (Gazebo runs at ~0.7× real time here, so about a minute). Watch `/nav_status`, or the annotated camera at
http://localhost:8080/ (marker_node's own stream). When the seek reports ARRIVED (or after
`timeout:=` simulated seconds) `run_monitor` writes `~/zane_sim/runs/<time>/report.json`,
`path.csv` and `run.png`: time, bucket-to-board gap, how far the front is off the marker,
the closest approach to every block, from Gazebo's ground truth.

In another WSL shell, `source ~/zane_sim/tools/env.sh` first and the usual tools work:
`ros2 topic echo /nav_status`, `ros2 bag record ...`.

## Regenerate

```
python sim/gazebo/tools/gen_models.py      # after changing the body, the course or the tyre fit; then sync
```

Re-fit after new floor measurements (put them in `tools/calibrate.py`: `FORWARD`,
`REVERSE`, `turn_table`), in WSL:

```
source ~/zane_sim/tools/env.sh
python3 ~/zane_sim/tools/calibrate.py --measure                      # how far off the current fit is
python3 ~/zane_sim/tools/calibrate.py --mu 0.42 0.46 0.5 --slip 0.6 0.64 0.7 \
    --write /mnt/c/Users/Aadithya/Desktop/zane_v1/sim/gazebo/zane_gazebo/config/esc_calibration.yaml
```

then `gen_models.py` on Windows (the tyre values go into the rover model), sync and build.

## Tests

```
wsl -d Ubuntu-24.04 -- bash -c "source ~/zane_sim/tools/env.sh && cd ~/zane_sim/ws/src/zane_gazebo && python3 -m pytest test -q"
```

They run the rover's own `MPU6050` class against the emulated chip and bus, the lgpio
stand-in against the ESC's reader, and the sllidar binning against a known scan.

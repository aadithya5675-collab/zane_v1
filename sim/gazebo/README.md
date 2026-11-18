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

## The worlds

Two, chosen with `world:=`:

* **`marker_course`** (default): the floor course of drives 11–13, below.
* **`arena`**: the **2026 Caterpillar Autonomy Challenge arena**, built from the rulebook by
  `zane_gazebo/arena.py` into the run directory at every launch — drawn at random within
  the rules, as the judges do before each attempt, unless a `seed:=` is given. The seed and
  the full layout are kept in `cac2026_arena.json`.

### The 2026 arena

| Rulebook (pp. 3, 8–9, 12–15) | In the world |
|---|---|
| ~9 × 5 m, ~30 cm of tilled dry sand | a 9 × 5 m sand surface (a mesh, textured with `sim/assets`' granite M-sand), the bin floor 0.3 m below, walls 0.6 m above the sand (height assumed) |
| starting zone 2 × 2 m in the corner; start pose and heading random; no rocks or craters in it | the rover is placed at a random pose and heading inside it |
| obstacle zone x 0–5 m: ≥3 boulders 30–40 cm across, random heights | 3–5 ellipsoid rocks, 30–40 cm, 15–40 cm tall, ≥0.75 m apart so a slalom exists |
| ≥3 craters, no wider or deeper than 40–50 cm | 3–4 craters 35–50 cm across, 10–25 cm deep (the bed is 30 cm) with a 4 cm rim, dug into the mesh |
| excavation zone x 5–9 m, may hold smaller boulders | 0–2 rocks up to 40 cm |
| construction zone 2.6 × 2.0 m, berm target 1.5 × 0.9 m (text) or 1.9 × 1.03 m (schematic label) | top-right corner; the target outlined; `target:=rules` or `target:=schematic` |
| a central support column, to be avoided | 0.3 m square at the arena centre (position and size assumed) |
| markers ≤60 cm high, not in the obstacle zone, the construction zone, on the floor or walls — except one on the start-zone wall | marker 0 on a board in the excavation zone (what the seek drives to), marker 1 on the start-zone wall |
| walls may not be used for navigation | `glass_walls:=true` makes the walls invisible to the LiDAR and camera |

Zone lines and the target outline are painted for the eye only: the rover's sensors do not
see them, and nothing collides with them.

The run monitor judges an arena run as the rulebook does for **travel automation**: when
the rover left the start zone, when any part of it crossed into the excavation zone, each
contact with a rock and each drive across a crater in the obstacle zone (−20 points each),
contacts with the column, the marker board or the walls, and the points: `report.json`
→ `competition`.

Seed 7 (5 rocks in the obstacle zone and 2 in the excavation zone, 4 craters, start facing
84° away from the marker): the seek turned to find the marker, sidestepped twice past
rocks (closest 4.2 cm), crossed into the excavation zone at 52.8 s and stopped 0.13 m from
the board at 61.4 s — no contact, no crater: **300 / 300**.

![arena seed 7](media/arena_seed7.png)

Seed 57039 (5 rocks, 4 craters, start 0.6 m from the start-zone wall). The first run found a
**bug in the arena**: every marker model used a texture called `marker.png`, Gazebo caches
textures by name, and so the start-wall marker (id 1) was drawn as id 0. The seek locked
onto it and "arrived" 0.24 m from where it started (0 points). Each marker's files are now
named after it, and `test_arena.py` checks every texture decodes to its own id. After the
fix: turned off the wall, drove 5.9 m, crossed into the excavation zone at 72.9 s, and stopped
0.14 m from the board at 80.1 s. It **brushed one rock** on the way (rock 0 at 55.6 s,
−20): **280 / 300**. Frames in [`media/arena_seed57039/`](media/arena_seed57039/).
They come from cameras added to the running world, because the Gazebo window kept crashing
once WSL's D3D12 device was lost. This run rendered on the CPU (llvmpipe).

![arena seed 57039](media/arena_seed57039/4_crossing_overview.png)
![arena seed 57039 result](media/arena_seed57039/7_run_plot.png)

### The marker course

`worlds/marker_course.sdf` is generated from the first LiDAR scan of drive 12
(`src/rover_obstacle_avoidance/test/data/drive12_start.json`), the same data
`test/course_sim.py` drives: every surface becomes a solid (its face, 10 cm deep), paver
blocks 20 cm tall, walls and furniture 60 cm. The board is 0.31 m wide (drive 10's
measurement), with ArUco 4X4_50 id 0, 180 mm, on an A4 page, where the camera's line of
sight (corrected for the 3.9° mounting yaw) meets it. The rover starts where it stood:
origin, facing +x.

## The rover

`models/zane_rover`: the **base rover, without an excavator** (2026-11-05: a team-mate is
designing a new excavation mechanism; the old bucket, its servo and their brackets are out
of the model, and the mass is 3.38 kg). The body is the tape measurement the planner uses —
51 cm long, 46 cm across the wheels, the LiDAR 30 cm behind the front and 21 cm from the
back — with the CAD's 131 mm × 59 mm tyres on its 0.38 m wheelbase; the front tyres reach
the front, so taking the bucket (which sat between them) away leaves the outline as it was.
The webcam keeps its place, 30 cm ahead of the LiDAR, on a short bracket off the deck. The
CAD meshes (`sim/assets/rover_v2`, minus the bucket brackets) are the look only. Each wheel is driven by its own JointController in force mode, which is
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

A fresh WSL Ubuntu 24.04 (`wsl --install -d Ubuntu-24.04`, a user with sudo) gets ROS 2
Jazzy, Gazebo Harmonic (`ros-jazzy-ros-gz`), the Python modules and a built workspace from
one script (2026-11-18, after the old distro was lost):

```
wsl -d Ubuntu-24.04 -- bash sim/gazebo/tools/setup_wsl.sh
```

After that, from the repo root in PowerShell:

```
wsl -d Ubuntu-24.04 -- bash sim/gazebo/tools/sync.sh       # after any change on the Windows side
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/build.sh
```

## Run

```
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh                  # Gazebo GUI + the webcam view
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh gui:=false       # headless
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh world:=arena     # the 2026 arena, random layout
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh world:=arena seed:=7 glass_walls:=true
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/kill_all.sh             # stop it
```

The rover starts by itself once the simulation is live: the gyro calibrates, the camera
finds the marker, and the seek drives. With the calibrated model it goes 20° right past
row 1, 60° left round row 2, 25° right past row 3 and stops at the board after about 46 s
of simulated time (Gazebo runs at ~0.7× real time here, so about a minute). Watch `/nav_status`, or the annotated camera at
http://localhost:8080/ (marker_node's own stream). When the seek reports ARRIVED (or after
`timeout:=` simulated seconds) `run_monitor` writes `~/zane_sim/runs/<time>/report.json`,
`path.csv` and `run.png`: time, front-to-board gap, how far the front is off the marker,
the closest approach to every block, from Gazebo's ground truth.

In another WSL shell, `source ~/zane_sim/tools/env.sh` first and the usual tools work:
`ros2 topic echo /nav_status`, `ros2 bag record ...`.

### The arena, as of 2026-11-05

Irregular boulders (noise-shaped meshes at the drawn size, partly buried, granite texture,
colliding as meshes), craters as deep as dry sand holds (4–10 cm, ≤33° walls), sun shadows,
sky, plywood walls. The judge counts rock contact against each rock's true outline.
Switches: `ZANE_ARENA_RELIEF=1` (tilled ±1 cm sand — off: the simulated rover cannot pivot on
it), `ZANE_ARENA_COLLIDER=bullet|ode|fcl` (DART's contact engine; the default works best).

![arena v2](media/arena_v2_seed7/2_overview_rocks_shadows.png)
![between rocks](media/arena_v2_seed7/3_between_rocks.png)

### The autonomy scoreboard

```
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/arena_batch.sh --cpu 57039 7 101 2026 4242
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/arena_batch.sh --cpu --set lidar_navigator.margin=0.03 57039 7 101 2026 4242
```

Runs the arena headless once per seed with the rover's own code and tabulates the judge's
verdict (`~/zane_sim/runs/batch_<time>_<tag>/results.csv`): reached the excavation zone or
not, rock contacts, crater crossings, points, time. `--set` tries parameters for that batch
only (`sim.launch.py set:=node.param=value`, written into each run's merged parameters; the
rover's `rover_params.yaml` is untouched). `--cpu` renders on the CPU, for when WSL's GPU
device has been lost (the Gazebo window and the server both crash in the D3D12 driver then;
`wsl --shutdown` resets it). `tools/camcap.py` takes pictures from cameras spawned into the
running world, without the Gazebo window.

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

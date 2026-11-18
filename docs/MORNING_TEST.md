# Next rover session — the retrained camera detector (written 2026-11-19)

The detector was retrained on raw real frames + synthetic lab scenes (docs/CAMERA_HAZARDS.md,
"Software night"). `camera_hazards` is now **off by default**; this session decides whether it
can be switched on.

1. **Camera mount rigid** (a bracket, no hinge). Then one standing frame with ~4 blocks 0.8–2 m
   ahead: `python3 tools/capture_pairs.py --out ~/pairs/cal --seconds 4` (LiDAR up:
   `bash tools/lidar_up.sh`), and on the laptop `python tools/fit_camera_pose.py list FRAME.npy`,
   read each block's foot off the frame, `fit OBS.json` → `camera_height`, `camera_pitch_deg`,
   `camera_yaw_deg` in `rover_params.yaml`.
2. **Deploy**: `git push ssh://zane@<pi>/home/zane/zane_v1 origin/nav-oct-2026:refs/remotes/origin/nav-oct-2026`,
   on the Pi `git merge --ff-only origin/nav-oct-2026` and `colcon build --packages-select rover_obstacle_avoidance --symlink-install`.
   The Pi's own OpenCV 5 reads the model; ONNX Runtime is not needed there.
3. **Speed at 416 px**: `bash tools/drive_record.sh start t0 false` with the rover lifted, watch
   `ros2 topic echo /target/status` → `hazards=N (ms)`. Under ~250 ms keep 416; else
   `hazard_size: 320`.
4. **Watch only** (`camera_hazards:=false`, the default): a recorded drive, the 8080 stream —
   boxes on blocks, none on floor/tape/bags/people.
5. **Camera on**: `bash tools/drive_record.sh start c1 true` in the fenced course; compare with a
   LiDAR-only drive of the same layout. Every drive is also training data (`tools/label_pairs.py`)
   and a twin comparison (`sim/gazebo/tools/real_path.py`, `compare_twin.py`).
6. Before each drive: rover at the start, course cleared, gyro 0 pointing into the course.

---

# Morning test — camera hazards on the real rover (2026-11-06)

What changed overnight (details: `docs/CAMERA_HAZARDS.md`, `CHANGES.md`):

* The webcam now also finds **rocks, craters and obstacles** (a YOLO11n network trained on
  simulated images), puts them on the ground from the camera's **height and tilt**, and the
  navigator plans round them like LiDAR returns.
* No marker after the first full search turn → the rover drives along **gyro 0**.
* Planner margin **3 cm**.

The same code and the same `rover_params.yaml` run in the Gazebo simulation; the simulation
is where the numbers below come from. **None of it has run on the rover yet.**

## 0. Deploy (from the laptop — the Pi cannot reach GitHub)

```bash
git push origin nav-oct-2026
```

```bash
git push ssh://zane@<pi-ip>/home/zane/zane_v1 origin/nav-oct-2026:refs/remotes/origin/nav-oct-2026
```

On the Pi:

```bash
cd ~/zane_v1 && git merge --ff-only origin/nav-oct-2026
```

## 1. ONNX Runtime on the Pi (once)

Ubuntu's OpenCV 4.6 cannot read the network (it fails on YOLO's layers — tested); ONNX
Runtime can. With internet on the Pi:

```bash
pip3 install --user --break-system-packages onnxruntime
```

Without internet: the wheels are on the laptop in `C:\Users\Aadithya\zane_ml\pi_wheels`
(onnxruntime 1.31.1 for the Pi's aarch64 / Python 3.12 and its small dependencies; numpy is
deliberately left out — the Pi's own 1.26 is used, exactly as in the simulation):

```bash
scp -r C:/Users/Aadithya/zane_ml/pi_wheels zane@<pi-ip>:/home/zane/
```

```bash
pip3 install --user --break-system-packages --no-index --find-links ~/pi_wheels onnxruntime
```

Check (numpy must still say 1.26.x), then build:

```bash
python3 -c "import onnxruntime, numpy, cv2; print(onnxruntime.__version__, numpy.__version__, cv2.__version__)"
```

```bash
cd ~/zane_v1 && source /opt/ros/jazzy/setup.bash && colcon build --packages-select rover_obstacle_avoidance --symlink-install && source install/setup.bash
```

## 2. Measure the camera (5 minutes — do not skip)

The ground projection is only as good as these two numbers; 1° of tilt moves a crater 2.5 m
away by ~25 cm.

1. Tape the lens's height above the floor (to the middle of the lens): e.g. `0.215`.
2. Lay the printed marker (18 cm, id 0) **flat, face up**, square to the rover, its middle
   ~0.8 m in front of the rover's front edge.
3. With the rover's software stopped:

```bash
python3 tools/camera_ground_calibrate.py --height 0.215
```

4. Copy the two printed lines into `config/rover_params.yaml` under `marker_node`
   (`camera_height`, `camera_pitch_deg`), rebuild.

## 3. Watch only — the navigator ignores the camera

```bash
ros2 launch rover_obstacle_avoidance seek.launch.py camera_hazards:=false
```

Open `http://<pi>:8080/` on the laptop: the camera view with **red** boxes (rocks), **blue**
(craters), **green** (obstacles). Walk round with the rover lifted or the motors off
(`shadow_mode:=true`). Check:

* `ros2 topic echo /target/status` shows `hazards=N (… ms)` — the detection time on the Pi;
  under ~200 ms is fine.
* Real rocks, blocks, holes get boxes; the floor, walls and **the marker's board do not**.
* Many false boxes on plain floor → raise `hazard_conf` (0.4 → 0.55) and rebuild.

## 4. Drive with it

```bash
ros2 launch rover_obstacle_avoidance seek.launch.py
```

If it misbehaves, the switches, each on its own:

| Problem | Switch back |
|---|---|
| refuses to drive past things that are not there | `camera_hazards:=false` (launch) |
| the detector itself | `hazard_model: ''` in rover_params.yaml |
| drives off on gyro 0 when it should keep searching | `seek_search_then_heading: false` |
| gaps it used to take are now refused | `margin: 0.0` (rover_params.yaml **and** `local_planner.py`) |

Record a bag of every run (`ros2 bag record /scan /imu/yaw /cmd_vel_safe /nav_status
/camera/hazards /target/ray`) — the simulation can replay it.

## What the simulation says (5 random 2026 arenas, same seeds)

Gazebo, GPU, the rover's own code and `rover_params.yaml`, the detector running inside
`marker_node` on the simulated webcam exactly as on the Pi (ONNX Runtime, 3 Hz). Seeds 57039,
7, 101, 2026, 4242 — none of them in the detector's training arenas.

| | reached the excavation zone | points (of 1500) | rock contacts | crater crossings |
|---|---|---|---|---|
| yesterday morning (old code, old arena) | 1/5 | 300 | 0 | 0 |
| LiDAR only, 3 cm margin | 4/5 | 1140 | 0 | 3 |
| **LiDAR + camera detector** | **5/5** | **1500** | **0** | **0** |

Floor course of drives 11–13 (tight gaps, 3.5 cm a side): LiDAR only arrives in 69 s; with the
camera 75 s (a longer path, 5.4 m vs 3.6 m — the camera adds some caution there). Before the
LiDAR gate (below) the camera *broke* this course: it wandered 8.4 m and never arrived.

Detector on held-out simulated images: mAP50 0.94 (rock 0.99, crater 0.92, obstacle 0.91),
precision 0.94, recall 0.89. 18 ms a frame on the laptop's CPU (2 threads) — expect roughly
80–100 ms on the Pi 5; `/target/status` reports the real figure.

**What the simulation cannot tell you:** how the network, trained only on rendered images,
does on real sand, real rocks and real light. That is what step 3 is for. If it boxes things
that are not there, the navigator steers round ghosts; raise `hazard_conf` or run with
`camera_hazards:=false` and send me photos (`/camera/hazards` boxes on the 8080 stream) — a
few dozen real frames, labelled, fix most of a sim-to-real gap.

### How the camera and the LiDAR share the work

The LiDAR is the authority where it can see. A camera rock or obstacle with any point within
15 cm of a LiDAR return is the thing the LiDAR already has, placed less exactly — dropped
(`seek_hazard_lidar_gate`). Craters (the LiDAR cannot see a hole) and rocks lower than the
LiDAR's scan plane are kept and planned round.

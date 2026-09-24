# Zane v1 — project handover

Everything needed to pick this up in a fresh conversation. Written
2026-09-24.

---

## 1. What the rover is for

**Caterpillar Autonomy Challenge.** A 9 × 5 m arena of ~30 cm deep tilled dry
sand. The robot crosses an obstacle zone to an excavation zone, digs sand,
carries it (lifting, not bulldozing) to a construction zone, and builds a
berm in a defined 1.25 × 0.9 m target.

**Scoring that shapes every decision:**

- Berm productivity = volume / (minutes × mass) and volume / (minutes × Wh) —
  **time is in the denominator of both**.
- Autonomy up to 600 points: travel 250, excavation 75, dump 50, full
  autonomy 450 for one cycle / 600 for two.
- No arena cameras: **+120**.
- Touching a rock or crossing a crater: **−30** each. Wall ram: **−50**, run
  cancelled on the third.

**Rules that constrain the design and are easy to violate by accident:**

- The arena walls may **not** be used for navigation or collision avoidance.
  Failure to divulge the autonomy sensing method is a **disqualification**.
- GPS and compasses are banned. IMUs are allowed — the MPU6050 contains no
  magnetometer at all, which is the cleanest answer to that judge's question.
- Fiducial markers may only go in the **starting zone** (plus one on its
  wall) — **see the open question in §7 about the two-marker layout.**
- At least 3 boulders 30–40 cm across "with varying heights", and at least 3
  craters 40–50 cm wide, in the obstacle zone. Exact positions change per run.

**The biggest gap is mechanical: there is no excavation or dumping mechanism,
in hardware or software.** That gates full autonomy and most of the points.

---

## 2. The hardware

- Raspberry Pi 5, ROS 2 Jazzy, user `zane`, usually at **192.168.137.254**.
- **RPLIDAR A1** — must run in **Sensitivity** scan mode; in Standard mode the
  rover is nearly blind.
- **MPU6050 (GY-521)** over I2C — **gyro only, the accelerometer is never
  read** (a standing instruction).
- **Webcam** at the front middle.
- Two-channel brushed **ESC**, 4 motors, skid steer. **No wheel encoders.**
- Power: 5 A buck from a 6S battery. **Pi undervoltage warnings are expected
  and should be ignored, not treated as faults.**

**Geometry.** The CAD export (`Rover Test'27.stl`) measures **51.1 cm long ×
47.5 cm wide × 17.8 cm high** over the tyres: wheels 131 mm diameter,
wheelbase 0.38 m, track 0.415 m, LiDAR centred with its scan plane ~0.153 m
up, camera at the front edge ~0.13 m up. The planner is configured for
55 × 50 cm, i.e. slightly conservative — leave it that way.

### Open hardware item

The GY-521's power connection is **high-resistance** — a blinking power LED
means the supply is oscillating. The user was going to fix it (likely
soldering the module's header pins). **Nothing IMU-related has been validated
on hardware since.**

Pin connections: VCC → 3V3 (**never 5 V**, the Pi's GPIO is not 5 V
tolerant), GND, SDA → GPIO 2, SCL → GPIO 3. **AD0 is optional** — the board
has a pull-down, so leaving it unconnected gives address 0x68, which is what
the code expects. Never leave an AD0 wire dangling at one end; never tie it
to 3V3 unless you mean address 0x69.

---

## 3. Repository layout

```
src/rover_obstacle_avoidance/     PRODUCTION ROS 2 package (runs on the Pi)
  local_planner.py                the reactive planner: states CRUISE, HALT,
                                  MANEUVER, TURN, TRAPPED. 1200 lines, tested.
  scan_geometry.py                scan -> trustworthy obstacle points
  rover_geometry.py               oriented-rectangle footprint maths
  mpu6050.py                      gyro-only driver + YawTracker
  imu_node.py                     publishes /imu/yaw at 100 Hz
  lidar_navigator_node.py         the wiring: /scan -> /cmd_vel_safe
  motor_duty.py                   Twist -> PWM duty (bench calibration)
  config/rover_params.yaml        every tunable, with the reasoning in comments
  test/                           unit + closed-loop tests (kinematic sim)

test_cases/                       candidate algorithms, simulated, NOT wired in
  crater_detection/  tilted-LiDAR crater sensing + the Monday capture script
  speed_tuning/      how fast can it cross without hitting things
  wall_filter/       proving the rover does not navigate by walls
  localization/      pose from ArUco markers (planar Procrustes)
  mission/           goal-seeking integration with the local planner

sim/                              THE MUJOCO SIMULATOR (this chat's work)
  prepare_assets.py  splits the CAD STL into chassis/lidar/wheel + geometry.json
  arena.py           zones, rocks, markers, sand heightfield generator
  world.py           MJCF builder, physics, LiDAR/gyro/camera models
  drive.py           ESC model wrapping the PRODUCTION duty map
  perception.py      ArUco -> pose (ground-constrained solve)
  planning.py        obstacle grid map + A* routes
  autonomy.py        the stage-1 mission controller
  run.py / batch.py  one episode / many in parallel, with video and plots
  test_sim.py        23 checks (+1 slow full mission)
  media/             the plots and video referenced here
  README.md          full simulator documentation — READ THIS FIRST

tools/                            bench scripts (verify_imu.py etc.)
HANDOFF.md                        this file
```

---

## 4. What was done in this chat

1. **Read the arena specification and the rover STL.** Zone layout extracted
   from the printed dimensions. The drawing is *not* to scale — only the
   numbers were used. This **supersedes the assumed layout** in
   `test_cases/mission/mission.py`, which wrongly put the construction zone in
   a band between the start and the obstacles; it is actually bottom-left,
   beside the starting zone.
2. **Installed MuJoCo 3.13 and built the arena and rover** from the STL, with
   spinning wheels, a working LiDAR, gyro and webcam.
3. **Applied the user's three changes:** exactly two markers (one per
   destination), sand physics, glass walls the LiDAR cannot see.
4. **Built the stage-1 autonomy stack** around the *unmodified* production
   planner, adding the estimator, virtual fence, route planner and recovery.
5. **Chased four physics/measurement bugs to ground** (see `sim/README.md`
   §"Two physics bugs worth remembering"). Every "the rover can't turn"
   result was investigated rather than accepted.
6. **Results:** full two-cycle mission on the diagram layout in 366 s with
   zero contacts; 2/12 on random fields, with localization the cause of every
   serious failure.

### Earlier context (before this chat)

- The MPU6050 was dead for a long session. **Root cause was mine:**
  `PWR_MGMT_1 = 0x01` selects a PLL locked to the X gyro, which is in standby
  right after reset, and that hangs the chip permanently. Fixed by using the
  internal oscillator (CLKSEL=0). Before finding it I wrongly blamed SMBus vs
  `I2C_RDWR`, reset timing, and the wiring — the user was right that the IMU
  and wiring were fine.
- IMU closed-loop turning (the `TURN` state) was added so the LiDAR only says
  *where* to go and the gyro executes the turn. It fixed the corner-wedge
  dithering and the two previously-failing sealed-corridor tests.
- `test_cases/` was built in an earlier session: crater detection needs
  **10° of tilt, not 7°** (a shallow tilt misses shallow craters), and
  **mounting the LiDAR higher makes crater detection worse** (`dr/r = d/h`).

---

## 5. How to run things

```bash
# simulator (laptop)
python -m pytest sim/ -q                          # 23 checks, ~15 s
python sim/run.py --layout diagram --plot out.png --video out.mp4
python sim/batch.py --seeds 0-11 --workers 12 --sheet grid.png
python sim/run.py --viewer                        # live MuJoCo window

# production tests (laptop)
python -m pytest src/rover_obstacle_avoidance/test test_cases -q

# on the Pi
ssh zane@192.168.137.254
source /opt/ros/jazzy/setup.bash && source ~/rover_ws/install/setup.bash
ros2 launch sllidar_ros2 sllidar_a1_launch.py scan_mode:=Sensitivity
python3 tools/verify_imu.py                       # turn left by hand: number must go UP
python3 test_cases/crater_detection/capture_on_pi.py --calibrate --height 0.15 --tilt 10
```

`shadow_mode` defaults to **true** — a fresh launch plans and publishes zero
until someone decides otherwise.

---

## 6. State of play

**Working:** obstacle avoidance on sand (0 rocks touched in 12 random runs),
IMU turns, route planning around rocks, the virtual fence, marker
localization within ~7 m, the full mission loop on the diagram layout.

**Not working / unproven:**

- **Localization is the weak link.** 3 of 12 runs never got a first fix
  (started >6 m from both markers); 4 "arrived" at the excavation zone while
  actually short of it; 2 hit the glass repeatedly after a bad fix skewed the
  fence. The batch has **not been re-run** since the marker solve was fixed —
  that is the single most informative next command.
- **Nothing in `sim/` or `test_cases/` is wired into `src/`.** Deliberate: the
  production stack stays as it is until something is proved on the rover.
- **No excavation or dump mechanism.**
- **Craters are skipped in stage 1** by the user's instruction; stage 2 is
  tilting the LiDAR (`test_cases/crater_detection/` has the geometry, and the
  simulator supports `lidar_tilt_deg` already).
- The GY-521 power fault above.

---

## 7. Open questions for the user

1. **Marker placement.** The two markers are on the excavation and dump walls
   as instructed, but the rules I was given restrict markers to the starting
   zone plus one on its wall. Which governs?
2. **Motor specification** — part number or stall torque and no-load rpm. The
   simulator currently assumes a 1.5 N·m limit and 0.25 m/s top speed, and
   how badly the rover turns depends on it.
3. **The berm target's X and Y**, and confirmation of the starting zone's 2 m
   depth, from the official arena drawing.
4. Whether markers may be **larger than 0.40 m** (0.6 m would push reliable
   fixes past 8 m and fix most of the localization failures).

---

## 8. Suggested next steps

**In the simulator (no hardware needed):**

1. Re-run `python sim/batch.py --seeds 0-11 --sheet grid.png` with the fixed
   marker solve and compare against §"Results so far" in `sim/README.md`.
2. Fix the **false arrival** failure: the rover should not declare arrival on
   dead reckoning alone after a long unfixed leg — require a recent fix, or
   drive until the excavation marker is close enough to trust.
3. Make a bad fix unable to hurt: tighten outlier rejection so the virtual
   fence cannot be dragged into the glass.
4. Then stage 2: `lidar_tilt_deg=10` and craters in the arena.

**On the bench (Monday-style session):**

1. Fix the GY-521 power joint, then `tools/verify_imu.py` — turning left by
   hand must make the number go **up** — then `--drift 60`.
2. Measure the real top speed (tape + stopwatch) and pass `--top-speed`.
3. Time a **360° spin on sand** and compare with the simulator's 12–33 % of
   ideal. This calibrates the rolling-resistance guess that dominates turning.
4. `capture_on_pi.py --calibrate --height 0.15 --tilt 10` on flat sand, then
   `--watch` and wave a bucket at the reported lookahead.
5. Print the ArUco markers and check `pose_from_markers` against a tape.

---

## 9. Working agreements from the user

- Don't ask for permissions while they are away; plan and proceed.
- Be token-efficient; hardware-session time is the scarce resource, so do the
  simulation and preparation work in advance.
- **Never read the accelerometer** from the IMU.
- Skip Pi power warnings — the supply is known and deliberate.
- Keep visual records coming as work progresses (plots, video).

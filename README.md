# Zane — an autonomous berm-building rover

Zane is a four-wheel skid-steer rover built for the **Caterpillar Autonomy Challenge 2026**:
cross an obstacle field of rocks and craters on its own, dig sand, carry it, and build a berm
in a target zone. This repository holds everything about it — the ROS 2 software that runs
on the rover, its CAD, and its **digital twin**: the same software running unchanged on
emulated hardware in a simulated competition arena.

| | |
|---|---|
| ![the rover in the 2026 arena](sim/gazebo/media/arena_seed57039/4_crossing_overview.png) | ![the base rover in CAD](cad/zane_v2_base/images/base_rover_iso.png) |
| the rover's own code crossing the simulated 2026 arena | the base rover in CAD, every electronic part in place |

## Where things stand (2026-11-05)

* **On the floor:** drives to an ArUco marker through three rows of blocks, avoiding them,
  and stops facing it (drive 13, 2026-10-25). Heading from the gyro, obstacles from the
  LiDAR, the marker's direction (never distance) from the camera.
* **In simulation:** the identical code, calibrated to the floor's measured speeds and turn
  rates, drives the course and the **2026 competition arena** — and scored 300/300 for
  travel automation on a random arena (seed 7, no rock or crater touched).
* **Excavator: being redesigned.** A team-mate is designing a new excavation and dump
  mechanism; until it arrives, the CAD and the simulation are the **base rover** with every
  electronic part in place and no lift, servo or bucket.
* **Camera hazards (2026-11-06):** the webcam also finds rocks, craters and obstacles (a
  YOLO11n network trained on simulated images); in simulation 5/5 random arenas, 1500/1500,
  no rock or crater touched. Morning test: [docs/MORNING_TEST.md](docs/MORNING_TEST.md).
* **Now:** making the travel autonomy perfect — every random arena, no rock or crater
  touched — measured over many seeds with `sim/gazebo/tools/arena_batch.sh`. The plan:
  [docs/DIGITAL_TWIN.md](docs/DIGITAL_TWIN.md).

## The competition, in what shapes the design

From the 2026 rulebook (the full text is the organisers' PDF):

| Rule | Consequence here |
|---|---|
| Arena ~9 × 5 m, ~30 cm of tilled dry sand; start zone 2 × 2 m (random pose and heading), obstacle zone x 0–5 m (≥3 rocks 30–40 cm, ≥3 craters ≤50 cm, random), excavation zone x 5–9 m, construction zone 2.6 × 2.0 m in the far corner with a 1.5 × 0.9 m berm target | `sim/gazebo/zane_gazebo/zane_gazebo/arena.py` builds exactly this, drawn at random per run |
| Score = berm volume ÷ (minutes × robot kg), and ÷ (minutes × Wh) | light, fast, frugal: every gram and watt-hour divides the score |
| Sand must be **carried** — "even a small lift", never dragged | a requirement for the new excavation mechanism |
| Autonomy: travel 300, excavation & dump 200, full autonomy (2 cycles) 600; −20 per rock touched or crater crossed in the obstacle zone | `run_monitor` judges simulated runs the same way |
| Cameras: 0 → 120 points, 1 → 60, 2 → 0 | Zane uses one (the marker's direction): 60 |
| No walls for navigation; no touch or ultrasonic sensors, GPS, compass, pneumatic tyres, hydraulics | the LiDAR's planner never maps walls; the arena can be run with walls the sensors cannot see (`glass_walls:=true`) |
| Markers: ≤4, ≤60 cm high, not in the obstacle or construction zones, one allowed on the start-zone wall | the arena places its markers only there |
| ≤80 kg, stowed ≤1.5 × 0.75 × 1.0 m, COTS E-stop (≥40 mm) cutting the batteries, COTS energy logger | Zane is ~3.4 kg without an excavator (estimate — to be weighed) |

`HANDOFF.md` §1 still describes an earlier edition's scoring (travel 250, −30 per rock);
the table above is the 2026 rulebook's.

## The repository

```
src/rover_obstacle_avoidance/   the rover's ROS 2 package (Jazzy): navigator, seek, motor driver,
                                IMU, marker node; pure-Python geometry and planning, unit-tested
src/sllidar_ros2/               the RPLIDAR A1 driver (vendor)
sim/gazebo/                     the simulation twin: Gazebo Harmonic, emulated hardware, the arena
sim/                            the MuJoCo arena simulator: deformable M-sand, digging, powertrain
cad/                            CAD twin: the base rover (Fusion archive, STEP, STL, parts and
                                masses), its build scripts, and tools to drive Fusion
docs/                           the digital-twin plan, the rover software manual, markers, arena drawing
tools/                          bench and floor tools: duty tables, IMU checks, scan capture, tuning
test_cases/                     experiments: crater detection, localisation, mission, speed tuning
udev/                           device rules for the Pi
HANDOFF.md, CHANGES.md          project handover; every behaviour change with its floor evidence
```

## The digital twin

```mermaid
flowchart LR
  R[the rover] -- tape, scale, floor runs --> CAL[calibration]
  CAD[CAD twin: Fusion + cad/] -- geometry, meshes --> SIM
  CAL --> SIM[simulation twin: sim/gazebo]
  CODE[src/: the rover's code] -- deployed --> R
  CODE -- unchanged --> SIM
  R -. logs, planned .-> DATA[data twin: replay]
  DATA -. fit .-> CAL
```

Three replicas of one rover — **CAD** (what it is), **simulation** (what its code does) and,
next, **data** (what it actually did, replayed) — each held to the real rover by
measurements. The architecture, status, phases and the list of measurements still needed
are in **[docs/DIGITAL_TWIN.md](docs/DIGITAL_TWIN.md)**.

## Quick start

### On the rover (Raspberry Pi 5, Ubuntu 24.04, ROS 2 Jazzy)

```
source /opt/ros/jazzy/setup.bash && cd ~/zane_v1
colcon build --packages-select rover_obstacle_avoidance --symlink-install
source install/setup.bash
ros2 launch rover_obstacle_avoidance seek.launch.py      # drive to the marker
```

Wiring, safety interlocks, shadow mode, tuning and every node: [docs/rover_software.md](docs/rover_software.md).

### The simulation (Windows 11 + WSL Ubuntu 24.04 with ROS 2 Jazzy and Gazebo Harmonic)

From the repo root in PowerShell:

```
wsl -d Ubuntu-24.04 -- bash sim/gazebo/tools/sync.sh
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/build.sh
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh                        # floor course
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh world:=arena           # 2026 arena, random
wsl -d Ubuntu-24.04 -- bash ~/zane_sim/tools/run.sh world:=arena seed:=7   # a given arena
```

Each run writes `~/zane_sim/runs/<time>/report.json` and `run.png`. Details:
[sim/gazebo/README.md](sim/gazebo/README.md).

### The CAD

The master is `Rover Test'27` in Fusion. The v2 branch, its fabrication files and how it
was built: [cad/README.md](cad/README.md).

### Tests

```
cd src/rover_obstacle_avoidance && python3 -m pytest test -q          # 381 pass, 3 expected failures
wsl -d Ubuntu-24.04 -- bash -c "source ~/zane_sim/tools/env.sh && cd ~/zane_sim/ws/src/zane_gazebo && python3 -m pytest test -q"
python -m pytest sim -q                                                # the MuJoCo simulator
```

## Hardware

| Part | |
|---|---|
| Drive | 4 × Orange OG555 12 V 500 rpm (20:1), two per side on a two-channel brushed ESC, skid steer, no encoders |
| Wheels | Robocraze 125 mm, rubber tread |
| Computer | Raspberry Pi 5, 4 GB |
| LiDAR | RPLIDAR A1, Sensitivity mode, mounted turned 180°, centred on the deck |
| Heading | GY-521 (MPU6050), gyro only, I2C |
| Camera | Lenovo FHD webcam, front, 3.9° left of straight (measured) |
| Excavator | being redesigned by a team-mate (the old lead-screw lift and 60 kg·cm servo bucket are out of the CAD and the simulation) |
| Power | 6S 3500 mAh LiPo; 5 A buck for the Pi |

## House rules

* Shadow mode defaults to true in the main launch; the scan watchdog, command watchdog,
  fail-closed hardware PWM and IMU-dropout fallback stay; no safety interlock is weakened.
* Pure modules import no ROS; nothing in navigation reads arena walls.
* Behaviour changes are recorded in `CHANGES.md` with what was verified and what was not.
* The simulation never forks the rover's code: its only override is one line in
  `sim/gazebo/zane_gazebo/config/sim_overrides.yaml`.

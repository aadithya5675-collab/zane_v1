<h1 align="center">Zane v1</h1>

<p align="center">
  Map-free LiDAR + gyro navigation for a skid-steer rover on ROS 2 Jazzy, with a MuJoCo / Unreal simulator of the Caterpillar Autonomy Challenge arena.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ROS_2-Jazzy-70a5fd?style=for-the-badge&logo=ros&logoColor=white&labelColor=1a1b27" alt="ROS 2 Jazzy">
  <img src="https://img.shields.io/badge/Python-3-bf91f3?style=for-the-badge&logo=python&logoColor=white&labelColor=1a1b27" alt="Python">
  <img src="https://img.shields.io/badge/Raspberry_Pi-5-70a5fd?style=for-the-badge&logo=raspberrypi&logoColor=white&labelColor=1a1b27" alt="Raspberry Pi 5">
  <img src="https://img.shields.io/badge/MuJoCo-simulation-bf91f3?style=for-the-badge&labelColor=1a1b27" alt="MuJoCo">
  <img src="https://img.shields.io/badge/Unreal_Engine-5-70a5fd?style=for-the-badge&logo=unrealengine&logoColor=white&labelColor=1a1b27" alt="Unreal Engine 5">
  <img src="https://img.shields.io/badge/tested_with-pytest-bf91f3?style=for-the-badge&logo=pytest&logoColor=white&labelColor=1a1b27" alt="pytest">
</p>

<p align="center">
  <img src="sim/media/unreal_arena_tour.jpg" alt="Zane rover in the Unreal Engine render of the challenge arena" width="820">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Repository Layout](#repository-layout)
- [Package Contents](#package-contents)
- [How the Planner Works](#how-the-planner-works)
- [Build](#build)
- [Test](#test)
- [Wiring](#wiring)
- [Run](#run)
- [Safety Interlocks](#safety-interlocks)
- [LiDAR Scan Mode](#lidar-scan-mode)
- [Performance](#performance)
- [Tools](#tools)
- [Tuning](#tuning)
- [Known Limitations](#known-limitations)
- [Arena Simulator](#arena-simulator)
- [Candidate Algorithms (`test_cases/`)](#candidate-algorithms-test_cases)
- [Status](#status)
- [Author](#author)

## Overview

ROS 2 (Jazzy) package for the Zane v1 rover: LiDAR-driven obstacle avoidance
and autonomous local navigation, with no map and no SLAM.

The rover is **55 cm long and 50 cm wide**, with the **LiDAR at the exact
centre** of the deck and the **camera at the front middle**. Those numbers are
not decoration -- the planner reasons about the real oriented rectangle, so
the inscribed radius (0.25 m) and the circumscribed radius (0.372 m) differ
enough to change what it will and will not attempt.

The rover is being built for the **Caterpillar Autonomy Challenge**: a 9 × 5 m
arena of tilled dry sand where the robot crosses an obstacle zone of boulders
and craters, digs sand in an excavation zone, carries it, and builds a berm in
a construction zone. Hardware is a Raspberry Pi 5, an RPLIDAR, an MPU6050
(GY-521, gyro only), a front webcam and a two-channel brushed ESC driving four
motors in skid steer. See [`HANDOFF.md`](HANDOFF.md) for the full rules
summary and project history.

## Repository Layout

```
src/rover_obstacle_avoidance/   production ROS 2 package (runs on the Pi)
  config/rover_params.yaml      every tunable, with the reasoning in comments
  launch/                       rover_navigation.launch.py
  test/                         unit + closed-loop tests (2-D kinematic sim)
src/sllidar_ros2/               Slamtec RPLIDAR ROS 2 driver
sim/                            MuJoCo arena simulator (+ Unreal Engine view)
test_cases/                     candidate algorithms, simulated, not wired in
tools/                          bench and diagnostic scripts
udev/                           udev rules for PWM and the RPLIDAR
docs/                           arena specification
HANDOFF.md                      project handover notes
```

## Package Contents

### Autonomous navigation (the current stack)
* `rover_geometry.py` — footprint, clearance, collision and trajectory
  rollout. Pure geometry, no ROS.
* `scan_geometry.py` — scan to obstacle points, self-return filtering,
  despeckling, and gap analysis. No ROS.
* `local_planner.py` — candidate manoeuvre generation, footprint sweeping,
  scoring, and the state machine. No ROS.
* `lidar_navigator_node.py` — the ROS wiring, parameters and safety
  interlocks.

### Heading (IMU)
* `mpu6050.py` — GY-521 I2C driver, and the yaw integration and bias
  handling. The maths half has no I2C in it and is unit-tested.
* `imu_node.py` — publishes `/imu/yaw` (Float32, radians, positive left).

**Gyroscope only.** The accelerometer is never read, and its axes are put into
standby before the chip is woken so it does not even power up. A planar rover
on a floor gets nothing from accelerometer data that the gyro does not already
give — tilt correction matters on something that pitches and rolls — and it
costs supply current. Stillness, which is when the gyro's zero may be
re-measured, is judged from the commanded twist on `/cmd_vel_safe` instead.
That is a better witness than the accelerometer ever was: a rover rolling at
constant speed reads exactly 1 g and looks stationary to an accelerometer,
while the command stream knows the wheels are turning.

### Existing nodes
* `obstacle_avoidance_node.py` — teleop mode: vetoes operator commands
  against the scan.
* `rover_motor_driver.py` — PWM motor output from `/cmd_vel_safe`.
* `rover_teleop.py` — keyboard teleoperation.
* `image_processing_node.py` — camera processing.

## How the Planner Works

Each cycle it proposes a set of constant-twist manoeuvres — drive straight,
arc left or right at four radii, pivot on the spot either way, reverse
straight or on an arc — and sweeps the **full oriented footprint** along each
one against the scan points. A manoeuvre is feasible if the body clears
everything for long enough to be worth doing; the best feasible one wins on a
score rewarding progress and clearance and penalising turning, reversing and
thrashing.

Behaviours like *turn slightly left and carry on*, *back up and swing right*,
*thread the doorway* and *spin to face the only opening* are not special
cases — they all fall out of the same evaluation, so situations nobody
anticipated are still judged on their merits.

The sequence is deliberately **drive → stop → plan → commit**: the rover holds
its line until something is within `stop_distance`, stops, lets the scan
settle, and only then decides. A scan taken mid-turn is smeared across the
turn, and that is the one moment the rover most needs the truth.

**Gap analysis** measures the *aperture* — the opening's width perpendicular
to the direction the rover would drive through it — not the raw distance
between its two shoulders. Two returns at nearly the same bearing but very
different ranges (a table edge and the wall behind it) are metres apart but
have no aperture at all, and treating that as a doorway drives the rover into
the near one. Gap analysis picks candidates; the footprint sweep is always the
authority.

**Choosing an opening** is done on where it *leads*, not how wide its mouth
is. Each candidate opening is scored by how far the body could actually travel
along its bearing, then by aperture, then by how far it is off course. Ranking
on aperture alone once picked a 1.09 m opening with 0.54 m of drivable lane
behind it. Openings behind the rover are only considered when nothing ahead
will do — in a cluttered room the roomiest direction is almost always the one
it came from, and a planner that aims at it whenever a chair appears spends
the afternoon reversing.

**Reversing is a short retreat, not a journey.** Backing off buys room to swing
the body round. Once `max_backoff` (0.30 m) has been given up without forward
progress, reverse stops being offered and the rover has to find a turn —
unless nothing else at all is possible.

**It comes back onto course.** Going round an obstacle leaves the rover
pointing wherever the detour ended, so cruising actively steers back toward
the heading it set out on, by arc or by pivot, whichever the footprint sweep
allows. This is a preference and never an obligation: the old course must
still be reasonably open (`realign_room_ratio`), so returning to it can never
drag the rover back round to face a dead end it has just escaped.

**Turns are measured, not timed.** The LiDAR says *which way is open*; the
gyro says *how far round the body has come*. Those are two different questions
and the LiDAR was being asked both — the second from a scan that is smeared
across the turn precisely because the rover is turning. So a turn ran at a
commanded rate for a commit window and finished wherever the wheels happened
to put it: short on carpet, long on smooth floor. The rover then re-planned
from the wrong heading and turned again, which from the outside looks like
hunting — turn, look, turn back, look again.

Now, having stopped for an obstacle, the rover turns **to a heading** and
stops there: bearing from the scan, arrival from the gyro, tolerance about
3°. The turn is not interrupted by re-planning, but it is abandoned at once
if the body's swept path stops being clear, if it stalls (a slipping wheel),
or if the heading goes stale.

A turn the body **cannot complete is taken as far as it goes**, not refused.
In a corner the corners of a 55×50 cm body swing only twenty-odd degrees
before meeting a wall, and demanding the whole angle be clear dropped the
rover back onto the open-loop pivots — which re-choose their direction every
cycle, so it swung one way, was stopped, swung the other, and stayed wedged
there for the rest of the run. A committed part of a turn gets the body round
in stages, and the direction cannot flip midway because the turn owns the
rover until it finishes. This is what lets it get out of a sealed corridor,
which the timed turns never managed.

The whole of this is skipped when `/imu/yaw` is not arriving. The rover falls
back to the dead-reckoned behaviour it had before the IMU existed, and says
so in `/nav_status`.

### States
| State | Meaning |
|---|---|
| `CRUISE` | Driving forward, easing back onto the original heading |
| `HALT` | Stopped, letting the scan settle before planning |
| `MANEUVER` | Executing a committed manoeuvre |
| `TURN` | Turning to a measured heading, under the gyro |
| `TRAPPED` | No way on; stopped and saying so |

## Build

```bash
source /opt/ros/jazzy/setup.bash && source ~/rover_ws/install/setup.bash && cd ~/zane_v1 && colcon build --packages-select rover_obstacle_avoidance --symlink-install
```

## Test

The planner is driven through simulated rooms by a 2-D simulator in
`test/sim_world.py`, which ray-casts a synthetic LiDAR and feeds the real
planner. 253 tests cover geometry, gap analysis, the yaw integration and bias
handling, turning to a measured heading, named scenarios (doorways, slots too
narrow, dead ends, corridors too tight to turn in, sealed boxes, picking the
roomier side, bounded retreat, returning to course), 24 randomised cluttered
rooms, and `test_arena.py` — 16 obstacle-filled arenas driven in the
production configuration, with a gyro that drifts and a scan that is noisy,
asserting that the rover never touches anything, keeps moving, covers ground
rather than circling, does not end the run given up, and finds the one way
out of a walled arena. The room runs are driven both with the heading
measured and without, because the rover has to work either way.

```bash
cd ~/zane_v1/src/rover_obstacle_avoidance && python3 -m pytest test/ -q
```

This proves the reasoning is self-consistent and does not drive the body
through a wall. It proves nothing about wheel slip, ESC deadband, scan latency
or the LiDAR's real noise — only a floor test settles those.

## Wiring

Raspberry Pi 5, 40-pin header. Pin 1 is the corner nearest the SD card, odd
numbers down the inner row.

| Signal | Goes to | Header pin | GPIO |
|---|---|---|---|
| **GY-521 VCC** | 3V3 | **1** | — |
| **GY-521 GND** | GND | **6** | — |
| **GY-521 SDA** | I2C1 SDA | **3** | GPIO 2 |
| **GY-521 SCL** | I2C1 SCL | **5** | GPIO 3 |
| **GY-521 AD0** | GND | **9** | — |
| GY-521 INT, XDA, XCL | not connected | — | — |
| ESC right, signal | PWM | 32 | GPIO 12 |
| ESC left, signal | PWM | 33 | GPIO 13 |
| ESC grounds | GND | 34 (or any GND) | — |

Three things about that table are deliberate, and each of them is a way to
destroy something or lose a day:

* **VCC on 3V3 (pin 1), not 5V.** The MPU6050 die runs at 3.3 V. Most GY-521
  boards carry a regulator and will accept 5 V, but on many of the clones the
  SDA/SCL pull-up resistors go straight to VCC — and 5 V on the Pi's 3.3 V-only
  I2C pins is how a GPIO gets damaged. 3V3 is correct on every version of the
  board, so there is no reason to take the risk.
* **AD0 to GND (pin 9)** selects address 0x68. Tie it to 3V3 for 0x69 instead,
  and set `i2c_address: 105` in the config, if something else already answers
  at 0x68.
* **The ESCs keep their own power.** Only the signal wire and a common ground
  go to the Pi. The Pi does not feed the motors, and the 5 A buck stays where
  it is.

Mount the board **flat and screwed down**, not resting on its own wires. A
gyro reads what it is bolted to; a board that can rock reports turns that did
not happen.

Enable the bus once, then reboot:

```bash
sudo raspi-config nonint do_i2c 0 && sudo sed -i 's/^dtparam=i2c_arm=on.*/dtparam=i2c_arm=on,i2c_arm_baudrate=400000/' /boot/firmware/config.txt && sudo reboot
```

400 kHz rather than the default 100 kHz: at 100 kHz a 14-byte burst takes
about 1.5 ms, which is a sixth of the read loop spent waiting on the bus.

Then confirm the chip answers — `68` must appear in the grid:

```bash
sudo apt install -y i2c-tools python3-smbus2 && i2cdetect -y 1
```

## Run

### Before the first drive

**1. Verify which way the LiDAR thinks forward is.** It is mounted facing
backwards, so bearings are rotated 180°. If that number is wrong the planner's
picture of the room is mirrored and it will drive confidently into a wall.
Nothing downstream can catch it.

Put one object about a metre dead ahead, with nothing else that close:

```bash
source /opt/ros/jazzy/setup.bash && source ~/rover_ws/install/setup.bash && python3 ~/zane_v1/tools/verify_laser_offset.py --object-in-front
```

It prints the room as the planner sees it and reports the offset that puts
that object at the front. It must agree with `laser_yaw_offset_deg` in
`config/rover_params.yaml` (currently 180).

**2. Verify which way the IMU thinks left is.** Same class of error as the
LiDAR offset, and just as invisible downstream: if the sign is wrong, every
turn runs away from the heading it wants, the error grows, and the rover
turns harder until the turn times out.

```bash
python3 ~/zane_v1/tools/verify_imu.py
```

Turn the rover **left** by hand. The number must go **up**. Turn it a known
90° and it should read about +90. If left makes it go down, set
`invert_yaw: true` under `rover_imu:` in `config/rover_params.yaml`.

Then check it does not wander while sitting still:

```bash
python3 ~/zane_v1/tools/verify_imu.py --drift 60
```

Under a degree a minute is fine — a turn takes seconds, so that is
irrelevant over one. Much more than that and the bias was measured while
something was moving, or the board is not properly fixed down.

**3. Put the rover on the floor**, in a clear space, not on a bench. LiDAR
cannot see a table edge or a stair nosing: to a planar scanner a drop is
simply open floor.

Keep it still for the first few seconds after launch: the IMU node measures
the gyro's zero at startup and will say so, loudly, in the log. Nudging the
rover during that measurement poisons every turn afterwards. If it happens:

```bash
ros2 topic pub --once /imu/recalibrate std_msgs/Bool "{data: true}"
```

### Teleop (default)

```bash
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py enable_motor_output:=true
```

### Autonomous, shadow mode — plans but publishes zero

```bash
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py mode:=autonomous
```

Watch what it would do without it moving:

```bash
ros2 topic echo /nav_status
```

### Autonomous, actually driving

```bash
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py mode:=autonomous shadow_mode:=false enable_motor_output:=true
```

The IMU node comes up with everything else. To run without it — board not
wired yet, or to compare against the old behaviour:

```bash
ros2 launch rover_obstacle_avoidance rover_navigation.launch.py mode:=autonomous shadow_mode:=false enable_motor_output:=true use_imu:=false
```

And to refuse to move unless the heading is being measured, pass
`require_imu:=true`.

Watch the heading on its own:

```bash
ros2 topic echo /imu/status
```

`mode:=teleop` and `mode:=autonomous` are mutually exclusive by design. Both
publish `Twist` to `/cmd_vel_safe`, and two publishers on the topic that
reaches the motors means the rover obeys whichever message arrived last.

### Stopping it

Pause without killing anything:

```bash
ros2 topic pub --once /nav_enable std_msgs/Bool "{data: false}"
```

## Safety Interlocks

* **Shadow mode is on by default.** Clearing it is the single act that gives
  the planner authority to move the rover.
* **Motor output is off by default** in the launch file.
* **Scan watchdog**: if `/scan` goes quiet for `scan_timeout` (0.6 s) the
  navigator commands zero. Measured firing at 0.67 s.
* **Motor watchdog**: the motor driver stops if `/cmd_vel_safe` goes stale for
  `motor_cmd_timeout` (0.3 s).
* **Hand detection**: while `/hand_detected` is true the rover holds still.
* **`TRAPPED` stops rather than guesses** when nothing is feasible.

## LiDAR Scan Mode

Use **`Sensitivity`**. Measured on this unit on 2026-09-18:

| Mode | Bins | Valid beams/scan | Max range seen |
|---|---|---|---|
| Standard | 360 | ~25 (7%) | 4.3 m |
| Express | 720 | ~145 (20%) | 6.6 m |
| Boost | 1080 | ~455 (42%) | 6.8 m |
| Stability | 720 | ~305 (42%) | 6.8 m |
| **Sensitivity** | **1080** | **~700 (65%)** | **15.8 m** |

The launch file shipped `Standard`, which left the rover navigating on 7% beam
coverage and a 4 m horizon. `tools/try_modes.sh` re-measures this if the LiDAR
is ever swapped.

## Performance

Measured on the Pi 5 against recorded scans of ~580 points: 15 ms mean and
20 ms worst case per cycle, against a 100 ms budget at 10 Hz.

## Tools

| Tool | Purpose |
|---|---|
| `tools/verify_laser_offset.py` | Check/deduce the LiDAR's forward direction |
| `tools/verify_imu.py` | Check the gyro's sign, zero and drift |
| `tools/capture_scan.py` | Record scans to JSON for offline work |
| `tools/scan_density.py` | Report valid beams per scan |
| `tools/try_modes.sh` | Compare every LiDAR scan mode |
| `tools/bench_planner.py` | Time the planner on recorded scans |
| `tools/stack_up.sh` | Bring the stack up in a detached tmux session |

## Tuning

Everything lives in `config/rover_params.yaml` under `lidar_navigator`, with a
comment on each value explaining what it trades away. The ones most worth
touching first:

* `forward_speed` (0.12 m/s) — deliberately slow for early runs.
* `stop_distance` (0.45 m) / `clear_distance` (0.90 m) — when it halts and
  when it resumes. They differ on purpose; a single threshold makes the rover
  stutter. Raising these to 0.60/1.10 looked better in simulation and was
  worse on the floor; they were put back. Where the two disagree, the floor
  wins.
* `turn_tolerance` (0.05 rad) — how close to the chosen heading counts as
  arrived. Tightening it below about 0.04 starts to fight the one-cycle lag
  between commanding a rate and measuring the result.
* `turn_min_angle` (0.20 rad) — below this the rover lets an arc absorb the
  correction rather than stopping to turn.
* `turn_clearance_margin` (0.05 rad) — slack left between where a turn stops
  and where the body would touch something.
* `margin` (0.06 m) — safety skin on every side of the body.
* `gap_clearance` (0.08 m) — slack demanded either side when threading a gap,
  so it needs 0.66 m of aperture.

Re-run the tests after tuning: the suite exercises whatever is in this file.

## Known Limitations

* **No drop-off detection.** A planar LiDAR cannot see stairs, table edges or
  kerbs. Never start the rover on a raised surface.
* **Obstacles below or above the scan plane are invisible** — a low cable, a
  cat, an overhanging shelf.
* **Position is still dead-reckoned from commanded velocity**, with no
  encoders. The *heading* is now measured, but how far the rover has travelled
  is not, so its idea of where it is remains a rough estimate used only for
  "has it moved at all lately".
* **The heading is gyro-only, so it drifts.** There is no magnetometer and no
  absolute reference. The bias is measured at startup and re-measured whenever
  the rover is standing still, which holds it to well under a degree a minute
  — irrelevant across a turn that takes seconds, and worth knowing about
  across a long run.
* **The rover must be still while the gyro calibrates**, for the first couple
  of seconds after launch. The node says so loudly; nudging it then poisons
  every turn afterwards, and `/imu/recalibrate` is the way out.
* **The planner has no goal.** It drives forward, avoids what it meets, and
  eases back onto its original line. It is not navigating to anywhere.

## Arena Simulator

`sim/` is a physics model of the Caterpillar Autonomy Challenge arena and of
this rover (built from the CAD export), so the autonomy stack can be driven
thousands of times before it is driven once on sand. It wraps the
**unmodified** production planner and the production duty map with a LiDAR,
gyro and webcam model, an ArUco marker localiser, an A* route planner and a
stage-1 mission controller (`LOCALIZE -> TO_EXCAVATION -> EXCAVATE -> TO_DUMP -> DUMP`).
A second-generation 3D arena adds deformable M-sand, a bucket and servo, and
an electrical drive and battery model; `sim/view_unreal.py` renders the same
physics in Unreal Engine 5.

```bash
pip install mujoco trimesh opencv-python scipy pyyaml networkx
python sim/run.py --layout diagram --plot out.png          # one episode
python sim/run.py --viewer                                 # watch it live
python sim/batch.py --seeds 0-11 --sheet grid.png          # many, in parallel
python -m pytest sim/ -q
```

<p align="center">
  <img src="sim/media/plot_diagram.png" alt="Two-cycle mission on the diagram layout" width="640">
</p>

On the diagram layout (seed 1) the simulated rover completed both cycles in
366 s with no rock or wall contacts. Full documentation, modelling
assumptions and honest limits are in [`sim/README.md`](sim/README.md) and
[`sim/unreal/README.md`](sim/unreal/README.md).

## Candidate Algorithms (`test_cases/`)

Built and simulated ahead of hardware time and deliberately **not wired into
`src/`** until proven on the rover:

| Folder | Answers |
|---|---|
| `crater_detection/` | Can one tilted LiDAR see 40–50 cm craters? |
| `speed_tuning/` | How fast can it cross without hitting things? |
| `wall_filter/` | Can we prove we don't navigate by the walls? |
| `localization/` | Where is the rover, with markers only behind it? |
| `mission/` | Does a goal bearing actually get it there? |

```bash
python3 -m pytest test_cases/ -q
```

Details in [`test_cases/README.md`](test_cases/README.md).

## Status

From [`HANDOFF.md`](HANDOFF.md) (2026-09-24):

- **Working in simulation:** obstacle avoidance on sand, IMU turns, route
  planning around rocks, the virtual fence, marker localization within ~7 m,
  and the full mission loop on the diagram layout.
- **Open:** marker localization is the weak link on random fields; nothing in
  `sim/` or `test_cases/` is wired into `src/` yet; craters are deferred to
  stage 2 (tilted LiDAR); the GY-521 power connection needs fixing before the
  IMU is re-validated on hardware.

## Author

**Aadithya G** - [@aadithya5675-collab](https://github.com/aadithya5675-collab)

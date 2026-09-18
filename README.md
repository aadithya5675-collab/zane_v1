# Zane v1 (Rover Obstacle Avoidance)

ROS 2 (Jazzy) package for the Zane v1 rover: LiDAR-driven obstacle avoidance
and autonomous local navigation, with no map and no SLAM.

The rover is **55 cm long and 50 cm wide**, with the **LiDAR at the exact
centre** of the deck and the **camera at the front middle**. Those numbers are
not decoration -- the planner reasons about the real oriented rectangle, so
the inscribed radius (0.25 m) and the circumscribed radius (0.372 m) differ
enough to change what it will and will not attempt.

## Contents

### Autonomous navigation (the current stack)
* `rover_geometry.py` — footprint, clearance, collision and trajectory
  rollout. Pure geometry, no ROS.
* `scan_geometry.py` — scan to obstacle points, self-return filtering,
  despeckling, and gap analysis. No ROS.
* `local_planner.py` — candidate manoeuvre generation, footprint sweeping,
  scoring, and the state machine. No ROS.
* `lidar_navigator_node.py` — the ROS wiring, parameters and safety
  interlocks.

### Existing nodes
* `obstacle_avoidance_node.py` — teleop mode: vetoes operator commands
  against the scan.
* `rover_motor_driver.py` — PWM motor output from `/cmd_vel_safe`.
* `rover_teleop.py` — keyboard teleoperation.
* `image_processing_node.py` — camera processing.

## How the planner works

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

### States
| State | Meaning |
|---|---|
| `CRUISE` | Driving forward, easing back onto the original heading |
| `HALT` | Stopped, letting the scan settle before planning |
| `MANEUVER` | Executing a committed manoeuvre |
| `TRAPPED` | No way on; stopped and saying so |

## Build

```bash
source /opt/ros/jazzy/setup.bash && source ~/rover_ws/install/setup.bash && cd ~/zane_v1 && colcon build --packages-select rover_obstacle_avoidance --symlink-install
```

## Test

The planner is driven through simulated rooms by a 2-D simulator in
`test/sim_world.py`, which ray-casts a synthetic LiDAR and feeds the real
planner. 146 tests cover geometry, gap analysis, named scenarios (doorways,
slots too narrow, dead ends, corridors too tight to turn in, sealed boxes,
picking the roomier side, bounded retreat, returning to course) and 24
randomised cluttered rooms.

```bash
cd ~/zane_v1/src/rover_obstacle_avoidance && python3 -m pytest test/ -q
```

This proves the reasoning is self-consistent and does not drive the body
through a wall. It proves nothing about wheel slip, ESC deadband, scan latency
or the LiDAR's real noise — only a floor test settles those.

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

**2. Put the rover on the floor**, in a clear space, not on a bench. LiDAR
cannot see a table edge or a stair nosing: to a planar scanner a drop is
simply open floor.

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

`mode:=teleop` and `mode:=autonomous` are mutually exclusive by design. Both
publish `Twist` to `/cmd_vel_safe`, and two publishers on the topic that
reaches the motors means the rover obeys whichever message arrived last.

### Stopping it

Pause without killing anything:

```bash
ros2 topic pub --once /nav_enable std_msgs/Bool "{data: false}"
```

## Safety interlocks

* **Shadow mode is on by default.** Clearing it is the single act that gives
  the planner authority to move the rover.
* **Motor output is off by default** in the launch file.
* **Scan watchdog**: if `/scan` goes quiet for `scan_timeout` (0.6 s) the
  navigator commands zero. Measured firing at 0.67 s.
* **Motor watchdog**: the motor driver stops if `/cmd_vel_safe` goes stale for
  `motor_cmd_timeout` (0.3 s).
* **Hand detection**: while `/hand_detected` is true the rover holds still.
* **`TRAPPED` stops rather than guesses** when nothing is feasible.

## LiDAR scan mode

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
  stutter.
* `margin` (0.06 m) — safety skin on every side of the body.
* `gap_clearance` (0.08 m) — slack demanded either side when threading a gap,
  so it needs 0.66 m of aperture.

Re-run the tests after tuning: the suite exercises whatever is in this file.

## Known limitations

* **No drop-off detection.** A planar LiDAR cannot see stairs, table edges or
  kerbs. Never start the rover on a raised surface.
* **Obstacles below or above the scan plane are invisible** — a low cable, a
  cat, an overhanging shelf.
* **Heading restoration is dead-reckoned from commanded velocity**, with no
  encoders, so it drifts. It is only ever used as a preference, never as a
  position estimate.
* **The planner has no goal.** It drives forward, avoids what it meets, and
  eases back onto its original line. It is not navigating to anywhere.

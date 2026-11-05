# Zane's digital twin — plan and status

*Started 2026-11-05. The living plan: update the status column as work lands.*

## What the twin is

One rover, kept in three linked replicas, each held to the real one by measurements:

| Replica | Where | It answers |
|---|---|---|
| **CAD twin** | `cad/` + Fusion `Rover Test'27` | what the rover *is*: geometry, mechanisms, clearances, masses |
| **Simulation twin** | `sim/gazebo/` | what the rover's own code *does*, run unchanged on emulated hardware, in the floor course or the 2026 competition arena |
| **Data twin** *(planned)* | `sim/gazebo` replay / mirror | what the real rover *did*: its logs played back into the same world, side by side with the simulation's prediction |

The MuJoCo simulator (`sim/`, deformable M-sand, bucket digging) stays the place for sand
physics; Gazebo cannot dig. The two meet through the same rover numbers.

```mermaid
flowchart LR
  subgraph Physical
    R[Zane rover<br/>Pi 5 · OG555 ×4 · RPLIDAR A1<br/>GY-521 · webcam · lift + servo bucket]
  end
  subgraph CAD["CAD twin (cad/)"]
    F[Fusion: Rover Test'27<br/>+ v2 rear-excavator branch]
    X[STEP · STL · parts.json]
  end
  subgraph SIM["Simulation twin (sim/gazebo)"]
    M[zane_rover model<br/>tape geometry, CAD meshes]
    E[emulated hardware<br/>lgpio→ESC · smbus2→MPU6050<br/>RPLIDAR+sllidar · webcam topic]
    W[worlds: marker course<br/>2026 arena, random per run]
    C[calibration<br/>esc_calibration.yaml]
  end
  subgraph CODE["Rover software (src/)"]
    S[rover_obstacle_avoidance<br/>unchanged on rover and in sim]
  end
  F --> X --> M
  R -- tape, scale, floor runs --> C --> M
  S -- deploy --> R
  S -- same code --> E
  E <--> M
  M --- W
  R -. bags (planned) .-> D[Data twin:<br/>replay & compare]
  D -. fit .-> C
```

## Status

| Piece | State | Verified by |
|---|---|---|
| Real code runs unchanged in the sim (motor driver, IMU node, navigator, marker node) | **done** | `sim/gazebo/test/test_devices.py` (the real `MPU6050` class on the emulated chip); full seeks |
| Hardware emulation: ESC + OG555 torque line, MPU6050 registers, RPLIDAR + sllidar binning, webcam | **done** | unit tests; the real imu_node calibrates to the emulated bias (+1.79 °/s) |
| Motion calibrated to the floor | **done** | 7/7 straight duty→speed points exact; drive 11's turn table within 0.034 rad/s (`esc_calibration.yaml` `fit:`) |
| Floor course of drives 11–13 | **done** | calibrated seek: ARRIVED 46 s, bucket 0.14 m from the board, 0 contacts — the route the real drives took |
| **2026 competition arena** (rulebook p. 3, 8–9, 12–15), random per run | **done** | seed 7: the real code crossed into the excavation zone at 52.8 s, 0 rock contacts, 0 craters → 300/300 travel automation |
| Judge model (zones, rock/crater/wall contacts, travel-automation points) | **done** | `run_monitor` → `report.json` `competition:` |
| **v2 rear excavator in CAD** | **done** — saved in Fusion as `Zane v2 - rear excavator` (New Project; v2 adds the electronics) | Fusion interference analysis: no clashes in dig / carry / dump; dig 15 mm below the tyres, carry 52 mm clear |
| **Every electronic part and sensor in the v2 CAD** (LiDAR, Pi 5, webcam, GY-521, battery, ESCs, buck; lift driver and servo BEC proposed) | **done** — real outlines, masses in the materials (1.11 kg) | no clashes in stow / dig / carry / dump; nothing within 5 mm of the LiDAR scan plane (`cad/fusion/10_check_electronics.py`) |
| v2 geometry in the simulation | next | needs the weights (Phase 2); v2's webcam is below the scan plane (lens ~177 mm up), the sim still has v1's estimate |
| Planner footprint with a rear overhang (`rear_extra`) | next | `Footprint` only has `front_extra` today |
| Excavation & dump control code (lift motor, servo) | not started | no ROS code drives the bucket yet |
| Sand in the Gazebo arena (payload, berm volume) | not started | MuJoCo has it; Gazebo needs a payload model |
| Data twin: bag replay, live mirror | not started | |

## The plan

### Phase 0 — simulation twin of the navigation stack ✅ (2026-11-05)
Gazebo Harmonic in WSL; the rover's code unchanged; emulated hardware below its drivers;
calibrated to the floor; the marker course rebuilt from drive 12's scan.

### Phase 1 — the competition, and the excavator design ✅ (2026-11-05)
* `zane_gazebo.arena`: the 2026 arena — 9×5 m, start zone 2×2 m, obstacle zone x 0–5,
  excavation x 5–9, construction zone 2.6×2.0 m top right with the berm target (1.5×0.9 m
  rule text, or 1.9×1.03 m schematic label), the central column, ≥3 rocks (30–40 cm) and
  ≥3 craters (≤50 cm) drawn at random within the rules each run, a random start pose and
  heading, sand terrain with real crater bowls, markers only where the rules allow (≤60 cm,
  one on the start-zone wall, none in the obstacle or construction zones).
* `run_monitor` judges a run: when the rover left the start zone, when any part of it
  crossed into the excavation zone, every rock contact and crater crossing in the obstacle
  zone (−20 points each), wall contacts, and the travel-automation points.
* `cad/`: the v2 branch — the master's own lift and bucket moved to the back, made to dig.

### Phase 2 — the real numbers (needs: the weights, tomorrow morning)
Measurements to bring, and where each goes:

| Measure | How | Feeds |
|---|---|---|
| Rover mass, complete, no sand | scale | `gen_models.py` `MASS_*`; the score's kg |
| Mass of: battery, Pi + cooler, each OG555, each wheel, lift assembly, servo, bucket, deck | scale | CAD materials → mass properties → sim inertias and CoM |
| Centre of mass | balance on a rod across, then along | `gen_models.py` `COM` |
| Tyre diameter over the tread, and width | calipers | `WHEEL_RADIUS` (sim 131 mm, CAD 146 mm, spec 125 mm — they disagree) |
| Overall length/width with the bucket at the back, LiDAR position | tape | planner `length`, `width`, new `rear_extra`; sim body |
| Camera height and tilt | tape, phone level | `CAMERA` in `gen_models.py` (0.22 m, 10° are guesses) |
| A 360° spin and a 3 m straight run **on sand** | stopwatch / LiDAR, as on the floor | a sand tyre fit (`calibrate.py --write` into a sand calibration) |
| Lift: time for full stroke, current | stopwatch, meter | lift motor model |
| One scoop: grams of sand per scoop (struck and heaped) | scale | payload model, cycle planning |

Then: assign materials in the CAD from the weights; regenerate the sim rover from the v2
CAD (rear bucket, prismatic lift joint, revolute bucket joint); add `rear_extra` to the
planner's `Footprint`, with tests; re-run the floor calibration with the true mass.

### Phase 3 — excavation and dump, in code and in the twin
* A ROS node for the lift motor and the bucket servo (PWM from the Pi), with the same
  fail-closed habits as the motor driver.
* In the twin: emulated servo PWM → a position-controlled revolute joint with the servo's
  torque limit; lift motor PWM → the lead-screw slider; a payload model (sand mass in the
  bucket from dig depth and time, released on dump) so cycles can be timed and weighed.
* Mission logic: travel → dig (reverse into the excavation zone) → carry → reverse to the
  berm target → dump; two cycles for full autonomy (600 points).

### Phase 4 — the data twin
* **Replay**: a real run's bag (`/cmd_vel_safe`, `/imu/yaw`, `/scan`, `/nav_status`) driven
  into the sim; compare the simulated and real yaw and scans; the residual becomes the next
  calibration target (`calibrate.py` fits from bags instead of hand-typed tables).
* **Mirror**: the Pi's telemetry streamed to the laptop during a run (allowed: telemetry
  for health monitoring, rulebook p. 4), shown in the arena view next to the plan. Note
  the rule: no orientation data may be *sent to* the rover during autonomy.

### Phase 5 — the score
Full missions in the arena; estimate BCP-mass (cm³ / min / kg) and BCP-energy
(cm³ / min / Wh) from the twin's payload and the powertrain's energy (the MuJoCo powertrain
already integrates watt-hours); choose speeds, scoop sizes and the servo by score.

## Keeping the twin true

* **One source per number.** Geometry: the tape measure until the CAD matches it; the CAD
  after. Motion: `esc_calibration.yaml`, fitted, never hand-edited. Code: `src/`, never
  forked for the sim — the sim's only override is `sim/gazebo/zane_gazebo/config/sim_overrides.yaml`
  (one line: the camera is a topic).
* **Every change to the rover is a change to the twin**: a new part → CAD → `gen_models.py`;
  a new floor measurement → `calibrate.py`; a new node → it runs in `sim.launch.py` as-is.
* **Say what is not verified.** Estimates are marked as estimates where they live
  (`gen_models.py`, `arena.py`, `cad/README.md`).

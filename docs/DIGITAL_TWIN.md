# Zane's digital twin — plan and status

*Started 2026-11-05. The living plan: update the status column as work lands.*

> **2026-11-05: the excavator is out, the focus is autonomy.** A team-mate is designing a new
> excavation and dump mechanism. Until it arrives, the CAD and the simulation are the **base
> rover** (no lift, servo or bucket), and the work is making the travel autonomy perfect in
> the arena (Phase 2 below). The new mechanism then goes onto this base (Phase 3).

## What the twin is

One rover, kept in three linked replicas, each held to the real one by measurements:

| Replica | Where | It answers |
|---|---|---|
| **CAD twin** | `cad/` + Fusion `Zane v2` (base rover, from the master `Rover Test'27`) | what the rover *is*: geometry, mechanisms, clearances, masses |
| **Simulation twin** | `sim/gazebo/` | what the rover's own code *does*, run unchanged on emulated hardware, in the floor course or the 2026 competition arena |
| **Data twin** *(planned)* | `sim/gazebo` replay / mirror | what the real rover *did*: its logs played back into the same world, side by side with the simulation's prediction |

The MuJoCo simulator (`sim/`, deformable M-sand, bucket digging) stays the place for sand
physics; Gazebo cannot dig. The two meet through the same rover numbers. (MuJoCo still has
the old bucket; it was not changed.)

```mermaid
flowchart LR
  subgraph Physical
    R[Zane rover<br/>Pi 5 · OG555 ×4 · RPLIDAR A1<br/>GY-521 · webcam<br/>excavator: being redesigned]
  end
  subgraph CAD["CAD twin (cad/)"]
    F[Fusion: Rover Test'27 master<br/>→ Zane v2 base rover]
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
| Floor course of drives 11–13 | **done** | calibrated seek: ARRIVED 46 s, front (then the bucket) 0.14 m from the board, 0 contacts — the route the real drives took |
| **2026 competition arena** (rulebook p. 3, 8–9, 12–15), random per run | **done** | seed 7: the real code crossed into the excavation zone at 52.8 s, 0 rock contacts, 0 craters → 300/300 travel automation |
| Judge model (zones, rock/crater/wall contacts, travel-automation points) | **done** | `run_monitor` → `report.json` `competition:` |
| **Excavator removed** from the CAD and the simulation (2026-11-05) | **done** — saved in Fusion as `Zane v2 - base rover` (version 3) | `cad/fusion/11_remove_excavator.py`, `12_fill_old_lift_holes.py`; the sim rover's bucket, servo and brackets gone (3.38 kg). The rear excavator of 2026-11-05 is in git history and Fusion versions 1–2 |
| **Every electronic part and sensor in the CAD** (LiDAR, Pi 5, webcam, GY-521, battery, ESCs, buck) | **done** — real outlines, masses in the materials (1.06 kg) | no clashes; nothing within 5 mm of the LiDAR scan plane (`cad/fusion/10_check_electronics.py`) |
| **Autonomy scoreboard**: the arena over many seeds, trial parameters per batch | **in progress** | `sim/gazebo/tools/arena_batch.sh` → `results.csv` |
| New excavation & dump mechanism (CAD, sim, control code, planner footprint) | **waiting** for the team-mate's design | |
| Sand in the Gazebo arena (payload, berm volume) | not started | MuJoCo has it; Gazebo needs a payload model |
| **Lab block course twin (2026-11-06)**: `world:=lab_course`, built from drive 1's first scan; the webcam at its measured mount (10.6 cm, 9.5° down, 6.4° left); the ESC refitted to that day's speed (0.069 m/s at 0.12 commanded) | **done** | drive 1 replayed: the same decisions in the same order (no room to turn → gyro 0 → stop 0.30 m short → sidestep 25° right → "ran long"); within 0.01 m at 5 s, 0.07 m at 10 s, 0.25 m at 20 s; after a 0.50 vs 0.60 m sidestep choice the two part (0.8 m at 45 s) |
| Data twin: the real path from a bag (`sim/gazebo/tools/real_path.py`: LiDAR scan matching + gyro) and real vs twin on one course (`compare_twin.py`) | **done** for the lab course | drive 1: 3.26 m real; matching loses track under desks (drive 2) |
| Twin tyres refitted to the lab (2026-11-18): `mu_lateral` 0.545, `slip` 1.0 from 17 real pivots (`bag_turns.py`) | **done** | 0.38 rad/s: real 0.113 / sim 0.114; 0.60: 0.525 / 0.523. Drives 1 and 4 replay as before: what still separates them is planner decisions at thresholds (a 0.50 vs 0.60 m sidestep, a 1 cm room-to-turn), not turn rate |
| Seek odometry checked on the bags (2026-11-19, `odometry_check.py`): commanded-speed dead reckoning vs LiDAR scan matching (`scan_odometry.py`) vs the scan-to-map path | **done** | dead reckoning 0.15-2.1 m off (median), scan matching 0-6 cm; now the rover's default (`seek_lidar_odometry`), lab twins with the camera on: 0 contacts on both layouts |
| WSL rebuilt from scratch (`sim/gazebo/tools/setup_wsl.sh`) after the distro was lost | **done** | rover tests pass, sim tests 63/63, GPU rendering (D3D12, RTX 4060) |
| Live mirror | not started | |

## The plan

### Phase 0 — simulation twin of the navigation stack ✅ (2026-11-05)
Gazebo Harmonic in WSL; the rover's code unchanged; emulated hardware below its drivers;
calibrated to the floor; the marker course rebuilt from drive 12's scan.

### Phase 1 — the competition arena ✅ (2026-11-05)
* `zane_gazebo.arena`: the 2026 arena — 9×5 m, start zone 2×2 m, obstacle zone x 0–5,
  excavation x 5–9, construction zone 2.6×2.0 m top right with the berm target (1.5×0.9 m
  rule text, or 1.9×1.03 m schematic label), the central column, ≥3 rocks (30–40 cm) and
  ≥3 craters (≤50 cm) drawn at random within the rules each run, a random start pose and
  heading, sand terrain with real crater bowls, markers only where the rules allow (≤60 cm,
  one on the start-zone wall, none in the obstacle or construction zones).
* `run_monitor` judges a run: when the rover left the start zone, when any part of it
  crossed into the excavation zone, every rock contact and crater crossing in the obstacle
  zone (−20 points each), wall contacts, and the travel-automation points.
* (`cad/` also carried a rear excavator for a day; it was removed for the team-mate's new
  mechanism — git history, Fusion versions 1–2.)

### Phase 2 — perfect travel autonomy (now)
The target: from any random start, in every random arena, the rover reaches the excavation
zone with **0 rock contacts and 0 crater crossings** (300/300), quickly. Measured with
`arena_batch.sh` over a fixed set of seeds, every change against the same seeds, every change
switchable (the CHANGES.md house rule). Known gaps:

* **Rock clearance**: the planner keeps zero margin by choice; the rover brushed a rock on
  seed 57039 (the LiDAR sees a rock's slice at 15 cm, the body meets its wider base).
* **Craters**: a 2D LiDAR 15 cm up cannot see a depression; today the rover avoids craters
  only by luck.
* **Search time**: from a random heading the marker search can take 30 s.
* The start-zone wall marker (id 1) is unused; it could give the heading at once.

### Phase 2b — the real numbers
Measurements to bring, and where each goes:

| Measure | How | Feeds |
|---|---|---|
| Rover mass, complete, no sand | scale | `gen_models.py` `MASS_*`; the score's kg |
| Mass of: battery, Pi + cooler, each OG555, each wheel, deck | scale | CAD materials → mass properties → sim inertias and CoM |
| Centre of mass | balance on a rod across, then along | `gen_models.py` `COM` |
| Tyre diameter over the tread, and width | calipers | `WHEEL_RADIUS` (sim 131 mm, CAD 146 mm, spec 125 mm — they disagree) |
| Overall length/width (base rover, then with the new mechanism), LiDAR position | tape | planner `length`, `width`, `front_extra`; sim body |
| Camera height and tilt | tape, phone level | `CAMERA` in `gen_models.py` (0.22 m, 10° are guesses) |
| A 360° spin and a 3 m straight run **on sand** | stopwatch / LiDAR, as on the floor | a sand tyre fit (`calibrate.py --write` into a sand calibration) |
| (with the new mechanism) its motion times, currents, grams per scoop | stopwatch, meter, scale | mechanism and payload models |

Then: assign materials in the CAD from the weights; re-run the floor calibration with the
true mass.

### Phase 3 — excavation and dump, with the team-mate's mechanism (waiting)
* Its CAD onto the base rover; its joints and actuators into the sim rover; the planner's
  footprint (`front_extra`, a new `rear_extra` if it sticks out behind).
* A ROS node for its actuators (PWM from the Pi; GPIO 18 and 19 are free hardware PWM), with
  the same fail-closed habits as the motor driver; in the twin, emulated PWM to its joints,
  and a payload model so cycles can be timed and weighed.
* Mission logic: travel → dig → carry → berm target → dump; two cycles for full autonomy
  (600 points).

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

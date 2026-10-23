# MuJoCo arena simulator — stage 1

A physics model of the Caterpillar Autonomy Challenge arena and of *this*
rover (built from the CAD export), so the autonomy stack can be driven
thousands of times before it is driven once on sand.

```bash
pip install mujoco trimesh opencv-python scipy pyyaml networkx
python sim/prepare_assets.py "path/to/Rover Test'27.stl"   # once, after CAD changes
python sim/run.py --layout diagram --plot out.png          # one episode
python sim/run.py --seed 3 --video out.mp4                 # with video
python sim/run.py --viewer                                 # watch it live
python sim/batch.py --seeds 0-11 --sheet grid.png          # many, in parallel
python -m pytest sim/ -q                                   # 23 checks, ~15 s
python -m pytest sim/ -q -m slow                           # plus a full mission
```

An episode runs about 3× faster than real time with video off.

## The 3D arena (second generation)

`arena3d.py` is the world for the whole dig–carry–dump cycle, built from the
prototype's **STEP** (the STEP keeps part names, so the bucket, servo and
wheels come apart; the STL export is one welded soup) and from the parts on
the rover. The stage-1 world above is untouched and its tests still pass.

```bash
pip install cascadio fast-simplification numba          # STEP loading, decimation, the sand solver
python sim/prepare_rover.py "path/to/Rover Test'27.step" # once, after CAD changes
python sim/view3d.py                                     # new random arena every launch
python sim/view3d.py --seed 1234                         # a particular arena again
python sim/view3d.py --lite                              # Raspberry Pi 5 (4 GB) settings
python sim/view3d.py --cells 3                           # a 3S drive pack instead of 6S
python sim/view3d.py --snapshot out.png                  # render views, no window
python -m pytest sim/test_arena3d.py sim/test_driver.py -q   # 24 checks, ~1.5 min
```

Keys in the viewer work the ESC like a transmitter: Up/Down throttle (2 % of
full a press), Left/Right steer, End neutral (the ESC brakes); Insert/Delete
curl/tip the bucket 15°, Home = dig pose, PgUp = carry, PgDn = dump. The panel
shows speed, slip and sinkage, the PWM duty, battery volts/amps/Wh, motor
currents, servo torque as a share of its 60 kg-cm, and the payload against
the 1 kg target.

**Photoreal view:** `python sim/view_unreal.py` runs the same physics and
has Unreal Engine 5.8 draw it (Lumen, sky and sun, the rover's webcam view,
same keys). Build the Unreal side once with `python sim/unreal/build.py`;
see [unreal/README.md](unreal/README.md).

### What is modelled

| | |
|---|---|
| **Forward** | the bucket end; the webcam sits over the bucket on a short mast facing the same way (the CAD has no camera part; move it in `rover_xml`) |
| **Sand** | M-sand as IS 383 defines it (`msand.py`): a fine aggregate crushed from granite (default) or basalt (`--rock basalt`), every grain under 4.75 mm, graded to Zone II -- a typical crushed-sand curve, FM 2.67, D50 0.65 mm, 8 % fines. Granite: 1550 kg/m³ loose, repose 38°, φ 40°, c 0.7 kPa, salt-and-pepper grey-beige from its minerals; basalt: 1680 kg/m³, dark grey. Typical published values -- each is a parameter with the bench test that would replace it |
| **Bed** | a 15.6 mm deformable heightfield (`terrain.py`) that the bucket cuts, low chassis parts plough, tyres rut, and that avalanches to its angle of repose |
| **Loose sand** | 8 mm parcels (11 mm on `--lite`) -- each stands for ~1800 real grains, since simulating every grain would take millions -- in a numba position-based solver (`granular.py`), up to 2600 of them, two-way coupled to the bucket: they ride in it and pour out of it, and the servo carries their real weight (the force on the bucket matches the load's weight to 1 %). Landed particles merge back into the heightfield; volume is conserved exactly (a test checks it) |
| **Wheels** | the CAD tyre (131 mm, lugged) and rim, tessellated from the STEP's exact surfaces at 0.12 mm (33k faces a tyre, no decimation: decimating the STEP's patchwork tears the tread). Terramechanics per tyre, from its load and slip: Bekker sinkage and compaction drag, Mohr-Coulomb shear with Janosi-Hanamoto slip. The tyre sits in the sand as deep as it sinks and leaves a rut that deep. It stands on the bed averaged over its contact patch (`terrain.PATCH_SIGMA`, 2.3 cm): loose furrows give way under a tyre, where a rigid grid held it like a rail (a pivot stalled at 0.2 deg/s; now ~59 deg/s) |
| **Roost** | a tyre turning faster than it travels throws sand off its lugs -- 5 % of the layer it shears, carved from under its trailing edge -- so a spinning tyre sprays sand back and digs itself in; the sand lands and rejoins the bed (volume conserved) |
| **Digging** | the cut resists the bucket with the Reece/McKyes force for M-sand at the depth and width being cut; sand enters the drum only through its mouth, with the lip in the sand; anything else is shoved aside |
| **Drive** | electrical (`powertrain.py`): PWM duty → ESC (1.5 ms neutral, 2.0 ms full, drag brake) → OG555 12 V 500 RPM gearmotor with back-EMF → wheel torque. 125 mm wheels, black tyre, blue hub |
| **Battery** | 3500 mAh LiPo, 6S assumed, with voltage sag and a watt-hour meter (the berm score divides by Wh) plus 10 W for the Pi 5, LiDAR and camera |
| **Servo** | 60 kg-cm, 270° travel centred on the CAD pose, its own position loop limited by its motor's torque-speed line |

### Measured on the prototype

| | |
|---|---|
| One scoop | **~1.0–1.1 kg (0.65–0.75 L)** of loose M-sand, on the 1 kg design payload; heaped it reaches 0.9 L but spills when the rover moves |
| Servo | holding 1 kg curled uses ~1 % of its torque; curling the lip up *through* the heap saturates it (5.88 N m) — back out a few cm first |
| Wheels in loose M-sand | ~11–16 mm sinkage, rolling resistance ≈ 0.23 of weight, 15–60 % slip; driving into a heap at 10 % throttle the rover stalls once the cut is ~4 cm deep |
| Duty → speed on 6S | 7.72 % does not move the rover, 7.84 % ≈ 0.11 m/s, 8.08 % ≈ 0.66 m/s. The 500 RPM motors and 125 mm wheels make 3.3 m/s at 12 V unloaded; on 6S the calibrated band 7.8–8.2 % is up to ~2 m/s unloaded, and full duty would put 25 V on 12 V motors |
| Ground clearance | the bucket's drum and side plates clear hard ground by only **~1.2 cm, at any curl** (they are round about the pivot). In loose M-sand the tyres sink ~12 mm, so the bucket drags through the bed even when carrying, shoving ~0.8 L aside per metre driven. Raising the pivot 2–3 cm (or trimming the plates' lower corners) would stop it |
| Dumping | the pivot is 60 mm up, and 0.7 L poured makes a 7 cm cone, so a bucket tipped in place buries its own mouth: dump while backing off |
| Energy | one dig–carry–dump cycle (~14 s) ≈ 0.1 Wh, ~40 % of it the electronics |
| Wheels' rating | Robocraze rates the 125 mm wheel for 3 kg on four wheels; the estimated rover is ~3.7 kg before sand |

Masses are itemised estimates in `MASS` (the CAD has none): weigh the rover.

Honest limits of the 3D arena:

- **Assumed, not measured:** the 6S pack (pass `--cells 3` if the drive pack
  is 3S), a linear ESC throttle between 1.52 ms and 2.0 ms, the OG555's stall
  point (derived from its rated point), the servo's 7.4 V speed, all M-sand
  constants, every mass. Each is one number in `powertrain.py`, `msand.py` or
  `MASS`, with the bench test that replaces it written next to it.
- Particles are spheres to the solver (the chips are drawn angular); their
  angularity is only in their friction. They collide with the bucket, the
  sand and the walls, not with rocks or the chassis.
- The heightfield cannot overhang, so a dug face stands at the angle of
  repose at most, never undercut.
- The LiDAR, gyro and marker perception from stage 1 are not wired into this
  world yet.

Speed on the laptop: ~2.4× real time driving, 1.6-2.2× while digging and
carrying (the particle solver's neighbour lists are built in parallel;
ploughing, ruts and roost run at 50 Hz).
Memory: 520 MB headless, 1.5 GB rendering (`high`); 450 MB / 0.9 GB `--lite`.
On a Pi 5 run `--lite`; the simulator is meant for the laptop, the rover's
own code for the Pi.

Bugs worth knowing if you touch this code: one actuator on a tendon over
both wheels of a side is an open differential (the unloaded wheel spins);
MuJoCo caches each body's collision bits at compile time (`body_contype`);
sand raised under the bucket after it has cut must be cut again before the
physics step, or it crushes the load out through the drum; shrinking a
tyre by its whole sinkage in one step makes it land hard, read a huge load
and sink further — the load is filtered and capped and the sinkage
rate-limited; and numba's `argsort` is ten times slower than a counting sort
on hash keys.

## What is modelled

| | |
|---|---|
| **Rover** | The CAD export, split into chassis / LiDAR / wheel meshes. 51 × 47.5 cm over the tyres, 4WD skid steer, 131 mm wheels, wheelbase 0.38 m, track 0.415 m, LiDAR scan plane 0.153 m up, camera at the front edge 0.13 m up. Collision uses primitives of the same size. |
| **Sand** | A heightfield with rake furrows, metre-scale mounds and fine grain; soft contact so tyres sink; µ 0.55; rolling resistance 0.15 × wheel load. |
| **Glass walls** | Solid to the body, **invisible to the LiDAR**. Contact is counted (−50 each). |
| **LiDAR** | RPLIDAR A1: 720 beams at 10 Hz, 0.15–12 m, 1 % range noise, 2 % dropout, mounted yawed 180° so the production scan pipeline has to undo it exactly as on the Pi. |
| **Gyro** | MPU6050 z-rate only, with a residual bias and noise. No accelerometer is read, ever. |
| **Webcam** | 640 × 480, 50° vertical FOV, rendered offscreen, then blurred and noised before detection. |
| **ESC** | The **production** `motor_duty.DutyProfile` with the bench calibration from `rover_params.yaml`, plus a model of duty → wheel speed and a motor lag. |
| **Per-run randomness** | Rock field, start pose and heading, sand, gyro bias, battery (±10 % top speed), left/right motor mismatch (±5 %). The rover's estimator knows none of it. |

## The arena

Zones come from the rules diagram's printed dimensions (the drawing is not to
scale, so only the numbers were used):

```
starting zone      x 0.0-2.0   y 3.0-5.0      construction  x 0.0-2.0  y 0.0-1.5
obstacle zone      x 2.0-7.5   y 0.0-5.0      excavation    x 7.5-9.0  y 0.0-5.0
```

Origin at the bottom-left corner, +x along the 9 m length, +y along the 5 m
width. The berm target is 1.25 × 0.9 m at the X/Y announced on the day
(`Layout(berm_x=..., berm_y_from_top=...)`). The strip at x 0–2, y 1.5–3
belongs to no zone and the diagram puts a rock in it.

**Two markers**, one per destination: `M0` on the east wall behind the
excavation zone, `M1` on the west wall behind the construction zone, 0.40 m
square at 0.35 m height. *The rules restrict markers to the starting zone
plus one on its wall — this placement needs checking against them.* Marker
placement is data: edit `default_markers()`.

## The autonomy stack (`autonomy.py`)

```
LOCALIZE -> TO_EXCAVATION -> EXCAVATE -> TO_DUMP -> DUMP -> (repeat) -> DONE
```

- **Local planner** — the production `LocalPlanner`, unmodified, with the goal
  bearing fed in as `desired_bearing` (the integration from
  `test_cases/mission`). It owns every motion, including IMU turns.
- **Estimator** — no encoders: heading from the gyro, speed predicted through
  the ESC model, corrected by marker fixes. Fixes further than 1.5 m from the
  estimate are rejected unless three agree.
- **Virtual fence** — the arena boundary placed in the body frame from the
  *estimated* pose and handed to the planner as obstacle points. This is how
  the rover keeps off walls it cannot see: from knowing where it is, not from
  sensing them.
- **Route planner** (`planning.py`) — a 5 cm grid of every rock the LiDAR has
  seen, in arena coordinates, and A* over it with obstacles inflated by the
  body half-width. The local planner steers for a point 1 m along the route.
- **Recovery** — no progress for 15 s ⇒ reverse straight out and re-plan.

## Measured findings

**The ESC calibration makes commands lie.** Every non-zero demand jumps to
`min_forward_duty`, so a commanded 0.12 m/s drives at 0.163 m/s, and the
planner's 0.025 m/s reverse runs at 0.125 m/s — 5× what it asked for. Dead
reckoning therefore predicts speed *through the duty map*, not from the Twist.

**Skid steering on sand turns at 12–33 % of the ideal rate**, varying with the
local slope; 45–49 % on flat ground with no rolling drag, against about 54 %
from a Coulomb-friction calculation for this wheel layout. A 90° turn takes
7–12 s, which is right against the planner's 10 s `turn_timeout`.

**A rover can pivot-stall in a sand hollow.** Where the ground loads two
diagonal wheels, rolling drag cancels nearly all the turning force and the
pivot rate falls to ~1 % of ideal. This is what the reverse-out recovery is
for. Worth testing on the real sand before trusting any in-place turn.

**Rocks shorter than the 0.153 m scan plane are invisible** — `test_sim.py`
states it as a test. The rules allow "varying heights".

**Marker fixes are good to ~7 m** with the ground-constrained solve (0–2 cm
close in, 11 cm median, 30 cm at 7.3 m). Closer than ~1 m the marker leaves
the frame.

### Two physics bugs worth remembering

Both produced plausible-looking but wrong numbers, and both are now guarded by
`test_pivot_rate_is_isotropic_and_near_coulomb_theory`:

1. **No motor inertia.** A stiff speed loop on a bare 0.25 kg wheel chattered
   against the ground and the rover hopped; contact forces swung between 5 and
   31 N against a 59 N weight, and turning ran at a quarter of theory. Adding
   `armature="0.01"` (rotor inertia through the gearbox) fixed it.
2. **Pyramidal friction cone** (MuJoCo's default) approximates a friction
   circle with a square, so grip depended on compass heading — the same pivot
   ran at 7 % or 33 % depending on which way the rover faced. `cone="elliptic"`
   makes it isotropic.

And one measurement bug: yaw differences taken without unwrapping across ±180°
produced a "115 % of ideal" pivot. `unwrapped_turn()` in the tests exists
because of it.

## Results so far

**Diagram layout, seed 1:** both cycles, 366 s, 0 rocks, 0 wall hits, arrival
error ≤ 11 cm. (`media/plot_diagram.png`, `media/zane_mission_diagram.mp4`)

**12 random fields, seeds 0–11** — with the *pre-tilt-prior* localizer:

| | |
|---|---|
| Completed both cycles | 2/12 (seeds 0, 4; ~360 s each) |
| Rocks touched | **0 across all 12 runs** |
| Wall hits | 65, all in two runs whose position estimate had been skewed by a bad fix |
| No first fix | 3 runs — started >6 m from both markers and a full spin found nothing usable |
| False arrivals | 4 runs — "arrived" at the excavation zone while actually short of it |
| Timeouts | 2 runs — slow, meandering routes home |

Obstacle avoidance is solid; **localization is the weak link**, and every
serious failure traces back to a marker fix that was missing or wrong. The
batch has not been re-run since the marker solve was fixed.

## Honest limitations

- **Sand is not granular.** MuJoCo cannot simulate grains at a useful speed.
  Slip, sinkage, drag and a rocking chassis are modelled; ploughing, digging
  in, and sand that gives way under a spinning wheel are not.
- **Motor torque is a guess** (1.5 N·m limit, 0.25 m/s top speed). Measure the
  real top speed with a tape and a stopwatch and pass `--top-speed`.
- **The rolling-resistance coefficient (0.15) is a guess** and it dominates
  how badly the rover turns. Time a 360° spin on the real sand.
- **Rendered markers are easier than printed ones** — no motion blur, no
  glare, no print distortion.
- **The berm X/Y and the starting zone's 2 m height** are assumed pending the
  official numbers.

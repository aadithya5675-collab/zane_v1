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

`arena3d.py` is a new world for the full dig–carry–dump cycle, built from the
prototype's **STEP** (the STEP keeps part names, so the bucket and wheels come
apart; the STL export is one welded soup). The stage-1 world above is
untouched and its tests still pass.

```bash
pip install cascadio fast-simplification                  # STEP loading, tyre decimation
python sim/prepare_rover.py "path/to/Rover Test'27.step"  # once, after CAD changes
python sim/view3d.py                                      # new random arena every launch
python sim/view3d.py --seed 1234                          # a particular arena again
python sim/view3d.py --snapshot out.png                   # render views, no window
python -m pytest sim/test_arena3d.py -q                   # 10 checks
```

Keys in the viewer: arrows drive (forward is the bucket end), End stops,
Insert/Delete curl/tip the bucket, Home = dig pose, PgUp = carry, PgDn = dump.

- **Forward is the bucket end**, and the webcam sits over the bucket on a
  short mast facing the same way (the CAD has no camera part; move it in
  `rover_xml`). The rover drives *into* a heap to fill the bucket.
- **Sand is deformable** (`terrain.py`): a 15.6 mm heightfield that tyres rut,
  the bucket cuts, low chassis parts plough, and that avalanches to a 34°
  angle of repose. Cut sand becomes 20 mm rigid grains in the bucket; grains
  that land merge back into the heightfield. Volume is conserved exactly
  (a test checks it), so berm volume can be measured: `Arena3D.berm_volume()`.
- **Rocks** are procedural boulders, 30–40 cm across and 12–32 cm tall in the
  obstacle zone (some below the LiDAR plane), smaller in the excavation zone.
  Loose sand is heaped across the excavation zone. Craters are not modelled yet.
- **Drive**: each wheel has its own speed loop, both wheels on a side sharing
  one command, like two gearmotors on one ESC channel.

Measured on the prototype bucket:

| | |
|---|---|
| One scoop | **0.75 L, 1.2 kg** of loose sand (the drum is 43.5 mm inner radius, 149 mm wide) |
| Carrying at +63° | holds the whole load, driving |
| Dumping at −115° | releases ~97 % in 1.5 s |
| Lip clearance | the pivot is only 60 mm up and the lip reaches 57 mm from it, so the lip scrapes the sand between about −45° and −60° on the way to dumping |
| Bracket clearance | the bucket's side brackets clear the ground by 35 mm; driving into a heap they plough |

Speed: ~2× real time driving, ~1× with a full bucket. Grains are 20 mm
across because a full bucket of 14 mm grains is ~300 bodies and runs at a
third of real time; the MuJoCo solver is CG, not Newton, for the same reason
(Newton is ~17× slower on a bucketful). Two bugs worth knowing if you touch
the grain code: MuJoCo caches each body's collision bits at compile time
(`body_contype`), so switching a geom's bits alone does nothing; and anything
that raises the sand after the bucket has cut it must be cut again before the
physics step, or the sand crushes the grains out through the drum.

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

# CAD — the rover's geometry, and the v2 rear excavator

The rover is designed in Autodesk Fusion. The master design is **`Rover Test'27`** in the
Fusion project *New Project*; this folder holds what is derived from it: the **v2 branch**
with the excavation and dump mechanism moved to the back, its fabrication files, and the
scripts that built it. The branch is saved in Fusion beside the master as **`Zane v2 -
rear excavator`** (*New Project*; version 1 the mechanism, version 2 with the electronics, both saved 2026-11-05).

| Path | What |
|---|---|
| `zane_v2_rear_excavator/zane_v2_rear_excavator.f3d` | the v2 design as a Fusion archive (Fusion: *Open → Open from my computer*) |
| `zane_v2_rear_excavator/zane_v2_rear_excavator.step` | the whole v2 assembly, for any CAD tool |
| `zane_v2_rear_excavator/stl/` | the printed parts and the bucket, ready to slice |
| `zane_v2_rear_excavator/parts.json` | every body: volume, bounding box, material in the CAD — the mass budget once the weights are in |
| `zane_v2_rear_excavator/images/` | the four mechanism poses and an iso view, rendered from the CAD |
| `fusion/01…10_*.py` | the Fusion API scripts that made the v2 branch, in order (09: electronics and sensors; 10: their clash check) |
| `tools/` | `fusion_mcp.py` (talks to Fusion's local MCP server), `fscript.py` (runs a script in Fusion), `fshot.py` (screenshot), `render_stl.py` (pictures from STL without Fusion) |

![v2 rear iso](zane_v2_rear_excavator/images/rover_v2_rear_iso.png)

## The master, as found (2026-11-05)

`Rover Test'27` (version 2) already carries an excavation mechanism, at the **front**:

* a **lead-screw lift**: a JGA25-370 12 V 300 rpm motor under the deck turns a T8×2 lead
  screw through two printed m1.5 30-tooth spur gears; a printed top housing on the deck
  clamps two 8 mm guide rods and holds the screw in a 608ZZ;
* a printed **carriage yoke** riding the rods on two LM8UU bearings and a T8 brass nut,
  carrying the **60 kg·cm servo** and the **bucket** (a 2.5 mm drum-section shell, 150 mm
  wide inside, radius 43.5 mm, on the servo's axis);
* an as-built slider joint for the lift, **0 to +30 mm**.

Reading it closely turned up three things:

1. **The bucket cannot dig.** At the bottom of the lift the lowest point of the bucket is
   8.6 mm *above* the plane the tyres stand on. On firm sand it would skim, not cut.
2. **Two superseded brackets.** `Body13`/`Body14`, the fixed Z-brackets that held the bucket
   before the lift existed, are still in the design, overlapping the moving carriage.
3. **The lift's guide rods hang 78 mm from a single clamp**, with nothing tying their
   lower ends.

## v2: the same mechanism, at the back, made to dig

Built as a **branch, not an edit**: a new design that holds a *copy* of `Rover Test'27`
(the master was only read, never changed or saved), and every change is a feature in that
copy's timeline. All the parts are the master's own; the only new part is a small printed
plate.

| # | Change | Why |
|---|---|---|
| 1 | Removed `Body13`/`Body14`, the old fixed bucket brackets | the carriage yoke replaced them; they sat in its path |
| 2 | Electronics (Pi with cooler, its standoffs, the USB-camera plate) turned half about the deck centre: now at the **front** | they swap ends with the excavator; the camera plate lands at the front edge, centred, where the real camera is |
| 3 | Lift tower and carriage (with servo and bucket) turned half about the deck centre: now at the **back**, bucket facing rearward | requested; identical parts, no mirrored copies to print. Clears the camera's and LiDAR's view ahead |
| 4 | Deck: the lift's 10 holes cut at the rear (rods Ø8.2, screw Ø12, 4×M3 for the housing, Ø8 + 2×M3 for the motor) | the front holes stay (they sit under the camera plate) |
| 5 | Guide rods 78 → **111 mm**, lead screw 83 → **116 mm** (both extended 33 mm down); lift travel **0…+30 → −25…+30 mm** | lets the bucket reach below the tyres: it can now dig |
| 6 | New printed **rod tie plate** (100×30×8 mm, Ø8 rod bores, 608ZZ seat for the screw's lower end) | ties the rod ends and supports the screw: no more 110 mm cantilevers |
| 7 | Rigid group is now carriage + servo only; the bucket is free to turn | so the bucket can be posed (and jointed) on the servo axis |

### Poses, checked in Fusion

Interference analysis of the whole rover in each pose (`fusion/06_check_poses.py`):
**no clashes** in any of them.

![poses](zane_v2_rear_excavator/images/poses_side.png)

| Pose | Lift | Bucket | Lowest point vs the tyres' contact plane | Notes |
|---|---|---|---|---|
| stowed | 0 | 0° | +8.6 mm | as the master's front version |
| **dig** | −25 mm | −15° / −35° | **−6.4 / −14.6 mm** | the lip cuts into the sand; with the tyres sinking 1–2 cm in M-sand, 15–35 mm deep |
| **carry** | +30 mm | +75° (curled) | **+51.5 mm** | the rules forbid dragging sand ("even a small lift is enough") |
| **dump** | +30 mm | −120° | +52.8 mm (bucket top 142 mm) | sand falls 0.29–0.34 m behind the rover's centre, from 40–140 mm up |

### Numbers behind it

| Quantity | Value | How |
|---|---|---|
| Bucket capacity | ~0.45 L struck, ~0.65 L heaped → **0.7–1.0 kg** of loose M-sand | half-cylinder r 43.5 mm × 150 mm; 1550 kg/m³ (`sim/msand.py`) |
| Servo load carrying a full bucket | ~0.25 N·m, **4 %** of the servo's 5.9 N·m stall | sand centroid ~22 mm off the axis |
| Servo force at the lip while digging | up to ~49 N continuous (half stall) at 60 mm | dry-sand cutting at 15 mm × 150 mm is ~5 N; the rover's own push (3.7 kg × μ 0.5 ≈ 18 N) runs out first |
| Lift load | ~15 N (carriage, servo, bucket, 1 kg of sand) | |
| Lift screw torque | ~0.016 N·m | T8×2 (2 mm lead), η ≈ 0.3 |
| Lift speed | 10 mm/s: the full 55 mm in ~5.5 s | 300 rpm × 1:1 gears × 2 mm |
| Holding | **self-locking** (lead angle 4.5° < friction angle ~11°) | holds a full bucket up with the motor off — no energy spent while driving, which the energy score rewards |

What this says for the competition score (berm volume per minute **per kg** and **per Wh**):
the 60 kg·cm servo is ~10× stronger than this bucket needs. A 20–25 kg·cm servo would do,
and saves roughly 100 g. Not changed — your call once the real weights are in.

### Fabrication

**Print** (PETG; 4 perimeters, 30–40 % gyroid; test-print the 8 mm bores first, they are
nominal 8.0 and meant as a press fit):

| STL | Volume | Note |
|---|---|---|
| `carriage_yoke.stl` | 218 cm³ | unchanged from the master |
| `top_housing_rod_clamp.stl` | 39 cm³ | unchanged |
| `spur_gear_m1.5_30T_screw.stl`, `…_motor.stl` | 11 cm³ each | unchanged |
| `rod_tie_plate_bottom.stl` | 20 cm³ | **new**; 608ZZ seat from the top |
| `bucket_shell.stl`, `bucket_side_plate_a/b.stl` | 68 + 2×9 cm³ | print in PETG, or form the shell from 1.5–2 mm aluminium; a steel strip on the lip helps it wear |

**Buy / cut:** 2 × 8 mm hardened rod **111 mm**; T8×2 (single-start, 2 mm lead) screw
**116 mm** + brass nut; 2 × LM8UU; **2 × 608ZZ** (top housing + the new tie plate);
1 × 8 mm shaft collar; JGA25-370 12 V 300 rpm; the 60 kg·cm servo; M3 screws.

### Not done, and why

* **The bucket's revolute joint** is not in the file: the API refused to create a joint
  in this nested assembly while the branch was not the active document, and the active
  document belonged to someone else working in Fusion at the time. In Fusion: *Assemble →
  As-built Joint*, bucket and servo, *Revolute*, pick the bucket's Ø10 hub — limits ±135°.
* **Saved on request** (2026-11-05) as `Zane v2 - rear excavator`, version 1, in *New
  Project*, next to the master; the `.f3d` here is the same design. The master `Rover
  Test'27` was never saved: it shows as modified only because screenshots toggled part
  visibility while it was being read (everything was switched back on). Close it without
  saving.
* **Version 2 in Fusion** (saved on request, 2026-11-05) adds the electronics and sensors
  (step 9); version 1 is the mechanism alone. The `.f3d` and `.step` here are version 2.
* **Masses**: every body in the master is "Steel" as a placeholder, so no mass from the
  CAD is meaningful yet; `parts.json` has the volumes for when the weights are in.

## Electronics and sensors (step 9, 2026-11-05)

The master only had two labelled pads (*Raspberry Pi with Cooler*, *USB CAM*) and an empty
LiDAR tube. `fusion/09_electronics_and_sensors.py` adds every electronic part, each as its own
component under **`Electronics & sensors`**, built to its datasheet outline. Each part also gets
a material whose density gives it its real mass (or an estimated one), so Fusion's mass
properties are right for these parts. The rest of the rover is still placeholder "Steel".
`fusion/10_check_electronics.py` re-checks every part against the rover in the stow, dig, carry
and dump poses: **no clashes**.

![electronics](zane_v2_rear_excavator/images/electronics_iso.png)
![electronics side](zane_v2_rear_excavator/images/electronics_side.png)

| Part | Where | Mass | Source of the mass |
|---|---|---|---|
| RPLIDAR A1M8 (96.8×70.3×55) | on a new printed adapter plate on the LiDAR tube; scan core on the tube's axis, motor tail to the rear | 170 g | Slamtec datasheet |
| LiDAR adapter plate (**print**, 100×76×3) | tube rim, z 173 | 30 g | PETG, from volume |
| LiDAR USB adapter board | deck, left of the tube | 8 g | estimate |
| Raspberry Pi 5 4 GB + Active Cooler | on the Pi pad, 4 × M2.5×6 brass standoffs, ports to the right (+X) | 64 g + 4 g | estimate (Pi ~46 g, cooler ~18 g) |
| Buck 5 V 5 A | beside the Pi: the shortest 5 V lead (the Pi already reports undervoltage) | 30 g | estimate |
| Webcam, Lenovo FHD (95×31×45 envelope) | on a new printed bracket on the USB CAM pad, front edge, tilted up 10° | 77 g | estimate: weigh it |
| Webcam bracket (**print**, one piece) | base plate, upright, 10° cradle | 18 g | PETG, from volume |
| GY-521 MPU6050 | flat on two M3 nylon standoffs, right of the tube, axes square to the rover | 5 g | estimate |
| Battery 6S 3500 mAh (48×155×46) | **under the deck**, centred between the axles, two straps | 550 g | estimate for a 6S pack: weigh it |
| ESC right (GPIO 12), ESC left (GPIO 13) | under the deck, one on each side (forward is −Y, so the right is −X) | 2 × 50 g | estimate, model to confirm |
| Lift motor driver (*proposed*, MD10C-class) | deck, right of the lift gears | 30 g | estimate |
| Servo BEC 7.4 V 10 A (*proposed*) | deck, left of the lift gears | 25 g | estimate |
| **Total** | | **1.11 kg** | |

Placement decisions:

* **The webcam sits below the LiDAR's scan plane.** In v2 the camera is at the front edge,
  200 mm ahead of the LiDAR. Anything there that crosses the scan plane (z ≈ 206 mm, which is
  219 mm above the tyres) would cut a slice out of the forward scan. The camera's top is at
  z 185, so 21 mm under the plane, and its lens is about 177 mm above the ground. In v1 the
  camera sat *above* the LiDAR, 30 cm ahead of it; the sim still has v1's estimate.
  **Nothing on the rover comes within 5 mm of the scan plane** (checked).
* **The battery and ESCs are under the deck.** This keeps the centre of mass low and the top of
  the deck clear for the LiDAR. The lowest point is the battery strap, 52 mm above the tyre
  contact plane on a hard floor. The lift motor already hangs to 48 mm.
* **The lift driver and servo BEC are proposals.** No code drives the excavator yet, and the
  rover has no such parts. The servo needs its own 6–8.4 V supply because the Pi can't power it.
  Pi 5 hardware PWM on GPIO 18 and 19 is still free for the servo and the lift driver
  (12 and 13 are the ESCs). Both parts sit beside the lift, clear of the carriage in every pose.
* **Not modelled:** wires, connectors, a power switch or fuse. Tell me if the rover has a
  switch or fuse and how big it is, and I'll add it.

Check with calipers and a scale: the webcam's outline and mass, the battery's size and mass
(and confirm it is 6S), the ESC model, and which way the LiDAR's motor tail actually points
on the rover.

### The CAD is not the rover yet

Measured on the rover (2026-10-25) vs. this CAD — the simulator uses the tape measure:

| | Rover (tape) | CAD |
|---|---|---|
| overall length | 51 cm (bucket in front) | 59.5 cm (v1), ~61 cm (v2, bucket behind) |
| across the wheels | 46 cm | 47.5 cm |
| tyre diameter | 125 mm nominal (Robocraze) | 146 mm over the tread (the sim uses 131 mm, from the older STEP) |

Which one is right should be settled with a tape and a scale before the next print.

## Rebuilding the v2 branch

Fusion must be running with *Preferences → General → API → Fusion MCP Server* on
(port 27182). From the repo root on Windows:

```
python cad/tools/fscript.py cad/fusion/01_branch_copy.py
python cad/tools/fscript.py cad/fusion/02_brackets_and_electronics.py
python cad/tools/fscript.py cad/fusion/03_mechanism_to_rear.py
python cad/tools/fscript.py cad/fusion/04_deck_holes_lift_tie_plate.py
python cad/tools/fscript.py cad/fusion/05_free_the_bucket.py
python cad/tools/fscript.py cad/fusion/06_check_poses.py
python cad/tools/fscript.py cad/fusion/07_export.py
python cad/tools/fscript.py cad/fusion/08_pose_meshes.py
python cad/tools/fscript.py cad/fusion/09_electronics_and_sensors.py
python cad/tools/fscript.py cad/fusion/10_check_electronics.py
```

Run `07_export.py` again after step 9 so that the archive, the STEP, `parts.json` (which now
has an `electronics` section with masses and centres of mass) and the two new printed STLs
match the design. Step 9 refuses to run twice; set `REBUILD = True` in it to delete and redo
the group.

Step 1 opens a new design; every later step finds that design by its content
(`fusion/branch.py`) and never acts on whichever document happens to be active. A script
that raises is rolled back whole by Fusion, so a failed step leaves nothing half-done.
Pictures: `python3 cad/tools/render_stl.py out.png mesh.stl:title … --view side|iso|rear-iso`
(needs matplotlib; run it in WSL).

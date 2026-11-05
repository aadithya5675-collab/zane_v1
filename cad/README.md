# CAD — the rover's geometry

The rover is designed in Autodesk Fusion. The master design is **`Rover Test'27`** in the
Fusion project *New Project*. This folder holds the **v2 design**: a copy of the master turned
into the **base rover** (chassis, drive, LiDAR mount and every electronic part), with **no
excavation mechanism** for now.

> **The excavator is out (2026-11-05).** A team-mate is designing a new excavation and dump
> mechanism. Until it arrives, the CAD and the simulation are the base rover. The rear
> excavator designed here earlier is in Fusion versions 1–2 of this document and in git
> history (commits `201a2c0` to `d041c37`, folder `cad/zane_v2_rear_excavator/`). When the new
> mechanism comes, it goes onto this base.

| Path | What |
|---|---|
| `zane_v2_base/zane_v2_base.f3d` | the base rover as a Fusion archive (*Open → Open from my computer*) |
| `zane_v2_base/zane_v2_base.step` | the same, for any CAD tool |
| `zane_v2_base/stl/` | the printed parts: LiDAR adapter plate, webcam bracket |
| `zane_v2_base/parts.json` | every body (volume, box, material) and every electronic part (mass, centre of mass, box) |
| `zane_v2_base/images/` | iso, side and bottom views from Fusion |
| `fusion/*.py` | the Fusion API scripts that make it from the master, in order (below) |
| `tools/` | `fusion_mcp.py` (talks to Fusion's local MCP server), `fscript.py` (runs a script in Fusion), `fshot.py` (screenshot), `render_stl.py` (pictures from STL without Fusion) |

![base rover](zane_v2_base/images/base_rover_iso.png)

## In Fusion

The v2 design was saved as **`Zane v2 - rear excavator`** (*New Project*): version 1 with the
rear excavator, version 2 with the electronics added. On 2026-11-05 the excavator was removed
in the open document (steps 11 and 12 below). **That change is not saved in Fusion yet**:
saving it (version 3) and renaming the document **`Zane v2 - base rover`** waits for the
owner's OK. The `.f3d` and `.step` here are already the base rover.

The master `Rover Test'27` still has its original front lift and bucket; it has never been
changed by these scripts.

## From the master to the base rover

| Step | Change | Why |
|---|---|---|
| 01 | A new design holding a copy of `Rover Test'27` | the master is only read, never changed |
| 02 | Removed `Body13`/`Body14`, the old fixed bucket brackets; turned the electronics pads (Pi, USB camera) half about the deck centre so they sit at the **front** | the camera end is the front |
| 11 | Removed the lead-screw lift (rods, screw, gears, JGA25-370 motor, housing), the carriage (yoke, LM8UU, nut), the 60 kg·cm servo and the bucket, with their joint and rigid group | the excavation mechanism is being redesigned |
| 12 | Filled the master's 10 front lift holes in the deck (rods, screw, housing M3s, motor shaft and M3s) | the deck is a plain 330 × 430 × 3.03 mm plate again; the new mechanism brings its own holes |
| 09 | Every electronic part at its datasheet size, with its mass (below) | the twin's mass and layout |
| 10 | Clash check | **no clashes**; nothing within 5 mm of the LiDAR's scan plane |
| 07 | Export: archive, STEP, printed STLs, `parts.json` | |

![side](zane_v2_base/images/base_rover_side.png)
![bottom](zane_v2_base/images/base_rover_bottom.png)

## Electronics and sensors

Each part is its own component under **`Electronics & sensors`**, built to its datasheet
outline, with a material whose density gives it its real (or estimated) mass, so Fusion's
mass properties are right for these parts. The rest of the rover is still placeholder "Steel".

| Part | Where | Mass | Source of the mass |
|---|---|---|---|
| RPLIDAR A1M8 (96.8×70.3×55) | on a printed adapter plate on the LiDAR tube; scan core on the tube's axis, motor tail to the rear | 170 g | Slamtec datasheet |
| LiDAR adapter plate (**print**, 100×76×3) | tube rim, z 173 | 30 g | PETG, from volume |
| LiDAR USB adapter board | deck, left of the tube | 8 g | estimate |
| Raspberry Pi 5 4 GB + Active Cooler | on the Pi pad, 4 × M2.5×6 brass standoffs, ports to the right (+X) | 64 g + 4 g | estimate (Pi ~46 g, cooler ~18 g) |
| Buck 5 V 5 A | beside the Pi: the shortest 5 V lead (the Pi already reports undervoltage) | 30 g | estimate |
| Webcam, Lenovo FHD (95×31×45 envelope) | on a printed bracket on the USB CAM pad, front edge, tilted up 10° | 77 g | estimate: weigh it |
| Webcam bracket (**print**, one piece) | base plate, upright, 10° cradle | 18 g | PETG, from volume |
| GY-521 MPU6050 | flat on two M3 nylon standoffs, right of the tube, axes square to the rover | 5 g | estimate |
| Battery 6S 3500 mAh (48×155×46) | **under the deck**, centred between the axles, two straps | 550 g | estimate for a 6S pack: weigh it |
| ESC right (GPIO 12), ESC left (GPIO 13) | under the deck, one on each side (forward is −Y, so the right is −X) | 2 × 50 g | estimate, model to confirm |
| **Total** | | **1.06 kg** | |

Placement decisions:

* **The webcam sits below the LiDAR's scan plane.** The camera is at the front edge, 200 mm
  ahead of the LiDAR. Anything there that crosses the scan plane (z ≈ 206 mm, 219 mm above the
  tyres) would cut a slice out of the forward scan. The camera's top is at z 185, 21 mm under
  the plane; its lens is about 177 mm above the ground. On the v1 rover the camera sat
  *above* the LiDAR, 30 cm ahead of it, and the simulation still has it there.
* **The battery and ESCs are under the deck**: a low centre of mass, and the deck top clear
  for the LiDAR. The lowest point is the battery strap, 52 mm above the tyre contact plane on a
  hard floor.
* **Not modelled:** wires, connectors, a power switch or fuse. Tell me if the rover has a
  switch or fuse and how big it is, and I'll add it.

Check with calipers and a scale: the webcam's outline and mass, the battery's size and mass
(and confirm it is 6S), the ESC model, and which way the LiDAR's motor tail points on the
rover.

## The CAD is not the rover yet

Measured on the rover (2026-10-25) vs. this CAD — the simulator uses the tape measure:

| | Rover (tape) | CAD |
|---|---|---|
| overall length | 51 cm (then with the old bucket in front) | 52.6 cm over the tyres |
| across the wheels | 46 cm | 47.5 cm |
| tyre diameter | 125 mm nominal (Robocraze) | 146 mm over the tread (the sim uses 131 mm, from the older STEP) |

Which one is right should be settled with a tape and a scale.

## Rebuilding the base rover

Fusion must be running with *Preferences → General → API → Fusion MCP Server* on
(port 27182). From the repo root on Windows:

```
python cad/tools/fscript.py cad/fusion/01_branch_copy.py
python cad/tools/fscript.py cad/fusion/02_brackets_and_electronics.py
python cad/tools/fscript.py cad/fusion/11_remove_excavator.py
python cad/tools/fscript.py cad/fusion/12_fill_old_lift_holes.py
python cad/tools/fscript.py cad/fusion/09_electronics_and_sensors.py
python cad/tools/fscript.py cad/fusion/10_check_electronics.py
python cad/tools/fscript.py cad/fusion/07_export.py
```

Step 1 opens a new design; every later step finds that design by its content
(`fusion/branch.py`) and never acts on whichever document happens to be active. A script
that raises is rolled back whole by Fusion, so a failed step leaves nothing half-done. Step 9
refuses to run twice (set `REBUILD = True` in it to redo the group); step 12 can be re-run.
Pictures without Fusion: `python3 cad/tools/render_stl.py out.png mesh.stl:title … --view
side|iso|rear-iso` (needs matplotlib; run it in WSL).

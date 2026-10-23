# Unreal renderer for the 3D arena

The physics stays in Python (`arena3d.py`: MuJoCo, the M-sand bed, the
particles, the electrics). Unreal Engine 5.8 only draws it, photoreal:
Lumen lighting under a sky and sun, soft shadows, the sand's albedo
with the zone paint, tyre ruts that darken, grains in the bucket.

```bash
python sim/unreal/build.py     # once: compile the C++ module, make the materials
python sim/view_unreal.py      # a new random arena, drawn in Unreal
```

**Needs:** Unreal Engine 5.8 from the Epic Games Launcher, and Visual Studio
2026 with MSVC v145 (UE 5.8 prefers MSVC 14.50; VS 2022's v143 is too old)
plus the **.NET Framework 4.8.1 SDK** component, without which the editor
build refuses to start (run from an elevated prompt):

```bash
"C:\Program Files (x86)\Microsoft Visual Studio\Installer\setup.exe" modify --installPath "C:\Program Files\Microsoft Visual Studio\18\Community" --add Microsoft.Net.Component.4.8.1.SDK --passive
```

The first launch compiles shaders (about 3 minutes here); later launches
take seconds, and an arena loads in 2 s. On the laptop (RTX 4060 8 GB) it
runs at 100-117 fps at 1600x900 with Lumen hardware ray tracing. Close
memory-hungry apps first: the editor wants several GB free.

`build.py --package` makes a standalone `ZaneArena.exe` that teammates can
run without the engine installed; `view_unreal.py` prefers it when it exists.

The sand is drawn as the M-sand it is: close up, the bed shows the grains
themselves -- a 20 cm tile of them sized from the Zone II grading (all under
4.75 mm) and coloured from the rock's minerals (`unreal_link.grain_mosaic`)
-- and each loose-sand parcel is drawn as a clump of real-sized grains, not
as one 8 mm chip (`grain_clumps`).

![M-sand](../media/unreal_msand.jpg)
![arena](../media/unreal_arena_tour.jpg)
![dig](../media/unreal_dig_cycle.jpg)

## Driving (in the Unreal window) -- GTA-style, keys held

| | |
|---|---|
| W / S | throttle; S brakes while rolling, then reverses |
| A / D | steer: skid steering, so standing still it pivots |
| Shift / Space | precision (half throttle) / handbrake |
| R / F, 1 2 3 | curl / tip the bucket while held; dig / carry / dump |
| mouse, wheel | look around (the camera swings back behind once you drive), zoom |
| V, C, F4 | cycle chase / far chase / webcam / overview, look behind, free fly |
| Esc, N, H, F1, F10 | pause, new arena, detail panel, controls card, quit |

The keys drive the rover the way a transmitter would (`driver.py`): the
throttle takes half a second to squeeze and springs back when let go, and
each side's demand goes through the rover's own calibrated duty map
(forward 7.8-8.2 %, reverse 7.2-6.8 %), so full W is the real rover's top
speed on M-sand (~1.1 m/s). Measured: letting go stops it in 0.3 s over
18 cm (the ESC's drag brake plus the sand); W+A carves a ~1.5 m radius at
0.3 m/s; A standing still pivots at ~59 deg/s. The gauge cluster shows each
side's demand and PWM, bucket, payload and battery. `--demo` plays a
scripted dig cycle through the same driver (touch a key to take over).

## How the two talk (`sim/unreal_link.py`)

* **Scene folder** (`sim/unreal/Scene/`, rewritten per arena): every visible
  MuJoCo geom as a `.zmesh` (already in Unreal's frame: cm, y mirrored),
  its material, the sand albedo, the grain shapes and each grain's colour,
  and `scene.json`.
* **Shared memory** `ZaneArenaLink`, rewritten 60 times a second under a
  seqlock: the moving bodies' poses, the sand heights and tint, the live
  particles, the webcam pose, the status panel. Unreal writes key presses
  back into it.

`test_unreal_link.py` checks that every part lands where MuJoCo has it once
composed the way the C++ does it (to 0.2 mm), and that faces keep their
outward winding through the mirror.

## Layout

| | |
|---|---|
| `build.py` | compile + materials (+ package) |
| `ZaneArena/Source/ZaneArena/ArenaDirector.*` | loads the scene, moves bodies, re-tiles the sand where it changed, places grains; sky, sun, exposure |
| `ZaneArena/Source/ZaneArena/ZaneLink.*` | the shared-memory reader; offsets mirror `FIELDS` in `unreal_link.py` |
| `ZaneArena/Source/ZaneArena/ZaneAssets.*` | `.zmesh` → runtime static mesh, image → texture with mips |
| `ZaneArena/Source/ZaneArena/ZanePlayerController.*`, `ZaneHUD.*` | cameras, keys, the panel |
| `ZaneArena/Scripts/setup_content.py` | the four materials (lit, glass, sand, grain), rebuilt by `build.py` |

`Content/`, `Binaries/` and `Scene/` are generated and not committed.

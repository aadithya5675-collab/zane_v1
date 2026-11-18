# Camera hazard detection — rocks and craters from the webcam

*Plan, 2026-11-05. The operator: "use camera to detect obstacles and craters, instead of
completely relying on lidar … create smth to solve this in simulation, then we could
implement it in real rover."*

## Why

On the 2026 arena scoreboard (5 random arenas, `sim/gazebo/tools/arena_batch.sh`) the rover
reaches the excavation zone in 2 of 5. Every failure is a **crater**: the RPLIDAR scans a flat
plane ~15 cm up and cannot see a hole, so the rover drives in (−20) and stalls. Rocks lower
than the scan plane (the generator draws 15–40 cm) are invisible to it too. The webcam
already looks ahead; it can see both.

## What others did (search, 2026-11-05)

| Source | Takeaway for us |
|---|---|
| [CMU MRSD crater pipeline](https://www.contrib.andrew.cmu.edu/~boxiangf/mrsd/TeamI_dameria_ILR07.pdf) | a custom-trained YOLO on a live camera feed, detections placed in 3D (they had a depth camera) |
| [NASA NTRS: YOLO for crater recognition](https://ntrs.nasa.gov/citations/20240015360), YOLO-SCNet (YOLOv11, small lunar craters) | the YOLO family detects craters well and runs on modest hardware |
| [Lunabotics team notes](https://hackmd.io/@lunabotics-software/ryb7NJoIt) | image detections → occupancy grid, the same integration we need |
| [Duckietown: obstacle detection by inverse perspective mapping](https://duckietown.com/visual-obstacle-detection-using-inverse-perspective-mapping/) ([arXiv 1809.01268](https://arxiv.org/abs/1809.01268)) | monocular camera on a Raspberry Pi; pixels on the ground plane map to metres from the camera's height and tilt; **calibration is essential**, lighting and blur hurt |
| [Robust ground-plane detection, monocular](https://ir.lib.nycu.edu.tw/handle/11536/21828) | ground segmentation + inverse perspective → an occupancy grid for avoidance |
| [GAP (Gazebo domain randomisation)](https://github.com/joao-borrego/gap), [GazeboDomainRandom](https://github.com/Near32/GazeboDomainRandom), [sim-to-real YOLOv11](https://arxiv.org/pdf/2509.15045v1) | train on synthetic images with randomised light and textures, auto-labelled, then fine-tune on real photos |

Nobody had the whole thing for a sand arena; the pieces are standard.

## The design

```
webcam frame ──► detector ──► boxes (rock, crater) ──► ground projection ──► hazard points
                                                        (camera height/tilt)   (metres, body frame)
                                                                                   │
LiDAR scan ──────────────────────────────────────────────────────► points ◄── hazard memory
                                                                     │         (gyro + dead reckoning)
                                                                     ▼
                                                      marker_seek: lanes, turns, sidesteps
```

1. **Detector** — YOLO-nano (YOLO11n), two classes: `rock`, `crater`; 320×320 input
   (aim: ≥ 8 frames/s on the Pi 5 via NCNN; to be measured). Trained on synthetic images from
   the Gazebo arena, auto-labelled (the arena knows where every rock and crater is), with the
   light, sun angle, sand and rock textures, camera height/tilt and blur randomised; then
   fine-tuned on photos of the real sand.
2. **Ground projection** (`camera_ground.py`, pure Python): where a box's bottom edge meets
   the sand, a pixel's ray is cut with the ground plane using the camera's height and tilt —
   metres ahead and to the side. A crater becomes a ring of points round its outline, a rock
   its front face.
3. **Hazard memory** (`hazard_memory.py`, pure Python): the camera sees only what is in
   front, and nothing within ~0.7 m of the rover (below the frame), so hazards are kept in the
   gyro frame with the seek's own dead-reckoned position, and every cycle the ones near the
   rover are handed to the planner **as if the LiDAR had seen them**. Old or unconfirmed ones
   fade.
4. **The seek is unchanged**: it plans around points, whichever sensor made them. Switch:
   `seek_camera_hazards` (off until proven).

**A rule to settle.** The operator's seek rule says the camera gives the marker's
*direction, never its distance*. Placing hazards on the ground *is* a distance from the
camera — from geometry (height and tilt), not from apparent size. The marker rule stays as it
is; hazards need the camera's height and tilt measured (Phase 2b already lists them).

## It has to fit the Raspberry Pi 5 (4 GB)

The operator: "the main thing here is our raspberry pi should suit". The Pi already runs the
navigator, the LiDAR driver, the IMU, the motor driver (pinned to core 3) and ArUco detection
at 15 Hz. The hazard detector gets a budget, not the best model money can buy:

| | Budget | Why it is enough |
|---|---|---|
| model | YOLO11n, INT8, NCNN export (~6 MB) | the smallest of the family; NCNN is Ultralytics' recommended Pi runtime |
| input | 320 px (the 1280×720 frame scaled down) | a 40 cm crater 2.5 m ahead is still ~25 px wide at 320 |
| rate | **3 detections per second**, one core | at 0.13 m/s the rover moves 4 cm between detections; the hazard memory carries the rest |
| camera | the frames `marker_node` already grabs, no second stream | a USB webcam cannot be opened twice; the detector runs inside `marker_node` |
| memory, projection, fusion | microseconds a cycle | pure Python geometry on a few hundred points |

Published YOLO11n timings on a Pi 5 are 130–170 ms per frame at 640 px
([Ultralytics Raspberry Pi guide](https://docs.ultralytics.com/vi/guides/raspberry-pi);
[Arm, INT8 ExecuTorch](https://huggingface.co/Arm/yolo11n-int8-xnnpack-executorch-raspberrypi5));
320 px is a quarter of the pixels. **Measured on our Pi before it is relied on** (stage 5), with
ArUco running alongside. If it does not fit, the fallback is a classical detector (shading and
texture of the sand, no network).

## How it gets proven, in order

| Stage | What | Pass |
|---|---|---|
| 1 | **Oracle**: the sim hands the seek the hazards a perfect detector *in the camera's field of view* would see (with position noise) — no training yet | do camera-placed hazards fix the crater failures? Scoreboard 2/5 → 5/5, 0 crater crossings |
| 2 | **Dataset**: a generator drives the camera round random arenas, saves frames + YOLO labels | ≥ 5 000 images, labels checked by eye on a sample |
| 3 | **Detector**: YOLO11n trained on it (the laptop's RTX 4060) | held-out arenas: crater recall ≥ 0.9 within 2.5 m |
| 4 | **Closed loop**: the trained detector replaces the oracle in the sim | scoreboard as stage 1 |
| 5 | **Real**: photos on the real sand → fine-tune; camera height/tilt measured; speed on the Pi 5 | floor and sand tests, as CHANGES.md's checklist |

Stage 1 decides whether the whole idea is worth it before any training: if perfect camera
hazards do not get the rover through, a detector will not either.

## Status (2026-11-06, overnight)

| Stage | Result |
|---|---|
| 1 oracle | 4/5 arenas, then 5/5 once Gazebo's ground was a plane |
| 2 dataset | `sim/gazebo/tools/gen_dataset.py`: 2 100 images, 30 random arenas under random light + the floor course, labels from the world as built, hidden objects left out |
| 3 detector | YOLO11n, 320 px, 80 epochs on the RTX 4060 (Windows; PyTorch's CUDA crashed in WSL): mAP50 0.94 on held-out arenas; `sim/gazebo/tools/train_hazards.py`; `src/rover_obstacle_avoidance/models/hazards_yolo11n_320.onnx` |
| 4 closed loop | the detector in marker_node, unseen arenas: **5/5, 1500/1500, 0 contacts, 0 crater crossings**; floor course arrives |
| 5 real | `docs/MORNING_TEST.md` |

Decisions taken on the way:

* **ONNX Runtime, not OpenCV, on the Pi.** Ubuntu's OpenCV 4.6 cannot import YOLO11's attention
  block nor YOLOv8's head (tested, opsets 11–17, simplified or not). `HazardDetector` tries
  OpenCV first and falls back; the Pi needs `pip3 install --user --break-system-packages
  onnxruntime` (it keeps the system numpy 1.26).
* **The LiDAR gate.** Camera copies of what the LiDAR already sees closed the floor course's
  3.5 cm gaps; they are dropped (`seek_hazard_lidar_gate` 0.15 m). Craters always count.
* **The camera's height and tilt are measured, not assumed**: `tools/camera_ground_calibrate.py`
  (a flat marker, the height from a tape; ~0.3° in tests).

## On the real rover (2026-11-06, lab block course)

* **The simulation-trained detector does not transfer.** On the real webcam it missed every
  paver block and called bare concrete a "rock" (0.00 mAP50 on real frames). The rover has
  driven with `camera_hazards:=false` (LiDAR only) ever since.
* **Camera mount**, measured from the LiDAR (returns on paver blocks projected into a
  standing-still frame, height/tilt/turn fitted): first 10.6 cm / 9.5° down / 6.4° left, then it
  was found to move between runs; **fixed rigidly: 13.4 cm up, 11° down, 1° right** (every block
  within 9 px, unchanged after a drive). `rover_params.yaml` and the twin carry it.
* **Real training data**: `marker_node frame_dump` saves frames + scans while driving;
  `tools/label_pairs.py` boxes the blocks from the LiDAR (alone, concrete-coloured, <= 1.8 m, the
  frame beyond 2 m greyed out, the rover still for >= 1 s since the webcam lags the scan).
  Saved outside the repo: `C:\Users\Aadithya\zane_ml\real_data\2026-11-06` (README there).
* **Retrained** on drives 1 + 4 (~93 frames, a handful of blocks): 0.99 mAP50 on held-out frames
  of the same drive, but boxes in only 1-6 of 25 unseen frames: **overfit, not deployed**.
  Next: more drives with the blocks rearranged each time (layout 1 recorded), then test on a
  layout held out from training.
* `hazard_classes: [rock, obstacle]` (no craters for now); `hazard_max_range` 1.5 m.

## Software night, 2026-11-18/19

* **Greying the far frame was a mistake.** A model trained and tested on greyed frames scored
  0.99, but 0.30-0.46 mAP50 on the raw frames the rover sees. `tools/label_pairs.py` now labels
  raw frames out to 3.5 m (`--mask-beyond 0` default).
* **Synthetic lab images** (`sim/gazebo/tools/gen_lab_dataset.py`): 30 random layouts of
  dog-bone pavers (standing, lying, pairs) on stained concrete with tape and clutter, random
  light, the webcam at a random mount (10-16 cm, 0-13° down, ±7°); 1800 images.
* **The model now in `models/`** (synthetic lab + raw real drives 1 and 4 + no-object frames):

  | test | before (real only) | now |
  |---|---|---|
  | layout 1, raw frames, unseen layout | 0.20 mAP50 | **0.58** (P 0.69, R 0.55) |
  | drive 3, camera at another tilt: frames with a block found | 10 / 25 | **24 / 25** |

  On unseen layout-2 frames: boxes on blocks, none on floor, tape, bucket, fan or people;
  very close or blurred blocks still missed. 19 ms a frame on the laptop CPU.
* **`camera_hazards` now defaults to false** in `seek.launch.py` / `rover_navigation.launch.py`
  until the camera has steered on the real rover; `camera_hazards:=true` to try it.
* `tools/fit_camera_pose.py`: the camera's height/tilt/turn from block feet (lens distortion
  fitted negligible, k1 +0.04).
* **416 px input** (`hazard_size: 416`, `models/hazards_yolo11n_416.onnx`; the same weights as
  the 320 export): raw layout 1 precision 0.93 / recall 0.56 / mAP50 0.64 vs 0.69 / 0.55 / 0.58
  at 320 -- far fewer ghost boxes. ~1.7x the work; on the Pi to be measured (`/target/status`),
  `hazard_size: 320` if it cannot keep up. Training at 416 was not better.
* **Simulated arena with the new detector** (5 seeds, camera on, craters not passed on):
  5/5 reach the excavation zone, 0 rock contacts, 1440/1500 -- the 3 crater crossings are the
  "obstacles only" choice (LiDAR-only had the same 3). At 416: 2/2 seeds, 0 contacts.

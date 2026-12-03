# Arena vision model (camera only, 2026 rules)

One YOLO11n detector, four classes: **0 rock, 1 crater, 2 obstacle** (the
column, blocks), **3 heap** (heaped / excavated sand, a dumped pile, a built
berm). Flat sand is background. Model: **`src/rover_obstacle_avoidance/models/arena_v7_640x384.onnx`** (`hazard_size: 640`)
(10.5 MB, same input and output layout as the deployed `hazards_yolo11n_416x256.onnx`,
plus one class). Not wired into the rover yet.

Versions kept in `models/` for comparison: v1 `arena_yolo11n` (synthetic + public), v2
(+ public rocks, 3x MuJoCo heaps), v3 (**real images only**: Gazebo and MuJoCo renders
removed, real heap photos added), v4 (v3 + two ground-level crater sets), **v6** (v4 +
five ground-level obstacle sets, fine-tuned from v4), **v7** (v6 fine-tuned at 640 px, run at
640 x 384 on the Pi).

**Role on the rover (first run, one camera, no LiDAR):** see an obstacle, rock or crater
in the path and steer round it. v6 adds general obstacles (cones, drums, blocks, kerbs,
other robots) to v4's craters; craters are unchanged.

### On the rover (`rover_params.yaml`, 2026-12-03)
- `hazard_model: arena_v7_640x384.onnx` with `hazard_size: 640` (a bare file name is read
  from the package's `models/`). Fallback: `arena_v6_416x256.onnx` with `hazard_size: 416`.
- `hazard_classes: [rock, crater, obstacle]`. Heap comes out as class `'3'` and is ignored.
- `hazard_conf` 0.4 and `seek_hazard_confirm` 2 stay.

## Why heap is a 4th detection class
- **One forward pass**, no extra Pi time (measured below: same speed as the 3-class model).
- Boxes feed straight into the existing `camera_ground` foot-of-box → ground-point pipeline,
  so a heap becomes a remembered area like a rock, without new plumbing.
- The heap sources are box-labelled; a seg head would need masks that do not exist
  yet, and costs ~20-30% more time on the Pi.
- A per-patch classifier needs a second model and a second pass.
- Limit: a box over-covers an elongated windrow. If the planner needs the heap's
  outline, YOLO11n-seg is the upgrade; labels would then need polygons.

## Datasets (v6)

All real photos, except the lunar renders (Kaggle, not ours; neither Gazebo nor MuJoCo).

| source | what | licence | used as | train / val / test |
|---|---|---|---|---|
| real_lab | real webcam, lab block course (`dataset_real1`, ours) | ours | obstacle | 1063 / 118 / 18 |
| [Lunabotics Computer Vision](https://universe.roboflow.com/carlos-ssyrh/lunabotics-computer-vision-vjhkj) | ground-level sand craters and rocks | CC BY 4.0 | Rock→rock, crater→crater | 481 / 53 / 48 |
| [Craters (lunar, ground level)](https://universe.roboflow.com/muhammad-hussnain-jyzx1/craters-rlxrd) | Chang'e / Apollo surface photos | CC BY 4.0 | crater, rock; 46 frames shared with change_rover left out | 995 / 104 / 71 |
| [Crater detection (sand)](https://universe.roboflow.com/adi-6q0yr/crater-detection-egcg1) | craters dug in sand, competition-style | CC BY 4.0 | Crater→crater; images with the orange cylinder left out | 72 / 4 / 8 |
| [Earth (Chang'e rover)](https://universe.roboflow.com/spaceworkspace/earth-boq7a) | Yutu rover camera | CC BY 4.0 | crater, rock; artifact, rocky region, slope dropped | 305 / 33 / 30 |
| [Piled Materials](https://universe.roboflow.com/dataset-piled-materials/piled-materials) | ground-level sand and gravel piles | CC BY 4.0 | Rock (gravel pile), Sand→heap | 888 / 98 / 109 |
| [Materials (M-Sand, Jalli)](https://universe.roboflow.com/hatsih/materials-vtwnz) | M-sand and crushed-stone piles, close | CC BY 4.0 | heap | 310 / 34 / 29 |
| [Gravel (Brokk40)](https://universe.roboflow.com/brokk40-project/gravel-bkqot) | low gravel piles on a lab floor, robot-arm view | CC BY 4.0 | Gravel→heap; Marker dropped | 1013 / 112 / 99 |
| [Pile detection](https://universe.roboflow.com/yolodatagen/pile-detection) | quarry gravel piles from a wheel-loader cab | CC BY 4.0 | pile of gravel→heap; anchor dropped | 45 / 4 / 0 (consecutive video frames: train only) |
| [heap-detection](https://universe.roboflow.com/jeevanathan/heap-detection) | material piles | CC BY 4.0 | Asphalt, Gravel, Sand, Temporary Soil→heap; images with Hay dropped | 274 / 29 / 12 |
| [Mars rocks detection](https://universe.roboflow.com/ritesh-laf7m/mars-rocks-detection) (v4) | Mars rover-eye rocks on sand; only the larger rocks are boxed | CC BY 4.0 | rock | 204 / 27 / 45 |
| [AI4MARS-Selected](https://universe.roboflow.com/mars-rover-uwcnv/ai4mars-selected-6dhbj) | Curiosity navcam, greyscale | Public Domain | Rock→rock; 'Sand' patch boxes dropped | 83 / 9 / 10 |
| [Artificial Lunar Landscape (Kaggle)](https://www.kaggle.com/datasets/romainpessia/artificial-lunar-rocky-landscape-dataset) | ground-level lunar renders (`sim/vision/convert_lunar.py`: 3000 of 9766, flagged frames out, boxes from the authors' clean masks) | **CC BY-NC-SA 4.0** | rock | 2430 / 270 / 300 |
| [Obstacle (OriginCar)](https://universe.roboflow.com/origincar/obstacle-eoxoy) | traffic cones on a floor mat, robot camera | CC BY 4.0 | obstacle | 525 / 58 / 65 |
| [Obstacle (barrels)](https://universe.roboflow.com/yahias-workspace-w1i3v/obstacle-hnb4o) | road drums and barrels, low camera | CC BY 4.0 | obstacle | 167 / 18 / 21 |
| [Obstacle detection (UCSD)](https://universe.roboflow.com/ucsd-dsc190/obstacle-detection-j5gdo) | other robot cars, floor-level camera | CC BY 4.0 | obstacle | 407 / 45 / 22 |
| [Concrete block detection](https://universe.roboflow.com/car-vghth/concrete-block-detection-xk2dr) | kerbs and concrete blocks, low camera | CC BY 4.0 | concrete block→obstacle; grass dropped | 744 / 82 / 35 |
| [Rover (competition floor set)](https://universe.roboflow.com/abhishek-amlid/rover-kvctr) | cubes, cylinders, test tubes on a floor | CC BY 4.0 | cube, cylinder, testtube→obstacle; images with 'Crater' (road potholes) dropped | 1677 / 195 / 92 |
| [Regional sand (Kaggle)](https://www.kaggle.com/datasets/shuaebnixon/tregional-construction-sand-image-dataset) | close-up sand texture | **CC BY-NC 4.0** | background (no boxes) | 480 / 60 / 60 |

12,860 training images (v6, oversampled copies included). Each source is split with its own seed (`merge.py`), so adding or
removing a source does not reshuffle the others.

**Removed in v3** (generators kept, no longer merged): synth_gazebo (Gazebo arenas,
`sim/gazebo/tools/gen_dataset.py`) and synth_heaps (MuJoCo arenas, `sim/vision/gen_heaps.py`).

Looked at and **not used** (`sim/vision/download.py` fetches the ones it lists):
- Orbital crater sets (wrong viewpoint): crater-and-boulder (projects-cvr, tejas), craters-clxwc,
  craters-eqlql (JPL), craters-tyshx, crater-detection_v8, craters-plz3b, craters-detector,
  crater-ktbce, craters-who0w, Mars/Lunar Crater, ISRO craters-boulders.
- Holes and pits: hole-asvqj (sinkholes, mines, manholes), pit-detection (asphalt potholes),
  pits-3 (orbital and ground mixed), saudi_improvement_eye (street potholes).
- Heaps: stockpile-detection and stockpile-m09ek (aerial), soil-3 and soil-5 (Shutterstock
  previews, likely the same pool as heap-detection: leakage risk), m-sand (AI-generated and
  duplicates), aggregate sets (texture close-ups, truck beds), gravel-eapsy (roads),
  pile-suut8 (drawings), heap-vs-non-heap (jewellery).
- Rocks: cobble-boulder-detection (greyscale, off-domain), rock-fhwws (gravel fields as one box),
  the lunar set's own `bounding_boxes.csv` (misses foreground rocks).
- Kaggle had no heap or ground-level crater sets.
- Obstacles (v6): robot-car-obstacle-detection-shg2o (shop shelves), obstacle-9qezo (sewer
  pipes), block-block-block (top-down on a table), robot-ok48l (overhead camera),
  obstacle-detection-bbmug (stock photos of trees, people, trucks), pillar (adli: few labels).

CC BY means credit is owed: keep this table with the model.

## Results (held-out test split per source, mAP50)

v3 and v4 scored on the same v4 splits; no test image was trained on by either.

| source | images | v3 | **v4** |
|---|---|---|---|
| sand_craters | 8 | crater 0.39 | **crater 0.97** |
| lunar_craters | 71 | rock 0.18, crater 0.26 | **rock 0.43, crater 0.59** |
| change_rover | 30 | rock 0.57, crater 0.46 | **rock 0.64, crater 0.62** |
| lunabotics | 48 | rock 0.87, crater 0.93 | **rock 0.90, crater 0.94** |
| piled_materials | 109 | heap 0.95 | **heap 0.96** |
| msand_jalli | 29 | heap 0.98 | **heap 0.99** |
| lab_gravel | 99 | heap 0.99 | **heap 0.99** |
| heaps_public | 12 | heap 0.92 | **heap 0.94** |
| real_lab | 18 | obstacle 0.99 | **obstacle 0.99** |
| lunar_render | 300 | rock 0.79 | rock 0.78 |
| mars_rocks | 45 | rock 0.64 | rock 0.62 |
| ai4mars | 10 | rock 0.37 | rock 0.41 |
| sand_bg (no objects) | 60 | false alarms 1/60 | **0/60** (conf 0.25) |

v2 (synthetic heaps) against v3 (real heaps) on the v3 splits: heap 0.79→0.95 on
piled_materials, 0.46→0.98 on msand_jalli, 0.09→0.99 on lab_gravel, and v2 called
49 heaps "crater" at conf 0.4 where v3 called none.

### Craters at the rover's threshold

`evaluate.py` also counts craters found at `hazard_conf` 0.4 (the rover's setting): a
crater counts as found if a crater box overlaps it by IoU >= 0.3.

| source | craters | v4 found | recall | false craters |
|---|---|---|---|---|
| sand_craters | 58 | 53 | **0.91** | 0 |
| lunabotics | 42 | 37 | **0.88** | 3 |
| lunar_craters | 164 | 89 | 0.54 | 22 |
| change_rover | 12 | 4 | 0.33 | 2 |
| non-crater test sets (heaps, sand, lab, rocks) | 0 | - | - | **0** |

The two sand sets, the nearest thing to the arena, find about 9 in 10 craters per
frame. The lunar photos are harder (many small, far, low-contrast craters). With the
rover's 2-frame confirmation, a crater found in 9 of 10 frames is missed for a whole
approach only rarely, but that is an estimate from single frames, not a drive.

Lowering the crater threshold buys little on the sand sets (0.3: sand 55/58, lunabotics
38/42) and doubles false craters (27 → 54 over all sets, nearly all on lunar photos).
**Keep 0.4.**

v4: 100 epochs, 416 px, RTX 4060, ~60 min (run cut at epoch 82 and resumed with
`train.py --resume`).

### v6: obstacles added

Fine-tuned from v4 best.pt, 60 epochs, ~68 min. Scored on the v6 splits next to v4.

| source | v4 | **v6** (mAP50) |
|---|---|---|
| cones | obstacle 0.00 | **0.99** |
| barrels | obstacle 0.28 | **0.99** |
| robot_cars | obstacle 0.00 | **0.99** |
| concrete_blocks | obstacle 0.00 | **0.94** |
| rover_blocks | obstacle 0.00 | **0.97** |
| real_lab | obstacle 0.99 | 0.99 |
| sand_craters / lunabotics | crater 0.97 / 0.94 | 0.98 / 0.93 |
| heaps, rocks, sand_bg | | unchanged (within ±0.03; 0/60 false alarms) |

At the rover threshold (conf 0.4, IoU >= 0.3):

| | v4 found / false | **v6 found / false** |
|---|---|---|
| obstacles, 5 new sets (440) | 3 / 1 | **420 / 14** |
| obstacles, real_lab (17) | 17 / 0 | 17 / 0 |
| craters, arena-like (100) | 90 / 3 | **91 / 3** |
| craters, lunar_craters (164) | 89 / 22 | 88 / 27 |
| false craters on the cube/cylinder floor set | 12 | **0** |

v4 knew only the lab's own blocks; v6 finds about 95% of obstacles of every new kind
with crater recall unchanged. Same network, so the same Pi time. **v6 replaces v4.**

### v7: trained and run at 640 px (measured through the rover's own `HazardDetector`)

`sim/vision/pi_bench.py`: the rover's code path (letterbox to the 16:9 input, OpenCV dnn,
decode) on 539 held-out images from 11 test sets, conf 0.4, IoU >= 0.3. "Near" = at least
16 px across in the network input (smaller is well past `hazard_max_range` 1.5 m).

| model @ input | Pi 5, 2 threads | obstacles found | false obstacles | craters, sand-like (100) | false craters (all) |
|---|---|---|---|---|---|
| v6 @ 416 x 256 | **62 ms** (measured) | 397 / 457 (near 255 / 267) | 8 | 88 | 19 |
| v6 @ 640 x 384 (trained at 416) | 157 ms (measured) | 417 / 457 (near 321 / 340) | 16 | 90 | 27 |
| v7 @ 512 x 288 | 88 ms (v6 at 512, measured) | 394 / 457 | 6 | 80 | 16 |
| **v7 @ 640 x 384** | **157 ms** (same network and input as v6 @ 640) | **423 / 457 (near 328 / 340)** | **7** | 87 | 32 |

v7 at 640 finds the most obstacles with the fewest false ones; craters on the sand-like
sets are level with v6 (87-90 of 100 is within noise on 100). Its extra false craters
are on the lunar photos (sand-like sets: 3). Conf 0.3 adds 7 obstacles (430) for 9 more
false craters, so 0.4 stays. The PC and the Pi give the same finds for the same model
(v6 @ 416: craters 174 vs 175, obstacles 397 vs 397). Of the 34 obstacles v7 misses, most
are tiny far objects (median ~7 px) or objects held in a hand. 157 ms is ~6 Hz, double the
3 Hz `hazard_rate`. Training: 6 epochs at batch 32 (stopped: GPU out of memory), then 24
at batch 24 from that checkpoint (`train.py --imgsz 640 --batch 24`), ~50 min.

**Pi power:** under a 4-thread load the Pi 5's 5 V rail sagged to 4.63 V and it flagged
under-voltage and throttling (`vcgencmd get_throttled` 0x50005); it dropped off the network
twice that afternoon. Keep `hazard_threads: 2` and give it a supply that holds 5 V at 5 A.

### Tried after v4, not adopted

Same splits, craters at conf 0.4. "Arena-like" = sand_craters + lunabotics (100 craters).

| model | change | arena-like found / false | lunar_craters found / false | Pi estimate |
|---|---|---|---|---|
| **v4** | YOLO11n, 100 epochs | **90 / 3** | 89 / 22 | **55-57 ms (~18 Hz)** |
| v5n | YOLO11n, 150 epochs, sand_craters x4 and lunabotics x2 in train | 92 / 4 | 95 / 27 | 57 ms |
| v5s | YOLO11s (2.7x compute), 120 epochs, same data as v5n | 94 / 5 | 104 / 54 | 151 ms (6.6 Hz) |

Two to four craters out of 100 is within noise, and v5s doubles the false craters on
the lunar photos for 2.7x the Pi time. Longer training and a bigger network do not move
the arena-like numbers: the model is limited by data, not by size or epochs. **v4 stays.**
The next real gain is the arena footage below. `merge.py` keeps the oversampling
(`REPEAT`): it is neutral on the public sets and gives the arena's own frames 3x weight
once they exist. The v5 runs are in `zane_ml/runs/arena_v5n` and `arena_v5s`.

## Pi 5 timing
`sim/vision/evaluate.py` times the new ONNX next to the deployed one with OpenCV dnn
(4 threads) on the dev PC; v4 and the deployed model are the same network size
(29.2 vs 29.1 ms on a busy PC, 16.0 vs 16.4 ms on an idle one). The deployed model takes
57 ms on the Pi 5, so v4 is **~57 ms, about 17-18 Hz** for inference alone, well over the
3 Hz target. **No Hailo HAT needed.** Not yet timed on the Pi itself: run
`evaluate.py`'s `cpu_ms` there to confirm.

## Adding real frames (the recreated arena)
1. Film with the rover's webcam on the rover (same height and tilt). Mix lighting,
   both zones, heaps close and far, every boulder, and **drive up to every crater**
   from several directions: that footage is the crater test that counts.
2. `python sim/vision/prelabel.py <video.mp4> <recording>` (no underscores in the name):
   frames at 2 fps into `datasets/real_arena_<recording>/`, pre-labelled by this model.
3. Correct the boxes in any YOLO-txt labeller. Simplest: `pip install labelImg`, open
   the images folder, set the save dir to `labels/`, YOLO format, classes in this
   order: rock, crater, obstacle, heap. Or upload images + txt to a Roboflow project.
   Draw a box per crater, heap or berm; leave flat sand unboxed.
4. `python sim/vision/merge.py` (picks up every `real_arena*` folder and holds out whole
   recordings as `test_real_arena_<name>`), then
   `python sim/vision/train.py --init C:/Users/Aadithya/zane_ml/runs/arena_v6/weights/best.pt --epochs 30 --name arena_ft`
   (about 10 min), then `evaluate.py` on the result: its crater table gives recall at
   the rover threshold per recording.

## Honest limits
- **No real arena frames yet.** "Completely reliable in craters" cannot be shown from
  this data: every crater test is from another place (a lab sand pit, the Moon). The
  number that counts is the crater recall on your own arena recordings (step 1 above).
- The sand-crater set is small (72 train, 8 test images, 58 craters): its 0.91 could
  move by ±0.1 on another 8 images.
- Small public test splits (10, 12, 18, 30, 45, 48 images): ±0.05 on those rows is noise.
- Mars/AI4MARS and the lunar photos label only some rocks per image, so their rock
  mAP is held down by "misses" of rocks nobody boxed.
- No set shows the arena's central column or 30-40 cm boulders as 'obstacle' on sand: the
  obstacle sets are cones, drums, blocks and robots on floors and roads. Rocks are their
  own class. Check the column on arena footage before trusting it.
- The heap photos are mostly large piles; a 20 cm berm in real light is a subtler cue.
  Low heaps against flat sand at 3-4 m will be the first thing to fail.
- The lunar renders are CC BY-NC-SA: fine for the competition; a product would need the
  model retrained without them.
- Pi time is an estimate from a ratio, not a measurement on the Pi.

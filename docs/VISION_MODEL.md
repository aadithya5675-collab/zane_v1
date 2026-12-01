# Arena vision model (camera only, 2026 rules)

One YOLO11n detector, four classes: **0 rock, 1 crater, 2 obstacle** (the
column, blocks), **3 heap** (heaped / excavated sand, a dumped pile, a built
berm). Flat sand is background. Model: **`src/rover_obstacle_avoidance/models/arena_v2_416x256.onnx`**
(v2, more public rock data and 3x the heap renders; v1 `arena_yolo11n_416x256.onnx` kept for comparison) (10.5 MB,
same input and output layout as the deployed `hazards_yolo11n_416x256.onnx`,
plus one class). Not wired into the rover yet.

## Why heap is a 4th detection class
- **One forward pass**, no extra Pi time (measured below: same speed as the 3-class model).
- Boxes feed straight into the existing `camera_ground` foot-of-box → ground-point pipeline,
  so a heap becomes a remembered area like a rock, without new plumbing.
- The heap sources (public + MuJoCo renders) are box-labelled; a seg head would need
  masks that do not exist yet, and costs ~20-30% more time on the Pi.
- A per-patch classifier needs a second model and a second pass.
- Limit: a box over-covers an elongated windrow. If the planner needs the heap's
  outline, YOLO11n-seg is the upgrade; labels would then need polygons.

## Datasets

| source | what | licence | used as | train / val / test |
|---|---|---|---|---|
| synth_gazebo | Gazebo 2026 arenas, rocks/craters/column on flat sand (`sim/gazebo/tools/gen_dataset.py`, existing) | ours | rock, crater, obstacle | 1634 / 181 / 285 |
| synth_heaps | MuJoCo arena (`sim/arena3d.py`): tilled bed + dumped piles + rocks, real camera geometry (`sim/vision/gen_heaps.py`, 90 arenas, seeds 5000-5089) | ours | rock, heap | 2640 / 360 / 600 |
| real_lab | real webcam, lab block course (`dataset_real1`, existing) | ours | obstacle | 1063 / 118 / 18 |
| [Lunabotics Computer Vision](https://universe.roboflow.com/carlos-ssyrh/lunabotics-computer-vision-vjhkj) | ground-level sand craters and rocks | CC BY 4.0 | Rock→rock, crater→crater | 481 / 53 / 48 |
| [heap-detection](https://universe.roboflow.com/jeevanathan/heap-detection) | material piles | CC BY 4.0 | Asphalt, Gravel, Sand, Temporary Soil→heap; images with Hay dropped | 272 / 31 / 12 |
| [Mars rocks detection](https://universe.roboflow.com/ritesh-laf7m/mars-rocks-detection) (v4) | Mars rover-eye rocks on sand; only the larger rocks are boxed | CC BY 4.0 | rock | 204 / 27 / 45 |
| [AI4MARS-Selected](https://universe.roboflow.com/mars-rover-uwcnv/ai4mars-selected-6dhbj) | Curiosity navcam, greyscale | Public Domain | Rock→rock; 'Sand' patch boxes dropped (flat sand is background) | 83 / 9 / 10 |
| [Artificial Lunar Landscape (Kaggle)](https://www.kaggle.com/datasets/romainpessia/artificial-lunar-rocky-landscape-dataset) | ground-level lunar renders, 720x480 (`sim/vision/convert_lunar.py`: 3000 of 9766, flagged frames out, boxes from the authors' clean masks, blobs >= 14x10 px) | **CC BY-NC-SA 4.0** (non-commercial, share-alike) | rock | 2430 / 270 / 300 |
| [Regional sand (Kaggle)](https://www.kaggle.com/datasets/shuaebnixon/tregional-construction-sand-image-dataset) | close-up sand texture | **CC BY-NC 4.0** (non-commercial: fine for the competition, not for a product) | background (no boxes), 100 per region | 480 / 60 / 60 |

Looked at and **not used** (`sim/vision/download.py` fetches them all):
- [saudi_improvement_eye](https://universe.roboflow.com/ali-alsamty-vpw3s/saudi_improvement_eye) (CC BY 4.0):
  street scenes. Potholes in asphalt are a poor crater analogue and would teach a road domain.
- crater-and-boulder (projects-cvr), crater-and-boulder-detection (tejas): orbital lunar imagery,
  the wrong viewpoint.
- cobble-boulder-detection (clarovia): greyscale, off-domain.
- rock-fhwws (hariprasad): whole gravel fields boxed as one "ROCK".
- [stockpile-detection](https://universe.roboflow.com/nakshatra-desai/stockpile-detection) (CC BY 4.0):
  coal stockpiles, all aerial drone views. No public ground-level heap set beyond heap-detection was found.
- The lunar set's own `bounding_boxes.csv`: misses many plain foreground rocks, so its masks are used instead.
- Roboflow sets with no downloadable version (suparo_updated) or under 100 images were skipped.

CC BY means credit is owed: keep this table with the model.

## Results (held-out test split per source, mAP50)

Both models scored on the same v2 splits (test images never trained on by either; v1 never
saw the three new sources at all, so its 0.0x there is "never trained on it", not noise).

| source | images | v1 rock | v2 rock | crater v1→v2 | obstacle v1→v2 | heap v1→v2 | all v1 → **v2** |
|---|---|---|---|---|---|---|---|
| lunar_render | 300 | 0.02 | 0.79 | - | - | - | 0.02 → **0.79** |
| mars_rocks | 45 | 0.05 | 0.69 | - | - | - | 0.05 → **0.69** |
| ai4mars | 10 | 0.00 | 0.46 | - | - | - | 0.00 → **0.46** |
| lunabotics | 48 | 0.92 | 0.97 | 0.93→0.95 | - | - | 0.92 → **0.96** |
| real_lab | 18 | - | - | - | 0.95→0.99 | - | 0.95 → **0.99** |
| synth_heaps (unseen arenas) | 600 | 0.90 | 0.91 | - | - | 0.93→0.94 | 0.91 → **0.93** |
| synth_gazebo | 285 | 0.99 | 0.99 | 0.94→0.93 | 0.95→0.93 | - | 0.96 → **0.95** |
| heaps_public | 12 | - | - | - | - | 0.93→0.92 | 0.93 → **0.92** |
| sand_bg (no objects) | 60 | | | | | | false alarms 1/60 → 1/60 at conf 0.25 |

v2: 100 epochs, 416 px, RTX 4060, ~85 min, 9,300 training images (v1: 4,800).
Rock on real photos of other places is where v2 gained; the arena-like sources held or
moved within noise (Gazebo -0.01, heaps_public 12 images).

## Pi 5 timing
`sim/vision/evaluate.py` times both ONNX files with OpenCV dnn 5.1 (4 threads) on the
dev PC: v1 16.0 ms vs deployed 16.4 ms; re-run for v2 (same network, only the weights differ) 29.7 vs 30.3 ms on a busier PC. The deployed model takes 57 ms on the Pi 5, so
the new one is **~55 ms, about 18 Hz** for inference alone. Even with capture and
decode that is well over the 3 Hz target. **No Hailo HAT needed.** Not yet timed on
the Pi itself (it was not touched): run `evaluate.py`'s `cpu_ms` there to confirm.

## Adding real frames (the recreated arena)
1. Film with the rover's webcam on the rover (same height and tilt). Mix lighting,
   both zones, heaps close and far, the column, every boulder.
2. `python sim/vision/prelabel.py <video.mp4> <recording>` (no underscores in the name):
   frames at 2 fps into `datasets/real_arena_<recording>/`, pre-labelled by this model.
3. Correct the boxes in any YOLO-txt labeller. Simplest: `pip install labelImg`, open
   the images folder, set the save dir to `labels/`, YOLO format, classes in this
   order: rock, crater, obstacle, heap. Or upload images + txt to a Roboflow project.
   Draw a box per heap/berm; leave flat sand unboxed.
4. `python sim/vision/merge.py` (picks up every `real_arena*` folder and holds out whole
   recordings as `test_real_arena_<name>`), then
   `python sim/vision/train.py --init C:/Users/Aadithya/zane_ml/runs/arena_v2/weights/best.pt --epochs 30 --name arena_ft`
   (about 10 min), then `evaluate.py` on the result.

## Honest limits
- **No real arena frames yet.** Every high score is on synthetic arenas, a different
  real place (lab, Lunabotics pit) or internet photos. Expect a real-arena drop like
  the lab's (0.99 synthetic → 0.20-0.58 real, docs/CAMERA_HAZARDS.md) until real frames
  are added. That number is the one that counts.
- Small public test splits (10, 12, 18, 45, 48 images): ±0.05 on those rows is noise (ai4mars, 10 images, more).
- Mars/AI4MARS label only some rocks per image, so their mAP is held down by "misses" of rocks nobody boxed.
- The lunar renders are CC BY-NC-SA: fine for the competition; a product would need the model retrained without them.
- real_lab has blocks only. Rock and crater on the real webcam rest on Lunabotics photos
  (other cameras).
- Heaps: renders are MuJoCo's lit heightfield with a noise texture, and the public heaps
  are stock photos of large piles. A 20 cm berm in real light is a subtler cue. Low
  heaps against flat sand at 3-4 m will be the first thing to fail.
- The synthetic heap labels have no occlusion test: a rock behind a heap is still boxed.
- The crater test is on Gazebo and Lunabotics craters. The MuJoCo arena has none.
- Pi time is an estimate from a ratio, not a measurement on the Pi.

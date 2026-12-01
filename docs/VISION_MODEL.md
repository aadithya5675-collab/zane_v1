# Arena vision model (camera only, 2026 rules)

One YOLO11n detector, four classes: **0 rock, 1 crater, 2 obstacle** (the
column, blocks), **3 heap** (heaped / excavated sand, a dumped pile, a built
berm). Flat sand is background. Model:
`src/rover_obstacle_avoidance/models/arena_yolo11n_416x256.onnx` (10.5 MB,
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
| synth_heaps | MuJoCo arena (`sim/arena3d.py`): tilled bed + dumped piles + rocks, real camera geometry (`sim/vision/gen_heaps.py`, new) | ours | rock, heap | 880 / 120 / 200 |
| real_lab | real webcam, lab block course (`dataset_real1`, existing) | ours | obstacle | 1063 / 118 / 18 |
| [Lunabotics Computer Vision](https://universe.roboflow.com/carlos-ssyrh/lunabotics-computer-vision-vjhkj) | ground-level sand craters and rocks | CC BY 4.0 | Rock→rock, crater→crater | 481 / 53 / 48 |
| [heap-detection](https://universe.roboflow.com/jeevanathan/heap-detection) | material piles | CC BY 4.0 | Asphalt, Gravel, Sand, Temporary Soil→heap; images with Hay dropped | 272 / 31 / 12 |
| [Regional sand (Kaggle)](https://www.kaggle.com/datasets/shuaebnixon/tregional-construction-sand-image-dataset) | close-up sand texture | **CC BY-NC 4.0** (non-commercial: fine for the competition, not for a product) | background (no boxes), 100 per region | 480 / 60 / 60 |

Looked at and **not used** (`sim/vision/download.py` fetches them all):
- [saudi_improvement_eye](https://universe.roboflow.com/ali-alsamty-vpw3s/saudi_improvement_eye) (CC BY 4.0):
  street scenes. Potholes in asphalt are a poor crater analogue and would teach a road domain.
- crater-and-boulder (projects-cvr), crater-and-boulder-detection (tejas): orbital lunar imagery,
  the wrong viewpoint.
- cobble-boulder-detection (clarovia): greyscale, off-domain.
- rock-fhwws (hariprasad): whole gravel fields boxed as one "ROCK".

CC BY means credit is owed: keep this table with the model.

## Results (held-out test split per source, mAP50)

| source | images | rock | crater | obstacle | heap | all |
|---|---|---|---|---|---|---|
| heaps_public | 12 | - | - | - | 0.93 | 0.93 |
| lunabotics | 48 | 0.92 | 0.93 | - | - | 0.92 |
| real_lab | 18 | - | - | 0.95 | - | 0.95 |
| synth_gazebo | 285 | 0.99 | 0.94 | 0.95 | - | 0.96 |
| synth_heaps (unseen arenas) | 200 | 0.88 | - | - | 0.94 | 0.91 |
| sand_bg (no objects) | 60 | false alarms on 0/60 images at conf 0.25 | | | | |

100 epochs, 416 px, RTX 4060, ~30 min. Merged val mAP50 0.873, mAP50-95 0.70.

## Pi 5 timing
`sim/vision/evaluate.py` times both ONNX files with OpenCV dnn 5.1 (4 threads) on the
dev PC: new 16.0 ms, deployed 16.4 ms. The deployed model takes 57 ms on the Pi 5, so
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
   `python sim/vision/train.py --init C:/Users/Aadithya/zane_ml/runs/arena_yolo11n/weights/best.pt --epochs 30 --name arena_ft`
   (about 10 min), then `evaluate.py` on the result.

## Honest limits
- **No real arena frames yet.** Every high score is on synthetic arenas, a different
  real place (lab, Lunabotics pit) or internet photos. Expect a real-arena drop like
  the lab's (0.99 synthetic → 0.20-0.58 real, docs/CAMERA_HAZARDS.md) until real frames
  are added. That number is the one that counts.
- Small public test splits (12, 18, 48 images): ±0.05 on those rows is noise.
- real_lab has blocks only. Rock and crater on the real webcam rest on Lunabotics photos
  (other cameras).
- Heaps: renders are MuJoCo's lit heightfield with a noise texture, and the public heaps
  are stock photos of large piles. A 20 cm berm in real light is a subtler cue. Low
  heaps against flat sand at 3-4 m will be the first thing to fail.
- The synthetic heap labels have no occlusion test: a rock behind a heap is still boxed.
- The crater test is on Gazebo and Lunabotics craters. The MuJoCo arena has none.
- Pi time is an estimate from a ratio, not a measurement on the Pi.

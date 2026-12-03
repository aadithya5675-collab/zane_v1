"""Merge every source into one YOLO set with our four classes, a test split per source.

    python sim/vision/merge.py            -> C:/Users/Aadithya/zane_ml/datasets/merged

Classes: 0 rock, 1 crater, 2 obstacle (the column, blocks), 3 heap (heaped /
excavated sand). Flat sand is background: no box.

Each source keeps its own held-out test split (merged/test_<source>/), so a
model is scored on every kind of image separately -- above all on the real
arena frames once they exist (sources 'real_arena*': any folder under
datasets/ named real_arena* holding images/ and labels/, see label_real.md).
"""
import glob
import os
import random
import shutil

import cv2

D = r'C:\Users\Aadithya\zane_ml'
DS = os.path.join(D, 'datasets')
OUT = os.path.join(DS, 'merged')
NAMES = ['rock', 'crater', 'obstacle', 'heap']
DROP = 'drop'          # an image holding this class is left out whole

# source -> (class map, {split: [image dirs]}); a map value None drops the box
# only where the class is harmless as background.
# Real images only since v3: the Gazebo (dataset/) and MuJoCo (synth_heaps/) renders are
# no longer merged (their generators, sim/gazebo/tools/gen_dataset.py and gen_heaps.py, remain).
SOURCES = {
    'lunabotics': ({0: 0, 1: 1}, {'trainval': [f'{DS}/lunabotics-computer-vision-vjhkj/train/images',
                                               f'{DS}/lunabotics-computer-vision-vjhkj/valid/images'],
                                  'test': [f'{DS}/lunabotics-computer-vision-vjhkj/test/images']}),
    # Asphalt, Gravel, Sand, Temporary Soil piles are heaps; hay bales are not
    'heaps_public': ({0: 3, 1: 3, 2: DROP, 3: 3, 4: 3},
                     {'trainval': [f'{DS}/heap-detection/train/images'],
                      'test': [f'{DS}/heap-detection/valid/images', f'{DS}/heap-detection/test/images']}),
    'real_lab': ({0: 0, 1: 1, 2: 2}, {'trainval': [f'{D}/dataset_real1/images/train', f'{D}/dataset_real1/images/val'],
                                      'test': [f'{D}/dataset_real1/images/test']}),
    'sand_bg': ({}, {'sample': [f'{DS}/tregional-construction-sand-image-dataset/Dataset/Dataset']}),
    # added after the first model; listed last so the splits above stay as they were
    'mars_rocks': ({0: 0}, {'group': [f'{DS}/mars-rocks-detection/train/images']}),
    'ai4mars': ({0: 0}, {'trainval': [f'{DS}/ai4mars-selected-6dhbj/train/images',   # 'Sand' patches dropped
                                      f'{DS}/ai4mars-selected-6dhbj/valid/images'],
                         'test': [f'{DS}/ai4mars-selected-6dhbj/test/images']}),
    'lunar_render': ({0: 0}, {'trainval': [f'{DS}/lunar_rocks/trainval/images'],
                              'test': [f'{DS}/lunar_rocks/test/images']}),
    # v3 heap sources (all ground-level photos; class names in comments)
    'piled_materials': ({0: 3, 1: 3}, {'trainval': [f'{DS}/piled-materials/train/images',   # Rock (gravel pile), Sand
                                                    f'{DS}/piled-materials/valid/images'],
                                       'test': [f'{DS}/piled-materials/test/images']}),
    'msand_jalli': ({0: 3, 1: 3}, {'trainval': [f'{DS}/materials-vtwnz/train/images',        # Jalli, M-Sand piles
                                                f'{DS}/materials-vtwnz/valid/images'],
                                   'test': [f'{DS}/materials-vtwnz/test/images']}),
    'lab_gravel': ({0: 3}, {'trainval': [f'{DS}/gravel-bkqot/train/images',                 # Gravel; Marker dropped
                                         f'{DS}/gravel-bkqot/valid/images'],
                            'test': [f'{DS}/gravel-bkqot/test/images']}),
    # 49 consecutive video frames: train only (any test split would share scenes with train)
    'loader_piles': ({1: 3}, {'trainval': [f'{DS}/pile-detection/train/images'], 'test': []}),  # pile of gravel; anchor dropped
    'change_rover': ({1: 1, 2: 0}, {'trainval': [f'{DS}/earth-boq7a/train/images',          # crater, rock;
                                                 f'{DS}/earth-boq7a/valid/images'],         # artifact, rocky region, slope dropped
                                    'test': [f'{DS}/earth-boq7a/test/images']}),
    # crater sources (camera's main job once the LiDAR is back for obstacles)
    'lunar_craters': ({0: 1, 1: 0}, {'trainval': [f'{DS}/craters-rlxrd/train/images',      # crater, rock: ground-level
                                                  f'{DS}/craters-rlxrd/valid/images'],     # Chang'e / Apollo photos
                                     'test': [f'{DS}/craters-rlxrd/test/images']}),
    'sand_craters': ({0: 1, 1: DROP}, {'trainval': [f'{DS}/crater-detection-egcg1/train/images',  # craters dug in sand;
                                                    f'{DS}/crater-detection-egcg1/valid/images'],  # orange-cylinder images left out
                                       'test': [f'{DS}/crater-detection-egcg1/test/images']}),
    # v6 obstacle sources: ground-level, low camera, things standing on the floor (all CC BY 4.0)
    'cones': ({0: 2}, {'trainval': [f'{DS}/obstacle-eoxoy/train/images', f'{DS}/obstacle-eoxoy/valid/images'],
                       'test': [f'{DS}/obstacle-eoxoy/test/images']}),                    # traffic cones, robot camera
    'barrels': ({0: 2}, {'trainval': [f'{DS}/obstacle-hnb4o/train/images', f'{DS}/obstacle-hnb4o/valid/images'],
                         'test': [f'{DS}/obstacle-hnb4o/test/images']}),                  # road barrels / drums
    'robot_cars': ({0: 2}, {'trainval': [f'{DS}/obstacle-detection-j5gdo/train/images',
                                         f'{DS}/obstacle-detection-j5gdo/valid/images'],
                            'test': [f'{DS}/obstacle-detection-j5gdo/test/images']}),     # other robots, floor camera
    'concrete_blocks': ({0: 2}, {'trainval': [f'{DS}/concrete-block-detection-xk2dr/train/images',   # grass dropped
                                              f'{DS}/concrete-block-detection-xk2dr/valid/images'],
                                 'test': [f'{DS}/concrete-block-detection-xk2dr/test/images']}),
    # rover-competition floor set: cube, cylinder, test tube -> obstacle; its 'Crater' is road potholes: image dropped
    'rover_blocks': ({0: DROP, 1: 2, 2: 2, 3: 2}, {'trainval': [f'{DS}/rover-kvctr/train/images',
                                                               f'{DS}/rover-kvctr/valid/images'],
                                                  'test': [f'{DS}/rover-kvctr/test/images']}),
}
# frames one source shares with another (same original photo): left out of the second
SAME_AS = {'lunar_craters': 'change_rover'}
# train images written this many times: the arena-like crater sources are small, and
# craters are the camera's main job once the LiDAR is back for obstacles
REPEAT = {'sand_craters': 4, 'lunabotics': 2}
for real in sorted(glob.glob(os.path.join(DS, 'real_arena*'))):
    SOURCES[os.path.basename(real)] = ({0: 0, 1: 1, 2: 2, 3: 3}, {'group': [os.path.join(real, 'images')]})
    REPEAT[os.path.basename(real)] = 3      # our own arena frames count most

MAX_SIDE = 960


def label_path(img):
    base = os.path.splitext(os.path.normpath(img))[0]
    return base.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep) + '.txt'


def convert(img, cmap):
    """Our label lines for one image, or None to drop it. Polygons become boxes."""
    path = label_path(img)
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path).read().split('\n'):
        v = line.split()
        if not v:
            continue
        cls = cmap.get(int(v[0]))
        if cls == DROP:
            return None
        if cls is None:
            continue
        xy = list(map(float, v[1:]))
        if len(xy) > 4:                                  # polygon
            xs, ys = xy[0::2], xy[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            xy = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
        if xy[2] > 0.005 and xy[3] > 0.005:
            out.append(f'{cls} ' + ' '.join(f'{c:.5f}' for c in xy))
    return out


def stem(path):
    """Original photo name: Roboflow exports are '<name>_<ext>.rf.<hash>.jpg'."""
    return os.path.basename(path).split('.rf.')[0]


def images(dirs):
    return sorted(f for d in dirs for f in glob.glob(os.path.join(d, '**', '*'), recursive=True)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png')))


def plan(src, splits, rng):
    """{split: [image paths]} with split in train/val/test."""
    if 'trainval' in splits:
        tv = images(splits['trainval'])
        rng.shuffle(tv)
        k = max(1, len(tv) // 10)
        return {'val': tv[:k], 'train': tv[k:], 'test': images(splits['test'])}
    if 'sample' in splits:                               # backgrounds: 100 per region folder
        out = {'train': [], 'val': [], 'test': []}
        for region in sorted(os.listdir(splits['sample'][0])):
            fs = images([os.path.join(splits['sample'][0], region)])
            rng.shuffle(fs)
            out['test'] += fs[:10]
            out['val'] += fs[10:20]
            out['train'] += fs[20:100]
        return out
    # 'group': hold out whole groups (arena seed / recording) -- name prefix before the last '_'
    fs = images(splits['group'])
    groups = sorted({os.path.basename(f).rsplit('_', 1)[0] for f in fs})
    rng.shuffle(groups)
    n = len(groups)
    test, val = set(groups[:max(1, n // 6)]), set(groups[max(1, n // 6):max(2, n // 6 + n // 10)])
    out = {'train': [], 'val': [], 'test': []}
    for f in fs:
        g = os.path.basename(f).rsplit('_', 1)[0]
        out['test' if g in test else 'val' if g in val else 'train'].append(f)
    return out


def write(img, lines, folder, name):
    im = cv2.imread(img)
    if im is None:
        return False
    s = MAX_SIDE / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(folder, 'images', name + '.jpg'), im)
    with open(os.path.join(folder, 'labels', name + '.txt'), 'w') as f:
        f.write('\n'.join(lines))
    return True


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)                     # merged/ is generated; the sources are untouched
    table = []
    for src, (cmap, splits) in SOURCES.items():
        counts = {}
        rng = random.Random(src)                 # per source: adding or removing a source leaves the others' splits alone
        other = SAME_AS.get(src)
        taken = {stem(f) for d in SOURCES[other][1].values() for f in images(d)} if other else set()
        for split, files in plan(src, splits, rng).items():
            files = [f for f in files if stem(f) not in taken]
            folder = os.path.join(OUT, f'test_{src}' if split == 'test' else split)
            for d in ('images', 'labels'):
                os.makedirs(os.path.join(folder, d), exist_ok=True)
            n = 0
            for i, img in enumerate(files):
                lines = convert(img, cmap)
                if lines is not None and write(img, lines, folder, f'{src}_{i:05d}'):
                    n += 1
                    for k in range(1, REPEAT.get(src, 1) if split == 'train' else 1):
                        for d, ext in (('images', '.jpg'), ('labels', '.txt')):
                            shutil.copyfile(os.path.join(folder, d, f'{src}_{i:05d}{ext}'),
                                            os.path.join(folder, d, f'{src}_{i:05d}_r{k}{ext}'))
            counts[split] = n
        table.append((src, counts))
        with open(os.path.join(OUT, f'test_{src}.yaml'), 'w') as f:
            f.write(f'path: {OUT}\ntrain: train/images\nval: test_{src}/images\nnames: {NAMES}\n')
    with open(os.path.join(OUT, 'dataset.yaml'), 'w') as f:
        f.write(f'path: {OUT}\ntrain: train/images\nval: val/images\nnames: {NAMES}\n')
    for src, c in table:
        print(f'| {src} | {c.get("train", 0)} | {c.get("val", 0)} | {c.get("test", 0)} |')


if __name__ == '__main__':
    main()

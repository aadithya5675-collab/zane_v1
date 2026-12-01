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
SOURCES = {
    'synth_gazebo': ({0: 0, 1: 1, 2: 2},
                     {'trainval': [f'{D}/dataset/images/train'], 'test': [f'{D}/dataset/images/val']}),
    'synth_heaps': ({0: 0, 3: 3}, {'group': [f'{DS}/synth_heaps/images']}),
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
}
for real in sorted(glob.glob(os.path.join(DS, 'real_arena*'))):
    SOURCES[os.path.basename(real)] = ({0: 0, 1: 1, 2: 2, 3: 3}, {'group': [os.path.join(real, 'images')]})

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
    rng = random.Random(0)
    table = []
    for src, (cmap, splits) in SOURCES.items():
        counts = {}
        for split, files in plan(src, splits, rng).items():
            folder = os.path.join(OUT, f'test_{src}' if split == 'test' else split)
            for d in ('images', 'labels'):
                os.makedirs(os.path.join(folder, d), exist_ok=True)
            n = 0
            for i, img in enumerate(files):
                lines = convert(img, cmap)
                if lines is not None and write(img, lines, folder, f'{src}_{i:05d}'):
                    n += 1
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

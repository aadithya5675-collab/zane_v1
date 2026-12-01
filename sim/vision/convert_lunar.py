"""Kaggle 'Artificial Lunar Landscape' renders + bounding_boxes.csv -> YOLO rock set.

    python sim/vision/convert_lunar.py      -> datasets/lunar_rocks/{trainval,test}/{images,labels}

Ground-level renders of rocks on regolith, 720x480. Boxes come from the authors'
cleaned masks (images/clean: blue = large rocks), one per connected blob of at least
MIN_W x MIN_H px; their bounding_boxes.csv misses many plain foreground rocks.
Pebbles stay unboxed, which suits us: arena boulders are large.
Frames the authors flag (camera anomaly, ground-facing, shadow and mask mismatches)
are left out. A fixed sample is taken so 9.7k renders do not swamp the other sources.
"""
import os
import random
import cv2
import numpy as np

SRC = r'C:\Users\Aadithya\zane_ml\datasets\artificial-lunar-rocky-landscape-dataset'
OUT = r'C:\Users\Aadithya\zane_ml\datasets\lunar_rocks'
W, H = 720, 480
N_TRAINVAL, N_TEST = 2700, 300
MIN_W, MIN_H = 14, 10


def main():
    bad = set()
    for f in ('cam_anomaly_IDs.txt', 'ground_facing_IDs.txt', 'shadow_IDs.txt', 'mismatch_IDs.txt'):
        bad |= {int(x) for x in open(os.path.join(SRC, f)).read().split()}
    frames = sorted(set(range(1, 9767)) - bad)
    random.Random(0).shuffle(frames)
    for split, ids in (('test', frames[:N_TEST]), ('trainval', frames[N_TEST:N_TEST + N_TRAINVAL])):
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(OUT, split, d), exist_ok=True)
        for i in ids:
            im = cv2.imread(os.path.join(SRC, 'images', 'render', f'render{i:04d}.png'))
            assert im is not None and im.shape[:2] == (H, W), i
            cv2.imwrite(os.path.join(OUT, split, 'images', f'lunar_{i:04d}.jpg'), im)
            m = cv2.imread(os.path.join(SRC, 'images', 'clean', f'clean{i:04d}.png'))
            rock = ((m[..., 0] > 0) | (m[..., 1] > 0)).astype(np.uint8)      # BGR: blue large, green small
            _, _, st, _ = cv2.connectedComponentsWithStats(rock)
            with open(os.path.join(OUT, split, 'labels', f'lunar_{i:04d}.txt'), 'w') as f:
                f.write('\n'.join(f'0 {(x + w / 2) / W:.5f} {(y + h / 2) / H:.5f} {w / W:.5f} {h / H:.5f}'
                                  for x, y, w, h, _ in st[1:] if w >= MIN_W and h >= MIN_H))
        print(split, len(ids))


if __name__ == '__main__':
    main()

"""Real arena footage -> frames + model pre-labels, ready to correct by hand.

    python sim/vision/prelabel.py <video or folder of images> <recording name> [--fps 2] [--weights best.pt]

Writes C:/Users/Aadithya/zane_ml/datasets/real_arena_<name>/images/<name>_<n>.jpg
and labels/ (YOLO txt, classes 0 rock 1 crater 2 obstacle 3 heap). Correct the
boxes in any YOLO-format labeller (docs/VISION_MODEL.md, "Adding real frames"),
then run merge.py and train.py --init. Every frame of a recording shares the
<name> prefix, so merge.py holds out whole recordings for test.
"""
import argparse
import glob
import os

import cv2

DS = r'C:\Users\Aadithya\zane_ml\datasets'
DEFAULT = r'C:\Users\Aadithya\zane_ml\runs\arena_yolo11n\weights\best.pt'


def frames(src, fps):
    if os.path.isdir(src):
        for f in sorted(glob.glob(os.path.join(src, '*'))):
            im = cv2.imread(f)
            if im is not None:
                yield im
        return
    cap = cv2.VideoCapture(src)
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / fps))
    i = 0
    while True:
        ok, im = cap.read()
        if not ok:
            return
        if i % step == 0:
            yield im
        i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('name')
    ap.add_argument('--fps', type=float, default=2.0)
    ap.add_argument('--weights', default=DEFAULT)
    args = ap.parse_args()
    assert '_' not in args.name, 'the recording name is the group prefix: no underscores'
    out = os.path.join(DS, f'real_arena_{args.name}')
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    n = 0
    for n, im in enumerate(frames(args.source, args.fps)):
        stem = f'{args.name}_{n:05d}'
        cv2.imwrite(os.path.join(out, 'images', stem + '.jpg'), im)
        r = model.predict(im, imgsz=416, conf=0.25, verbose=False)[0]
        with open(os.path.join(out, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(f'{int(c)} {x:.5f} {y:.5f} {w:.5f} {h:.5f}'
                              for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())))
    print(f'{n + 1} frames -> {out}')


if __name__ == '__main__':
    main()

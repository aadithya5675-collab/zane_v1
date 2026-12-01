"""Per-source, per-class mAP50 of a trained model, and its ONNX speed in OpenCV dnn.

    python sim/vision/evaluate.py <best.pt> <model_416x256.onnx>

The Pi is not touched: the ONNX is timed on this PC's CPU next to the current
deployed model (hazards_yolo11n_416x256.onnx, 57 ms on the Pi 5), and the
Pi figure is that 57 ms scaled by the ratio.
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MERGED = r'C:\Users\Aadithya\zane_ml\datasets\merged'
DEPLOYED = os.path.join(HERE, '..', '..', 'src', 'rover_obstacle_avoidance', 'models',
                        'hazards_yolo11n_416x256.onnx')
PI_DEPLOYED_MS = 57.0


def cpu_ms(path, runs=50):
    cv2.setNumThreads(4)                         # the Pi 5 has four cores
    net = cv2.dnn.readNetFromONNX(path)
    blob = cv2.dnn.blobFromImage(np.random.randint(0, 255, (256, 416, 3), np.uint8),
                                 1 / 255.0, (416, 256), swapRB=True)
    for _ in range(5):
        net.setInput(blob)
        net.forward()
    t = time.perf_counter()
    for _ in range(runs):
        net.setInput(blob)
        net.forward()
    return (time.perf_counter() - t) / runs * 1000


def main():
    weights, onnx = sys.argv[1], sys.argv[2]
    from ultralytics import YOLO
    model = YOLO(weights)
    names = list(model.names.values())
    print('| source | images | ' + ' | '.join(names) + ' | all |')
    print('|---|---|' + '---|' * (len(names) + 1))
    for yaml in sorted(glob.glob(os.path.join(MERGED, 'test_*.yaml'))):
        src = os.path.basename(yaml)[5:-5]
        imgs = glob.glob(os.path.join(MERGED, f'test_{src}', 'images', '*'))
        n = len(imgs)
        if not any(os.path.getsize(f) for f in glob.glob(os.path.join(MERGED, f'test_{src}', 'labels', '*'))):
            # nothing to find (bare sand): report how often it finds something anyway
            hits = sum(len(r.boxes) > 0 for r in model.predict(imgs, imgsz=416, conf=0.25, verbose=False, stream=True))
            print(f'| {src} | {n} | false alarms on {hits}/{n} images (conf 0.25) |', flush=True)
            continue
        m = model.val(data=yaml, imgsz=416, device=0, verbose=False, plots=False)
        per = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
        cells = [f'{per[i]:.2f}' if i in per else '-' for i in range(len(names))]
        print(f'| {src} | {n} | ' + ' | '.join(cells) + f' | {m.box.map50:.2f} |', flush=True)
    new, old = cpu_ms(onnx), cpu_ms(DEPLOYED)
    print(f'\nOpenCV dnn {cv2.__version__}, this PC, 4 threads: new {new:.1f} ms, deployed {old:.1f} ms '
          f'-> Pi 5 estimate {PI_DEPLOYED_MS * new / old:.0f} ms ({1000 / (PI_DEPLOYED_MS * new / old):.1f} Hz)')


if __name__ == '__main__':
    main()

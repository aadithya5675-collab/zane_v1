#!/usr/bin/env python3
"""Train the camera hazard detector and export it for the rover.

    (Windows, the GPU)  C:\\Users\\<you>\\zane_ml\\Scripts\\python.exe sim/gazebo/tools/train_hazards.py
        --data <dataset folder with dataset.yaml> [--epochs 80]

docs/CAMERA_HAZARDS.md, stage 3. YOLO11n (the smallest), 320 x 320 input --
the Pi 5 budget -- on the images tools/gen_dataset.py rendered. Then exported
to ONNX (opset 12, static shape, simplified: what OpenCV's DNN module and ONNX
Runtime both read) into src/rover_obstacle_avoidance/models/, where
marker_node finds it (hazard_model: default).

Trained in Windows, not WSL: PyTorch's CUDA initialisation crashed in WSL on
2026-11-06; the same GPU works natively.
"""
import argparse
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MODELS = os.path.join(REPO, 'src', 'rover_obstacle_avoidance', 'models')
NAME = 'hazards_yolo11n_320'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True, help='folder holding dataset.yaml')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--imgsz', type=int, default=320)
    ap.add_argument('--project', default=os.path.expanduser('~/zane_ml/runs'))
    args = ap.parse_args()
    from ultralytics import YOLO

    data = os.path.abspath(args.data)
    yaml_path = os.path.join(data, 'dataset_local.yaml')
    with open(os.path.join(data, 'dataset.yaml')) as f:
        lines = [ln for ln in f.read().splitlines() if not ln.startswith('path:')]
    with open(yaml_path, 'w') as f:
        f.write(f'path: {data}\n' + '\n'.join(lines) + '\n')

    model = YOLO('yolo11n.pt')
    model.train(data=yaml_path, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                device=0, project=args.project, name=NAME, exist_ok=True,
                # the real camera is not Gazebo's: colour, brightness, blur and
                # scale vary a lot; the rover never sees itself upside down
                hsv_h=0.03, hsv_s=0.7, hsv_v=0.5, degrees=3.0, translate=0.1,
                scale=0.5, fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.1,
                patience=25, plots=True, workers=4)
    best = os.path.join(args.project, NAME, 'weights', 'best.pt')
    trained = YOLO(best)
    metrics = trained.val(data=yaml_path, imgsz=args.imgsz, device=0)
    onnx = trained.export(format='onnx', imgsz=args.imgsz, opset=12, simplify=True,
                          dynamic=False)
    os.makedirs(MODELS, exist_ok=True)
    target = os.path.join(MODELS, NAME + '.onnx')
    shutil.copyfile(onnx, target)
    print(f'mAP50 {metrics.box.map50:.3f}, mAP50-95 {metrics.box.map:.3f}; '
          f'per class mAP50: ' + ', '.join(
              f'{n} {m:.3f}' for n, m in zip(trained.names.values(), metrics.box.ap50)))
    print(f'exported {target} ({os.path.getsize(target) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()

"""Train the arena detector (YOLO11n, 4 classes) on merged/, export ONNX for the Pi.

    python sim/vision/train.py                                   # from COCO weights
    python sim/vision/train.py --init <best.pt> --epochs 30 --name arena_ft   # fine-tune on new frames
    python sim/vision/train.py --name arena_v4 --resume          # continue a run that was cut off

Writes src/rover_obstacle_avoidance/models/<name>_416x256.onnx (the Pi's input,
as hazards_yolo11n_416x256) and prints the run folder for evaluate.py.
"""
import argparse
import math
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, '..', '..', 'src', 'rover_obstacle_avoidance', 'models')
DATA = r'C:\Users\Aadithya\zane_ml\datasets\merged\dataset.yaml'
RUNS = r'C:\Users\Aadithya\zane_ml\runs'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=r'C:\Users\Aadithya\zane_ml\yolo11n.pt')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--name', default='arena_yolo11n')
    ap.add_argument('--resume', action='store_true', help='continue runs/<name>/weights/last.pt')
    ap.add_argument('--imgsz', type=int, default=416, help='train size = rover hazard_size')
    ap.add_argument('--batch', type=int, default=48)
    args = ap.parse_args()
    from ultralytics import YOLO
    if args.resume:
        YOLO(os.path.join(RUNS, args.name, 'weights', 'last.pt')).train(resume=True)
    else:
        train(YOLO(args.init), args)
    export(args.name, args.imgsz)


def train(model, args):
    # same augmentation as train_hazards.py: the real camera is not the renderer
    model.train(data=DATA, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=0,
                project=RUNS, name=args.name, exist_ok=True,
                hsv_h=0.03, hsv_s=0.7, hsv_v=0.5, degrees=3.0, translate=0.1,
                scale=0.5, fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.1,
                patience=30, workers=4, plots=True)


def export(name, size=416):
    """ONNX at the rover's input: ``size`` wide, a 1280 x 720 frame's height (stride 32)."""
    from ultralytics import YOLO
    best = os.path.join(RUNS, name, 'weights', 'best.pt')
    height = int(math.ceil(size * 720 / 1280 / 32) * 32)    # as hazard_detector.input_height
    onnx = YOLO(best).export(format='onnx', imgsz=(height, size), opset=12, simplify=True, dynamic=False)
    target = os.path.join(MODELS, f'{name}_{size}x{height}.onnx')
    shutil.copyfile(onnx, target)
    print('weights', best)
    print('exported', os.path.abspath(target))


if __name__ == '__main__':
    main()

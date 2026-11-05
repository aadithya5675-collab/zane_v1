"""Rocks, craters and obstacles in a camera frame (docs/CAMERA_HAZARDS.md).

A YOLO11n network, exported to ONNX and run with OpenCV's DNN module --
OpenCV is already on the Pi for the ArUco detection, so nothing else has to
be installed there. 320 x 320 input; the frame is letterboxed into it the
way the network was trained (grey 114 bars, centred).

``HazardDetector.detect`` gives boxes in the frame's pixels;
``hazard_points`` turns them into points on the ground (body frame, m) with
:class:`camera_ground.CameraGround`, leaving out the marker's board.

Pure Python (OpenCV + numpy), no ROS.
"""
import numpy as np

CLASSES = ('rock', 'crater', 'obstacle')


class HazardDetector:
    """``model_path``: the ONNX export. ``conf``: lowest score kept."""

    def __init__(self, model_path, size=320, conf=0.4, iou=0.5, threads=0,
                 backend='auto'):
        """``backend``: 'opencv' (cv2.dnn), 'onnxruntime', or 'auto' -- OpenCV
        if it loads the model and runs it, else ONNX Runtime (older OpenCV,
        e.g. Ubuntu's 4.6, can fail on newer YOLO graphs)."""
        import cv2
        self.cv2 = cv2
        self.size = int(size)
        self.conf = float(conf)
        self.iou = float(iou)
        self.net = None
        self.session = None
        if threads > 0:
            cv2.setNumThreads(int(threads))
        errors = []
        if backend in ('auto', 'opencv'):
            try:
                net = cv2.dnn.readNetFromONNX(model_path)
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                net.setInput(np.zeros((1, 3, self.size, self.size), np.float32))
                out = np.asarray(net.forward())
                if out.ndim != 3:
                    raise ValueError(f'unexpected output shape {out.shape}')
                self.net = net
            except Exception as err:       # noqa: BLE001 -- try the other one
                errors.append(f'opencv: {err}')
        if self.net is None and backend in ('auto', 'onnxruntime'):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                if threads > 0:
                    opts.intra_op_num_threads = int(threads)
                self.session = ort.InferenceSession(
                    model_path, opts, providers=['CPUExecutionProvider'])
                self.input_name = self.session.get_inputs()[0].name
            except Exception as err:       # noqa: BLE001
                errors.append(f'onnxruntime: {err}')
        if self.net is None and self.session is None:
            raise RuntimeError('; '.join(errors) or 'no backend')
        self.backend = 'opencv' if self.net is not None else 'onnxruntime'

    def detect(self, frame):
        """[(class name, score, (u0, v0, u1, v1))] in ``frame`` pixels."""
        cv2 = self.cv2
        h, w = frame.shape[:2]
        scale = self.size / max(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (self.size, self.size),
                                     swapRB=True, crop=False)
        if self.net is not None:
            self.net.setInput(blob)
            out = np.asarray(self.net.forward())
        else:
            out = np.asarray(self.session.run(None, {self.input_name: blob})[0])
        return decode(out, scale, left, top, w, h, self.conf, self.iou)


def decode(out, scale, left, top, width, height, conf=0.4, iou=0.5):
    """YOLO11 output (1, 4 + classes, anchors) -> detections in frame pixels."""
    import cv2
    pred = out.reshape(out.shape[-2], out.shape[-1]).T     # anchors x (4 + nc)
    scores = pred[:, 4:]
    cls = scores.argmax(axis=1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf
    if not keep.any():
        return []
    pred, cls, best = pred[keep], cls[keep], best[keep]
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    u0 = np.clip((cx - bw / 2 - left) / scale, 0, width - 1)
    v0 = np.clip((cy - bh / 2 - top) / scale, 0, height - 1)
    u1 = np.clip((cx + bw / 2 - left) / scale, 0, width - 1)
    v1 = np.clip((cy + bh / 2 - top) / scale, 0, height - 1)
    found = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        rects = [[float(u0[i]), float(v0[i]), float(u1[i] - u0[i]), float(v1[i] - v0[i])]
                 for i in idx]
        chosen = cv2.dnn.NMSBoxes(rects, [float(best[i]) for i in idx], conf, iou)
        for j in np.asarray(chosen).reshape(-1):
            i = idx[int(j)]
            found.append((CLASSES[int(c)] if int(c) < len(CLASSES) else str(int(c)),
                          float(best[i]),
                          (float(u0[i]), float(v0[i]), float(u1[i]), float(v1[i]))))
    return found


def board_region(marker_quad, board_width=0.31, marker_size=0.18):
    """Pixel columns (u0, u1) and top row of the marker's board, from the
    marker's corners: the board is ``board_width`` wide, the marker
    ``marker_size``, and the board stands from the ground up to it."""
    quad = np.asarray(marker_quad, dtype=float).reshape(-1, 2)
    mu0, mu1 = quad[:, 0].min(), quad[:, 0].max()
    mv0, mv1 = quad[:, 1].min(), quad[:, 1].max()
    grow = (mu1 - mu0) * (board_width / marker_size - 1.0) / 2.0 + 4.0
    return mu0 - grow, mu1 + grow, mv0 - (mv1 - mv0)


def hazard_groups(detections, camera, marker_quad=None, spacing=0.05):
    """[(class name, ground points N x 2)] -- one group per detection, the same
    selection as :func:`hazard_points`."""
    board = board_region(marker_quad) if marker_quad is not None else None
    groups = []
    for name, _, box in detections:
        if board is not None and name != 'crater':
            centre = (box[0] + box[2]) / 2
            if board[0] <= centre <= board[1] and box[3] >= board[2]:
                continue
        pts = camera.box_points(box, 'crater' if name == 'crater' else 'rock',
                                spacing)
        if len(pts):
            groups.append((name, pts))
    return groups


def hazard_points(detections, camera, marker_quad=None, spacing=0.05):
    """Ground points (N x 2, body frame) for the detections.

    A rock or obstacle is its foot, where it meets the ground; a crater a ring
    through its near and far rims. Rocks and obstacles inside the marker's
    board region (when the marker is in view) are the board itself, or stand
    in front of it where the LiDAR sees them anyway: left out, so the rover
    can still arrive.
    """
    board = board_region(marker_quad) if marker_quad is not None else None
    parts = []
    for name, _, box in detections:
        if board is not None and name != 'crater':
            centre = (box[0] + box[2]) / 2
            if board[0] <= centre <= board[1] and box[3] >= board[2]:
                continue
        pts = camera.box_points(box, 'crater' if name == 'crater' else 'rock',
                                spacing)
        if len(pts):
            parts.append(pts)
    return np.vstack(parts) if parts else np.empty((0, 2))

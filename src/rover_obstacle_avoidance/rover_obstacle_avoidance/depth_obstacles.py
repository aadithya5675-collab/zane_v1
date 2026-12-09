"""Anything standing on the floor, from Depth Anything V2 Small (camera only).

The model gives relative inverse depth d for every pixel (scale and offset
unknown), whatever the object. On a flat floor the true inverse depth rises
linearly with the image row below the horizon, so over the floor d is a
straight line in the row, d = a * row + b, fitted on the bottom rows (taken
to be floor). Read back through that line, a pixel's d names the row where
the floor is just as near -- its foot row. Floor pixels name their own row;
anything standing up names a row clearly below itself. Its foot row is where
it meets the floor, so it goes on the ground like a detector box's bottom.
The line's zero is the horizon, which gives the camera's tilt every frame.

No classes: blocks, rocks, legs, boxes, walls -- anything that stands up.
Pure numpy + OpenCV; the model runs in ONNX Runtime (the Pi's OpenCV cannot
load the int8 export). tools/depth_probe.py draws it on saved frames.
"""
import math

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def depth(session, frame, w=322, h=182):
    """Relative inverse depth (h x w; larger = nearer). w, h: multiples of 14."""
    rgb = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    return session.run(None, {session.get_inputs()[0].name: x})[0][0]


def obstacles(d, floor_rows=0.25, gap=0.05, far=0.05, min_rows=0.04, horizon=None,
              min_height=0.2, steep=None):
    """(mask, feet, line): pixels standing up; per column the nearest foot row
    (-1 = none); the floor (a, b) at the middle column. ``gap``: how far below
    itself a pixel's foot row must be, ``far``: how far below the horizon (both
    fractions of the height).

    With ``horizon`` (the level horizon's row, from the camera's known tilt)
    the test is a height instead: on a flat floor a pixel at ``row`` whose
    foot is at row f stands (f - row) / (f - horizon) of the camera's height
    up. ``min_height`` is that fraction (0.2 x 22 cm = 4.5 cm), the same at
    every distance -- a fixed row gap is ~2 cm near the bottom of the frame,
    where bumps, grass and a slab's edge then counted (sun6-8, 2026-12-08),
    and ~10 cm far away. ``gap`` is then only a floor of 2 % of the height.

    ``steep`` (a fraction, e.g. 0.4): a pixel counts only where the depth
    climbs up the image at most that fraction as fast as the floor's does --
    a face that stands up, not ground rising toward the camera (sun9: a
    mound's near side, low and gentle, as a 'wall' the rover could not pass).

    The floor is a tilted plane in the image, d = a*row + c*col + b: outdoor
    ground slopes sideways and the camera may be rolled, and one line for the
    whole width then calls the high side "nearer than the floor" (2026-12-08
    sunlit runs: soil patches as obstacles). Fitted on the bottom band, twice:
    the second time without the pixels the first fit missed by much (a stone,
    a shadow edge), so they cannot tilt it."""
    h, w = d.shape
    rows = np.arange(h, dtype=np.float32)
    cols = np.arange(w, dtype=np.float32)
    a, c, b = floor_plane(d, floor_rows, horizon)
    line = (a, b + c * (w - 1) / 2.0)
    if a <= 0:                                   # no floor at the bottom: nothing to read
        return np.zeros_like(d, bool), np.full(w, -1.0), line
    base = b + c * cols                          # the plane's offset in each column
    foot = (d - base) / a
    up = foot - rows[:, None]
    if horizon is None:
        mask = (up > gap * h) & (foot > -base / a + far * h)
    else:
        below = np.maximum(foot - horizon, 1e-3)
        mask = (up > np.maximum(0.02 * h, min_height * below)) & (foot > horizon + far * h)
    return _finish(d, mask, foot, a, horizon, steep, min_rows, line)


def floor_plane(d, floor_rows=0.25, horizon=None):
    """(a, c, b): the floor as d = a*row + c*col + b (see obstacles)."""
    h, w = d.shape
    lo = int(h * (1 - floor_rows))
    if horizon is not None:
        # Everything from just under the horizon down, refitted without what
        # misses: a brick lying flat right in front fills the bottom band and
        # the band's fit took it for floor (cal3, 2026-12-08: driven into).
        lo = int(min(max(horizon + 0.08 * h, 0), h * (1 - floor_rows)))
    rr, cc = np.mgrid[lo:h:2, 0:w:2]
    z = d[lo:h:2, 0:w:2].ravel()
    A = np.column_stack((rr.ravel(), cc.ravel(), np.ones(z.size))).astype(np.float64)
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(1 if horizon is None else 3):
        res = np.abs(A @ coef - z)
        keep = res < 2.5 * max(np.median(res), 1e-6)
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    return coef


def _finish(d, mask, foot, a, horizon, steep, min_rows, line):
    h, w = d.shape
    if steep is not None:
        slope = cv2.Sobel(cv2.GaussianBlur(d.astype(np.float32), (5, 5), 0),
                          cv2.CV_32F, 0, 1, ksize=5) / 128.0     # d per row
        mask &= slope < steep * a
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    # Things stand up: at least min_rows tall. A thin band along the far
    # ground's edge (sun4, 2026-12-08: a mound's crest read as a wall across
    # the whole width at 1.1 m) is not; a brick at 1 m is ~30 rows.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((max(3, int(min_rows * h)), 1), np.uint8)) > 0
    feet = np.where(mask.any(0), np.max(np.where(mask, foot, -1.0), axis=0), -1.0)
    if horizon is not None and mask.any():
        feet = refine_feet(d, mask, horizon, feet)
    return mask, np.minimum(feet, h - 1.0), line


def craters(d, horizon, min_depth=0.2, near_rows=0.21, min_area=0.003, near=0.98,
            standing=None, min_floor=0.4):
    """Boxes (u0, v0, u1, v1) in depth pixels of holes in the floor: where the
    ground seen is FARTHER than the floor plane at that row -- the inside of
    a crater, below the level of the ground around it (operator 2026-12-09:
    the camera's one job with the LiDAR on obstacles). By the same similar
    triangles as an obstacle's height, a pixel at ``row`` whose depth matches
    the floor at row f (above it) sees (row - f) / (f - horizon) of the
    camera's height BELOW the floor: ``min_depth`` of that (0.2 x 22 cm =
    4.5 cm). Not accurate, just there or not; the box is the hole's visible
    part, bottom edge the near rim, top edge the far rim (CameraGround's
    crater ring). Blobs under ``min_area`` of the frame are dropped, and the
    bottom ``1 - near`` of the frame (the depth model's edge) is ignored, and
    so is everything less than ``near_rows`` of the height under the horizon
    (with the 2026-12-08 calibration: beyond ~1.3 m, where a few rows are
    tens of cm and the depth model's floor bends)."""
    h, w = d.shape
    # the floor with a slight curve in the row (refine_feet): the straight
    # plane reads far floor as farther than it is -- 'craters' from 1 m to
    # the horizon on every flat indoor frame (cal2: 13 of 15)
    rows_, cols_ = np.mgrid[0:h, 0:w].astype(np.float64)
    zone = rows_ > horizon + 0.08 * h
    if standing is not None:
        # walls and anything standing up are not floor: a cabinet's foot,
        # below the horizon up close, bent the fit and the real floor in
        # front read as a pit (cal2/cal4 facing the cabinet)
        zone &= ~cv2.dilate(standing.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if zone.sum() < min_floor * (rows_ > horizon + 0.08 * h).sum():
        return []                                    # too little floor seen to judge
    r, cc, z = rows_[zone][::3], cols_[zone][::3], d[zone][::3].astype(np.float64)
    A = np.column_stack((r * r, r, cc, np.ones_like(r)))
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(3):
        res = np.abs(A @ coef - z)
        keep = res < 2.5 * max(np.median(res), 1e-6)
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    q, a, c, b = coef
    if a + 2 * q * h * 0.75 <= 0:                     # no floor rising toward the camera
        return []
    fl = q * rows_ ** 2 + a * rows_ + c * cols_ + b  # floor d at each pixel
    slope = 2 * q * rows_ + a                        # floor d per row
    # how many rows up the floor is as far as this pixel: (fl - d) / slope
    down = (fl - d) / np.maximum(slope, 1e-6)
    foot = rows_ - down
    hole = ((down > np.maximum(0.02 * h, min_depth * np.maximum(foot - horizon, 1e-3)))
            & (rows_ > horizon + near_rows * h) & (rows_ < near * h))
    if standing is not None:
        # above anything standing up the camera sees what is BEHIND it --
        # farther than the floor at those rows, a 'pit' every time: out
        lowest = np.where(standing.any(0), h - 1 - np.argmax(standing[::-1], axis=0), -1)
        lowest = np.maximum.reduce([np.roll(lowest, k) for k in range(-4, 5)])   # its sides too
        hole &= rows_ > lowest[None, :]
    hole = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    out = []
    for x, y, bw, bh, area in stats[1:n]:
        if area >= min_area * h * w:
            out.append((int(x), int(y), int(x + bw), int(y + bh)))
    return out


def refine_feet(d, mask, horizon, feet, low=3):
    """Feet from the WHOLE visible floor, not the bottom band alone.

    The band's straight line, carried up to far rows, put bricks at 1 m about
    25 rows too high (1.15-1.29 m; 2026-12-08 calibration frames). Here the
    floor is every pixel below the horizon away from an obstacle, fitted with
    a slight curve in the row (d = q*row^2 + a*row + c*col + b, refitted
    without outliers twice); an obstacle's depth is that of its lowest
    ``low`` mask rows in the column (higher up a column may be something
    farther behind it), and its foot is the first floor row that near.
    Measured: 1 m bricks 404-411 for 404-406, 0.5 m 570 for 548-551 (3 cm
    near: the safe side)."""
    h, w = d.shape
    rows, cols = np.mgrid[0:h, 0:w].astype(np.float64)
    floor = (~cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
             & (rows > horizon + 0.05 * h))
    if floor.sum() < 200:
        return feet
    r, c, z = rows[floor][::3], cols[floor][::3], d[floor][::3].astype(np.float64)
    A = np.column_stack((r * r, r, c, np.ones_like(r)))
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(2):
        res = np.abs(A @ coef - z)
        keep = res < 2.5 * max(np.median(res), 1e-6)
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    q, a, cc, b = coef
    rr = np.arange(h, dtype=np.float64)[:, None]
    fl = q * rr * rr + a * rr + cc * np.arange(w)[None, :] + b          # floor d, h x w
    lowest = np.where(mask.any(0), h - 1 - np.argmax(mask[::-1], axis=0), -1)
    out = feet.copy()
    for u in np.nonzero(lowest >= 0)[0]:
        band = np.arange(max(0, lowest[u] - low), lowest[u] + 1)
        band = band[mask[band, u]]
        objd = float(np.median(d[band, u]))
        ok = np.nonzero((fl[:, u] >= objd) & (rr[:, 0] > horizon))[0]
        out[u] = ok[0] if len(ok) else h - 1.0
    return out


def horizon_pitch(line, h, frame_h, cy, fy):
    """Camera pitch (rad, up +) from the floor line's horizon row, or None."""
    a, b = line
    if a <= 0:
        return None
    v = (-b / a + 0.5) * frame_h / h - 0.5            # horizon row in the frame
    # a horizon above the centre (v < cy) is a camera looking down
    return math.atan2(v - cy, fy)


def boxes(mask, feet, frame_w, frame_h, min_cols=3, jump=0.03):
    """One box per run of neighbouring obstacle columns whose feet are at the
    same distance -- a run is cut where the foot row jumps by more than
    ``jump`` of the height (a near post beside the far wall are two things).
    [(u0, v0, u1, v1)] in frame pixels, from the run's top to its foot."""
    h, w = mask.shape
    sx, sy = frame_w / w, frame_h / h
    out, start = [], None
    for u in range(w + 1):
        hit = u < w and feet[u] >= 0
        if start is not None and (not hit or abs(feet[u] - feet[u - 1]) > jump * h):
            if u - start >= min_cols:
                cols = slice(start, u)
                top = int(np.argmax(mask[:, cols].any(1)))
                out.append((start * sx, top * sy, u * sx, (float(np.median(feet[cols])) + 1) * sy))
            start = None
        if hit and start is None:
            start = u
    return out


def own_box(d, mask, u0, u1, low=3, spread=12):
    """(u0, v0, u1, v1) in depth pixels for the obstacle standing in columns
    u0..u1-1, its own size: per column only the run of mask rows touching its
    lowest one (higher up may be something behind it -- a chair, a cabinet;
    3-brick frame, 2026-12-08: 'heights' of 31-55 cm for 20 cm bricks), and
    the sides widened while the depth half-way up is still the obstacle's,
    nearer than the floor behind it (the mask's edges are trimmed: 10-15 cm
    widths for 17 cm). None if nothing is there."""
    h, w = d.shape
    tops, bottoms, depths = [], [], []
    for u in range(u0, u1):
        rows = np.nonzero(mask[:, u])[0]
        if not len(rows):
            continue
        b = rows.max()
        t = b
        while t - 1 >= 0 and mask[t - 1, u]:
            t -= 1
        tops.append(t)
        bottoms.append(b)
        depths.append(float(np.median(d[max(t, b - low):b + 1, u])))
    if not tops:
        return None
    top, bottom = int(np.median(tops)), int(np.median(bottoms))
    objd = float(np.median(depths))
    # widest of mid-height and just under the top (an I-shaped paver is
    # 10.5 cm at the waist, 17 at the flanges; at the foot the floor beside
    # it is as near as it is, so the bottom flange cannot be told apart)
    a, z = u0, u1
    for row in sorted({(top + bottom) // 2, min(bottom, top + 2)}):
        lo, hi = max(0, row - 1), row + 2
        sides = [d[lo:hi, max(0, u0 - spread):max(1, u0 - spread + 3)],
                 d[lo:hi, min(w - 3, u1 + spread - 3):min(w, u1 + spread)]]
        behind = min(float(np.median(x)) for x in sides if x.size)
        cut = objd - 0.5 * max(objd - behind, 0.0)        # half way to what is behind
        l, r = u0, u1
        while l - 1 >= 0 and u0 - l < spread and d[row, l - 1] >= cut:
            l -= 1
        while r < w and r - u1 < spread and d[row, r] >= cut:
            r += 1
        a, z = min(a, l), max(z, r)
    return a, top, z, bottom


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def merge_boxes(found, foot_tol):
    """One box for pieces of one obstacle: boxes overlapping side to side
    whose feet are within ``foot_tol`` rows (the same distance) are joined --
    own_box's widening let a brick's piece overlap the brick, and the two
    flickered in and out. A brick and the cabinet behind it (other feet)
    stay apart."""
    out = [list(b) for b in sorted(found)]
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if min(a[2], b[2]) > max(a[0], b[0]) and abs(a[3] - b[3]) <= foot_tol:
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del out[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in out]


class BoxSmoother:
    """Steadies boxes from frame to frame (2026-12-08: still scene, boxes
    jumping; 2026-12-09 fuse3: at 0.3 a box the rover drove at stayed ~0.3 m
    too far, so 0.6 -- the new box counts most). Each box is matched to last frame's by overlap and moved only
    ``alpha`` of the way to the new one; a box must be seen ``confirm``
    frames running before it is given out, and is kept ``keep`` frames after
    it was last seen (one missed frame does not drop a brick)."""

    def __init__(self, alpha=0.6, iou_min=0.3, confirm=2, keep=2):
        self.alpha, self.iou_min, self.confirm, self.keep = alpha, iou_min, confirm, keep
        self.tracks = []          # [box, seen in a row, missed in a row]

    def update(self, found):
        used = set()
        for t in self.tracks:
            best, k = 0.0, None
            for i, b in enumerate(found):
                if i not in used and _iou(t[0], b) > best:
                    best, k = _iou(t[0], b), i
            if k is not None and best >= self.iou_min:
                used.add(k)
                t[0] = tuple(o + self.alpha * (n - o) for o, n in zip(t[0], found[k]))
                t[1], t[2] = t[1] + 1, 0
            else:
                t[2] += 1
        self.tracks = [t for t in self.tracks if t[2] <= self.keep]
        self.tracks += [[tuple(b), 1, 0] for i, b in enumerate(found) if i not in used]
        return [t[0] for t in self.tracks if t[1] >= self.confirm]


class DepthDetector:
    """HazardDetector's interface over Depth Anything: ``detect(frame)`` ->
    [('obstacle', 1.0, (u0, v0, u1, v1))], one box per run of obstacle
    columns; ``pitch`` is the camera tilt the last frame's floor line gave."""

    def __init__(self, model_path, width=322, height=182, threads=2, min_height=0.2,
                 steep=0.5, kinds=('obstacle',), crater_depth=0.3):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(model_path, opts,
                                            providers=['CPUExecutionProvider'])
        self.size, self.height = int(width), int(height)
        self.backend = 'onnxruntime depth'
        self.pitch = None
        self.min_height = float(min_height)   # fraction of the camera's height
        self.steep = steep                    # see obstacles(); None = off
        # Temporal steadiness: depth maps averaged (``depth_blend`` of the new
        # one), boxes smoothed and confirmed (BoxSmoother).
        self.depth_blend = 0.8
        self._d = None
        self.smoother = BoxSmoother()
        # what to give out: 'obstacle' (stands up) and/or 'crater' (a hole;
        # craters() -- with the camera's tilt only)
        self.kinds = set(kinds)
        self.crater_depth = float(crater_depth)    # fraction of the camera's height
        # 3 frames running for a crater: two big false ones each side sat in a
        # still scene for 12 s (rep2) and the map keeps what it is given
        self.crater_smoother = BoxSmoother(confirm=3)

    def detect(self, frame, cy=None, fy=690.0, pitch=None):
        """``pitch`` (rad, up +): the camera's tilt, for the height test
        (obstacles' ``horizon``); None = the row-gap test."""
        fh, fw = frame.shape[:2]
        cy = fh / 2.0 if cy is None else cy
        d = depth(self.session, frame, self.size, self.height)
        if self._d is not None and self.depth_blend < 1.0:
            # the model's scale drifts a little per frame: match it first
            d_prev = self._d * (np.median(d) / max(np.median(self._d), 1e-6))
            d = self.depth_blend * d + (1 - self.depth_blend) * d_prev
        self._d = d
        horizon = None
        if pitch is not None:
            v = cy + fy * math.tan(pitch)                 # level horizon, frame rows
            horizon = (v + 0.5) * self.height / fh - 0.5
        mask, feet, line = obstacles(d, horizon=horizon, min_height=self.min_height,
                                     steep=self.steep if horizon is not None else None)
        self.pitch = horizon_pitch(line, self.height, fh, cy, fy)
        found = boxes(mask, feet, fw, fh)
        if horizon is not None:                     # each one's own size (own_box)
            sx, sy = fw / self.size, fh / self.height
            sized = []
            for u0, v0, u1, v1 in found:
                own = own_box(d, mask, int(round(u0 / sx)), int(round(u1 / sx)))
                if own is not None:
                    u0, v0, u1 = own[0] * sx, own[1] * sy, own[2] * sx
                sized.append((u0, v0, u1, v1))      # foot: the floor fit's (refine_feet)
            found = sized
        found = merge_boxes(found, 0.04 * fh)
        if self.smoother is not None:
            found = self.smoother.update(found)
        out = [('obstacle', 1.0, b) for b in found] if 'obstacle' in self.kinds else []
        if 'crater' in self.kinds and horizon is not None:
            sx, sy = fw / self.size, fh / self.height
            holes = [(u0 * sx, v0 * sy, u1 * sx, v1 * sy) for u0, v0, u1, v1 in
                     craters(d, horizon, min_depth=self.crater_depth, min_area=0.01,
                             standing=mask)]
            out += [('crater', 1.0, b) for b in self.crater_smoother.update(holes)]
        return out


def _self_check():
    """A synthetic floor (d linear in the row) with a box standing on it."""
    h, w = 182, 322
    rows = np.arange(h, dtype=np.float32)[:, None]
    d = np.repeat(0.05 * rows - 3.0, w, axis=1)        # floor; horizon at row 60
    d[90:130, 100:140] = 0.05 * 130 - 3.0               # a box whose foot is row 130
    mask, feet, line = obstacles(d)
    assert mask[95:118, 105:135].all() and not mask[150:, :].any()   # the last gap rows count as floor
    assert abs(feet[120] - 130) < 1 and feet[20] == -1
    (u0, v0, u1, v1), = boxes(mask, feet, 1280, 720)
    far = feet.copy()
    far[100:120] = 60.0                                  # the left part much farther
    assert len(boxes(mask, far, 1280, 720)) == 2
    assert abs(u0 - 100 * 1280 / w) < 20 and abs(v1 - 131 * 720 / h) < 8
    assert abs(math.degrees(horizon_pitch(line, h, 720, 360, 690)) + 10.1) < 0.5   # row 60 of 182 = 237 of 720: looking down
    # a floor sloping sideways (left side nearer) is still floor, not an obstacle
    cols = np.arange(w, dtype=np.float32)[None, :]
    tilted = 0.05 * rows - 3.0 + 0.004 * (w / 2 - cols)
    mask2, feet2, _ = obstacles(tilted)
    assert not mask2.any() and (feet2 == -1).all()
    # a thin band across the width (a far crest) is not an obstacle
    band = 0.05 * rows - 3.0 + np.zeros((1, w))
    band[70:74, :] = 0.05 * 140 - 3.0
    assert not obstacles(band)[0].any()
    # the height test: a box 30 % of the camera height up is found, a 10 % bump
    # near the bottom is not (the row-gap test takes it: 16 rows > 9)
    hz = 60.0
    tall = 0.05 * rows - 3.0 + np.zeros((1, w))
    tall[110:150, 100:140] = 0.05 * 150 - 3.0            # foot 150: 30 % = 27 rows up
    bump = 0.05 * rows - 3.0 + np.zeros((1, w))
    bump[160:178, 100:140] = 0.05 * 178 - 3.0            # foot 178: up to 18 rows = 15 %
    assert obstacles(tall, horizon=hz)[0][125:145, 105:135].any()
    assert not obstacles(bump, horizon=hz)[0].any() and obstacles(bump)[0].any()


def _crater_check():
    h, w = 182, 322
    rows = np.arange(h, dtype=np.float32)[:, None]
    floor = 0.05 * rows - 3.0 + np.zeros((1, w))           # horizon at row 60
    assert craters(floor, 60.0) == []                       # flat: nothing
    hole = floor.copy()
    hole[120:140, 100:160] = 0.05 * 100 - 3.0               # as far as row 100: a pit
    (u0, v0, u1, v1), = craters(hole, 60.0)
    assert abs(u0 - 100) <= 2 and abs(u1 - 160) <= 2 and 118 <= v0 <= 122 and 138 <= v1 <= 141
    shallow = floor.copy()
    shallow[120:140, 100:160] -= 0.05 * 3                   # 3 rows: ~5 % of 22 cm deep
    assert craters(shallow, 60.0) == []


def _smoother_check():
    assert merge_boxes([(0, 0, 10, 100), (8, 0, 20, 102), (5, 0, 15, 60)], 5) ==         [(0, 0, 20, 102), (5, 0, 15, 60)]                    # same feet joined, the far one not
    sm = BoxSmoother(alpha=0.5, confirm=2, keep=1)
    assert sm.update([(0, 0, 10, 10)]) == []                 # one frame: not yet
    assert sm.update([(2, 0, 12, 10)]) == [(1.0, 0.0, 11.0, 10.0)]   # half way
    assert sm.update([]) == [(1.0, 0.0, 11.0, 10.0)]         # one miss: kept
    assert sm.update([]) == []                               # two: gone
    assert sm.update([(50, 50, 60, 60)]) == []               # a one-off never shows


if __name__ == '__main__':
    _crater_check()
    _smoother_check()
    _self_check()
    print('self-check ok')

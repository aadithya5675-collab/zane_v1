"""Run one stage-1 episode and score it as the judges would.

    python sim/run.py                         # random rock field, seed 0
    python sim/run.py --seed 7 --video out.mp4 --plot out.png
    python sim/run.py --layout diagram        # the rules' reference drawing
    python sim/run.py --viewer                # watch it live in MuJoCo

Each episode randomises what a real run would: the rock field (3-7 rocks in
the obstacle zone, 30-40 cm), the start pose and heading in the starting
zone, the sand's furrows and mounds, the gyro's residual bias, the battery
(top speed +/-10 %) and a left/right motor mismatch (+/-5 %). The rover's
estimator knows none of those.
"""
import argparse
import math
import time

import cv2
import numpy as np

from arena import (LENGTH, WIDTH, Layout, default_markers, diagram_boulders,
                   random_boulders, random_start)
from autonomy import (DONE, DUMP, EXCAVATE, FAILED, LOCALIZE, TO_DUMP,
                      TO_EXCAVATION, Stage1)
from drive import Esc
from perception import MarkerLocalizer
from world import World

#: BGR, as OpenCV draws.
PHASE_COLOURS = {LOCALIZE: (150, 150, 150), TO_EXCAVATION: (200, 110, 30),
                 EXCAVATE: (200, 60, 200), TO_DUMP: (40, 160, 40),
                 DUMP: (30, 30, 200), DONE: (0, 0, 0), FAILED: (0, 0, 255)}


class Episode:
    """Everything that happened in one run."""

    def __init__(self):
        """Empty record."""
        self.truth, self.estimate, self.phases = [], [], []
        self.arrivals = []          # (phase, time, true pose, est pose, ok)
        self.touched, self.wall_hits, self.flipped = 0, 0, False
        self.min_clearance = float('inf')
        self.time = 0.0
        self.outcome = ''
        self.fixes = self.rejected = 0
        self.wall_seconds = 0.0

    @property
    def penalty(self):
        """Rule deductions: -30 per rock touched, -50 per wall contact."""
        return 30 * self.touched + 50 * self.wall_hits

    def summary(self):
        """One line."""
        legs = ' '.join(f'{p}@{t:.0f}s{"" if ok else "(FALSE)"}'
                        for p, t, _, _, ok in self.arrivals)
        return (f'{self.outcome:8s} t={self.time:5.0f}s  rocks={self.touched} '
                f'walls={self.wall_hits} penalty=-{self.penalty:<3d} '
                f'clear={self.min_clearance:+.2f}m fixes={self.fixes} | {legs}')


def true_arrival_ok(phase, pose, layout, half_length=0.26):
    """Did the rover REALLY get there, whatever it believed?"""
    x, y, _ = pose
    if phase == EXCAVATE:
        return x - half_length >= layout.excavation.x_min
    if phase == DUMP:
        return layout.berm.contains(x, y)
    return True


def run_episode(seed=0, layout_kind='random', max_time=600.0, cycles=2,
                fence=True, video=None, plot=None, viewer=False,
                top_speed=0.25, verbose=False, boulder_heights=(0.20, 0.40)):
    """Simulate one run and return its Episode record."""
    rng = np.random.default_rng(seed)
    layout = Layout()
    markers = default_markers()
    start = random_start(rng, layout)
    if layout_kind == 'diagram':
        boulders = diagram_boulders()
    else:
        boulders = random_boulders(rng, min_height=boulder_heights[0],
                                   max_height=boulder_heights[1])
    world = World(boulders, markers, start, seed=seed)
    # The real motors: battery state and a mismatched pair, unknown to the
    # rover's own ESC model.
    battery = float(rng.uniform(0.9, 1.1))
    truth_esc = Esc(top_speed=top_speed * battery,
                    left_scale=float(rng.uniform(0.95, 1.05)),
                    right_scale=float(rng.uniform(0.95, 1.05)))
    localizer = MarkerLocalizer(markers, world.camera_intrinsics(),
                                world.camera_mount(), seed=seed)
    ctl = Stage1(localizer, layout, cycles=cycles, fence=fence)
    ep = Episode()
    lidar = world.lidar

    writer = None
    if video:
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*'mp4v'), 15,
                                 (960, 720))
    handle = None
    if viewer:
        import mujoco.viewer
        handle = mujoco.viewer.launch_passive(world.model, world.data)

    wall_start = time.time()
    dt, sub = 0.1, 5
    frame_every, since_frame = 0.2, 1e9
    last_phase = ctl.phase
    while world.time < max_time and not ctl.finished:
        ranges, _ = lidar.scan(world.data)
        scan = (ranges, lidar.angle_min, lidar.increment, lidar.range_min,
                lidar.range_max)
        v, w = ctl.tick(scan, world.gyro.yaw, dt,
                        camera=lambda: world.camera_image())
        for _ in range(sub):
            left, right = truth_esc.update(v, w, dt / sub)
            world.step(left, right, dt / sub)
            world.gyro.update(world.data, dt / sub)

        truth = world.pose()
        ep.truth.append(truth)
        est = (ctl.estimator.pose(world.gyro.yaw)
               if ctl.estimator.localized else None)
        ep.estimate.append(est)
        ep.phases.append(ctl.phase)
        ep.min_clearance = min(ep.min_clearance, world.clearance_to_boulders())
        if ctl.phase != last_phase:
            if ctl.phase in (EXCAVATE, DUMP):
                ok = true_arrival_ok(ctl.phase, truth, layout)
                ep.arrivals.append((ctl.phase, world.time, truth, est, ok))
            if verbose:
                err = ('' if est is None else
                       f' est err {math.hypot(est[0] - truth[0], est[1] - truth[1]):.2f}m')
                print(f'  {world.time:6.1f}s  {last_phase} -> {ctl.phase}  '
                      f'true ({truth[0]:.2f}, {truth[1]:.2f}){err}')
            last_phase = ctl.phase
        if world.tilt() > 0.8:
            ep.flipped = True
            break
        if handle is not None:
            handle.sync()
            time.sleep(max(0.0, dt / 4))
        since_frame += dt
        if writer is not None and since_frame >= frame_every:
            since_frame = 0.0
            writer.write(compose_frame(world, ctl, ep, truth, est))

    ep.time = world.time
    ep.touched = len(world.touched_boulders)
    ep.wall_hits = world.wall_hits
    ep.fixes = ctl.estimator.fixes
    ep.rejected = ctl.estimator.rejected
    ep.wall_seconds = time.time() - wall_start
    if ep.flipped:
        ep.outcome = 'FLIPPED'
    elif ctl.phase == DONE:
        ep.outcome = 'DONE' if all(a[4] for a in ep.arrivals) else 'FALSE-ARR'
    elif ctl.phase == FAILED:
        ep.outcome = 'NO-FIX'
    else:
        ep.outcome = 'TIMEOUT'
    ep.boulders, ep.start, ep.layout = boulders, start, layout
    ep.fix_log = ctl.fix_log
    if writer is not None:
        writer.release()
    if plot:
        cv2.imwrite(plot, draw_plot(ep))
    if handle is not None:
        handle.close()
    world.close()
    return ep


def compose_frame(world, ctl, ep, truth, est):
    """Overview camera with the webcam inset and a status line."""
    frame = world.render('overview', (960, 720))[:, :, ::-1].copy()
    cam = world.camera_image()[:, :, ::-1]
    corners, ids = ctl.localizer.last_detections
    cam = cam.copy()
    if ids is not None and len(ids):
        cv2.aruco.drawDetectedMarkers(cam, corners, ids)
    inset = cv2.resize(cam, (320, 240))
    frame[470:710, 630:950] = inset
    cv2.rectangle(frame, (630, 470), (950, 710), (255, 255, 255), 2)
    cv2.putText(frame, 'webcam', (638, 490), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)
    err = ('--' if est is None
           else f'{math.hypot(est[0] - truth[0], est[1] - truth[1]):.2f} m')
    decision = ctl.last_decision
    act = '' if decision is None else f'{decision.state}/{decision.action}'
    lines = [f't {world.time:5.1f}s  {ctl.phase}  cycle {ctl.cycles_done}/{ctl.cycles}',
             f'planner {act}',
             f'position error {err}   fixes {ctl.estimator.fixes}',
             f'rocks touched {len(world.touched_boulders)}   wall hits {world.wall_hits}']
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (0, 0, 0), 3)
        cv2.putText(frame, text, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (255, 255, 255), 1)
    return frame


def draw_plot(ep, scale=100, margin=40):
    """Top-down: zones, rocks, markers, true path and believed path."""
    w, h = int(LENGTH * scale + 2 * margin), int(WIDTH * scale + 2 * margin) + 60
    img = np.full((h, w, 3), 250, np.uint8)

    def px(x, y):
        return (int(margin + x * scale), int(margin + (WIDTH - y) * scale))

    for zone in ep.layout.zones + [ep.layout.berm]:
        colour = tuple(int(255 * c) for c in zone.rgba[2::-1])
        cv2.rectangle(img, px(zone.x_min, zone.y_max), px(zone.x_max, zone.y_min),
                      colour, -1 if zone.name != 'berm' else 2)
    cv2.rectangle(img, px(0, WIDTH), px(LENGTH, 0), (140, 110, 60), 3)
    for i, b in enumerate(ep.boulders):
        cv2.circle(img, px(b.x, b.y), int(b.radius * scale), (90, 90, 90), -1)
    for m in default_markers():
        cv2.circle(img, px(m.x, m.y), 7, (0, 0, 0), -1)
        cv2.putText(img, f'M{m.id}', px(m.x + (0.08 if m.x < 1 else -0.35), m.y + 0.1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for a, b in zip(ep.estimate, ep.estimate[1:]):
        if a is not None and b is not None:
            cv2.line(img, px(a[0], a[1]), px(b[0], b[1]), (0, 140, 255), 1)
    for a, b, phase in zip(ep.truth, ep.truth[1:], ep.phases[1:]):
        cv2.line(img, px(a[0], a[1]), px(b[0], b[1]), PHASE_COLOURS[phase], 2)
    for _, fix, used in ep.fix_log:
        cv2.circle(img, px(fix.x, fix.y), 3, (0, 180, 0) if used else (0, 0, 255), -1)
    x, y, yaw = ep.start
    cv2.arrowedLine(img, px(x, y), px(x + 0.4 * math.cos(yaw), y + 0.4 * math.sin(yaw)),
                    (0, 0, 0), 2, tipLength=0.3)
    cv2.putText(img, ep.summary()[:120], (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 0, 0), 1)
    cv2.putText(img, 'thick = true path (blue out, green home); thin orange = '
                'what the rover believed; dots = marker fixes',
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    return img


def main():
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--layout', choices=['random', 'diagram'], default='random')
    parser.add_argument('--cycles', type=int, default=2)
    parser.add_argument('--max-time', type=float, default=600.0)
    parser.add_argument('--no-fence', action='store_true',
                        help='drop the virtual fence (the rover then has '
                             'nothing keeping it off the glass)')
    parser.add_argument('--top-speed', type=float, default=0.25,
                        help='measured wheel surface speed at max_forward_duty')
    parser.add_argument('--video')
    parser.add_argument('--plot')
    parser.add_argument('--viewer', action='store_true')
    args = parser.parse_args()
    ep = run_episode(args.seed, args.layout, args.max_time, args.cycles,
                     fence=not args.no_fence, video=args.video, plot=args.plot,
                     viewer=args.viewer, top_speed=args.top_speed, verbose=True)
    print(ep.summary())
    print(f'(simulated {ep.time:.0f}s in {ep.wall_seconds:.0f}s)')


if __name__ == '__main__':
    main()

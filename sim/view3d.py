"""Open the 3D arena in MuJoCo's viewer and drive the rover by hand.

Every launch lays new sand and a new random rock field; the seed is printed
(and shown on screen) so a field can be brought back with --seed.

    python sim/view3d.py                     # new random arena
    python sim/view3d.py --seed 1234         # that arena again
    python sim/view3d.py --plain             # no zone lines sprayed on the sand
    python sim/view3d.py --snapshot out.png  # render views to a file, no window

KEYS (in the viewer window)
    Up / Down        faster / slower (forward is the bucket end; below zero reverses)
    Left / Right     turn left / right
    End              stop
    Insert / Delete  bucket curl up / tip down, 15 deg a press
    Home             bucket to the digging pose (0 deg)
    Page Up          bucket to the carrying pose (+65 deg)
    Page Down        bucket to the dumping pose (-110 deg)
MuJoCo's own keys still work: Space pauses, Backspace resets, [ and ] cycle
the cameras (front webcam, chase, bucket_side, overview, ...), double-click a
body then Ctrl+right-drag to push it.
"""
import argparse
import math
import os
import sys
import time

import cv2
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arena3d import TOP_SPEED, Arena3D  # noqa: E402

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269
KEY_INSERT, KEY_DELETE = 260, 261

CARRY = math.radians(65.0)
DUMP = math.radians(-110.0)


class Pilot:
    """Latched keyboard commands: each press steps a setpoint."""

    def __init__(self):
        """Start stopped, bucket carried."""
        self.v = 0.0
        self.w = 0.0
        self.bucket = CARRY

    def key(self, code):
        """Handle one key press from the viewer thread."""
        if code == KEY_UP:
            self.v = min(self.v + 0.05, TOP_SPEED)
        elif code == KEY_DOWN:
            self.v = max(self.v - 0.05, -TOP_SPEED)
        elif code == KEY_LEFT:
            self.w = min(self.w + 0.25, 1.5)
        elif code == KEY_RIGHT:
            self.w = max(self.w - 0.25, -1.5)
        elif code == KEY_END:
            self.v = self.w = 0.0
        elif code == KEY_INSERT:
            self.bucket = min(self.bucket + math.radians(15), 2.1)
        elif code == KEY_DELETE:
            self.bucket = max(self.bucket - math.radians(15), -2.1)
        elif code == KEY_HOME:
            self.bucket = 0.0
        elif code == KEY_PAGE_UP:
            self.bucket = CARRY
        elif code == KEY_PAGE_DOWN:
            self.bucket = DUMP


def hud(arena, pilot):
    """The status panel's two columns."""
    x, y, yaw = arena.pose()
    litres, kg = arena.bucket_load()
    rows = [
        ('seed', str(arena.seed)),
        ('time', f'{arena.time:6.1f} s'),
        ('position', f'({x:.2f}, {y:.2f}) m  {math.degrees(yaw):+.0f} deg'),
        ('zone', arena.layout.zone_at(x, y)),
        ('command', f'{pilot.v:+.2f} m/s  {pilot.w:+.2f} rad/s'),
        ('bucket', f'{math.degrees(arena.bucket_angle):+.0f} deg '
                   f'(target {math.degrees(pilot.bucket):+.0f})'),
        ('in bucket', f'{litres:.2f} L  {kg:.2f} kg'),
        ('berm', f'{arena.berm_volume():.2f} L in target'),
        ('rocks hit', str(len(arena.touched_rocks))),
        ('wall hits', str(arena.wall_hits)),
    ]
    return '\n'.join(k for k, _ in rows), '\n'.join(v for _, v in rows)


def snapshot(arena, path, width=960, height=540):
    """Render a contact sheet of the arena from several cameras."""
    r = arena.renderer(width, height)
    names = ('corner', 'overview', 'chase', 'front', 'excavation', 'bucket_side')
    frames = []
    for name in names:
        im = r.frame(name).copy()
        cv2.putText(im, name, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        frames.append(im)
    r.close()
    sheet = np.vstack([np.hstack(frames[i:i + 2]) for i in range(0, len(frames), 2)])
    cv2.imwrite(path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f'wrote {path}')


def main():
    """Build an arena and either render it or open the viewer."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=None, help='repeat an arena')
    parser.add_argument('--plain', action='store_true', help='no zone markings on the sand')
    parser.add_argument('--snapshot', metavar='PNG', help='render views to a file and exit')
    args = parser.parse_args()

    t0 = time.perf_counter()
    arena = Arena3D(seed=args.seed, markings=not args.plain)
    print(f'arena seed {arena.seed}: {len(arena.rocks)} rocks, {len(arena.piles)} sand heaps '
          f'(built in {time.perf_counter() - t0:.1f} s)')
    for rock in arena.rocks:
        print('  ', rock)
    pilot = Pilot()
    arena.set_bucket(pilot.bucket)
    arena.advance(0.5)

    if args.snapshot:
        snapshot(arena, args.snapshot)
        return

    import mujoco.viewer
    m, d = arena.model, arena.data
    with mujoco.viewer.launch_passive(m, d, key_callback=pilot.key) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[:] = 1
            viewer.opt.geomgroup[5] = 0          # bucket collision shapes
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = (3.2, 3.0, 0.0)
            viewer.cam.distance = 5.5
            viewer.cam.azimuth = -135.0
            viewer.cam.elevation = -30.0
        frame = 1.0 / 60.0
        last_upload = 0.0
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                arena.drive(pilot.v, pilot.w)
                arena.set_bucket(pilot.bucket)
                arena.advance(frame)
            now = time.perf_counter()
            if arena.terrain.dirty and now - last_upload > 0.05:
                viewer.update_hfield(arena.hfield)
                arena.terrain.dirty = False
                last_upload = now
            left, right = hud(arena, pilot)
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                              mujoco.mjtGridPos.mjGRID_TOPRIGHT, left, right))
            viewer.sync()
            spare = frame - (time.perf_counter() - start)
            if spare > 0:
                time.sleep(spare)


if __name__ == '__main__':
    main()

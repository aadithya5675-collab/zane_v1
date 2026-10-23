"""Open the 3D arena in MuJoCo's viewer and drive the rover by hand.

Every launch lays new sand and a new random rock field; the seed is printed
(and shown on screen) so a field can be brought back with --seed.

    python sim/view3d.py                     # new random arena
    python sim/view3d.py --seed 1234         # that arena again
    python sim/view3d.py --lite              # Raspberry Pi 5 settings
    python sim/view3d.py --plain             # no zone lines sprayed on the sand
    python sim/view3d.py --cells 3           # a 3S pack instead of 6S
    python sim/view3d.py --snapshot out.png  # render views to a file, no window

KEYS (in the viewer window) -- the arrows work the ESC like a transmitter:
    Up / Down        throttle up / down, 2 % of full a press (both channels)
    Left / Right     steer: shift throttle between the channels
    End              throttle to neutral (the ESC brakes)
    Insert / Delete  bucket curl up / tip down, 15 deg a press
    Home             bucket to the digging pose (0 deg)
    Page Up          bucket to the carrying pose (+65 deg)
    Page Down        bucket to the dumping pose (-110 deg)
MuJoCo's own keys still work: Space pauses, [ and ] cycle the cameras
(front webcam, chase, bucket_side, overview, ...), double-click a body then
Ctrl+right-drag to push it.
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
from arena3d import CARRY, PAYLOAD_TARGET_KG, Arena3D  # noqa: E402

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269
KEY_INSERT, KEY_DELETE = 260, 261

DUMP = math.radians(-110.0)


class Pilot:
    """Latched keyboard commands: each press steps a setpoint."""

    def __init__(self):
        """Start at neutral, bucket carried."""
        self.throttle = 0.0
        self.steer = 0.0
        self.bucket = CARRY

    def key(self, code):
        """Handle one key press from the viewer thread."""
        if code == KEY_UP:
            self.throttle = min(self.throttle + 0.02, 1.0)
        elif code == KEY_DOWN:
            self.throttle = max(self.throttle - 0.02, -1.0)
        elif code == KEY_LEFT:
            self.steer = min(self.steer + 0.02, 0.5)
        elif code == KEY_RIGHT:
            self.steer = max(self.steer - 0.02, -0.5)
        elif code == KEY_END:
            self.throttle = self.steer = 0.0
        elif code == KEY_INSERT:
            self.bucket = min(self.bucket + math.radians(15), math.radians(135))
        elif code == KEY_DELETE:
            self.bucket = max(self.bucket - math.radians(15), math.radians(-135))
        elif code == KEY_HOME:
            self.bucket = 0.0
        elif code == KEY_PAGE_UP:
            self.bucket = CARRY
        elif code == KEY_PAGE_DOWN:
            self.bucket = DUMP

    def channels(self):
        """(left, right) throttle."""
        return self.throttle - self.steer, self.throttle + self.steer


def hud(arena, pilot):
    """The status panel's two columns."""
    x, y, yaw = arena.pose()
    litres, kg = arena.bucket_load()
    p = arena.power_report()
    slip = np.mean([w['slip'] for w in arena.wheel])
    sink = np.mean([w['sinkage'] for w in arena.wheel]) * 1000
    rows = [
        ('seed', str(arena.seed)),
        ('time', f'{arena.time:6.1f} s'),
        ('position', f'({x:.2f}, {y:.2f}) m  {math.degrees(yaw):+.0f} deg'),
        ('zone', arena.layout.zone_at(x, y)),
        ('speed', f'{arena.speed():+.2f} m/s  slip {slip:+.2f}  sink {sink:.0f} mm'),
        ('throttle', f'L {pilot.channels()[0]:+.2f}  R {pilot.channels()[1]:+.2f}  '
                     f'(duty {arena.duty[0]:.2f} / {arena.duty[1]:.2f} %)'),
        ('battery', f'{p["volts"]:.1f} V  {p["amps"]:.1f} A  {p["soc"] * 100:.0f} %  '
                    f'{p["wh"]:.2f} Wh used'),
        ('motors', ' '.join(f'{a:.1f}' for a in p['motor_amps']) + ' A'),
        ('servo', f'{math.degrees(arena.bucket_angle):+.0f} deg (target '
                  f'{math.degrees(pilot.bucket):+.0f})  {abs(p["servo_torque"]):.2f} N m '
                  f'= {p["servo_use"] * 100:.0f} % of 60 kg-cm'),
        ('payload', f'{kg:.2f} kg of {PAYLOAD_TARGET_KG:.1f} kg  ({litres:.2f} L M-sand)'),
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
    parser.add_argument('--lite', action='store_true', help='Raspberry Pi 5 settings')
    parser.add_argument('--plain', action='store_true', help='no zone markings on the sand')
    parser.add_argument('--cells', type=int, default=6, help='LiPo cells (default 6S)')
    parser.add_argument('--rock', choices=('granite', 'basalt'), default='granite',
                        help='what the M-sand was crushed from')
    parser.add_argument('--snapshot', metavar='PNG', help='render views to a file and exit')
    args = parser.parse_args()

    t0 = time.perf_counter()
    arena = Arena3D(seed=args.seed, markings=not args.plain,
                    quality='lite' if args.lite else 'high', cells=args.cells, rock=args.rock)
    print(f'arena seed {arena.seed}: {len(arena.rocks)} rocks, {len(arena.piles)} sand heaps, '
          f'{arena.quality} quality (built in {time.perf_counter() - t0:.1f} s)', flush=True)
    for rock in arena.rocks:
        print('  ', rock)
    pilot = Pilot()
    arena.set_bucket(pilot.bucket)
    arena.advance(0.3)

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
                arena.set_throttle(*pilot.channels())
                arena.set_bucket(pilot.bucket)
                arena.advance(frame)
            viewer.update_mesh(arena.chip_mesh)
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

"""Drive the 3D arena with Unreal Engine drawing it.

The physics runs here, exactly as in view3d.py; Unreal (sim/unreal/ZaneArena)
draws the arena photoreal and sends the keys back. See sim/unreal/README.md
for building the Unreal side once.

    python sim/view_unreal.py                 # new random arena, opens Unreal
    python sim/view_unreal.py --seed 1234     # that arena again
    python sim/view_unreal.py --no-launch     # Unreal is already open
    python sim/view_unreal.py --cells 3       # a 3S pack instead of 6S
    python sim/view_unreal.py --rock basalt   # M-sand crushed from basalt, not granite
    python sim/view_unreal.py --start 6.8,2.3,0   # the rover at x, y (m), yaw (deg)
    python sim/view_unreal.py --seed 42 --start 7.15,3.19,0 --demo   # a scripted dig cycle

KEYS (in the Unreal window), GTA-style and held (driver.py):
    W / S      throttle; S brakes while rolling, then reverses
    A / D      steer (skid: standing still it pivots)
    Shift      precision        Space   handbrake
    R / F      curl / tip the bucket      1 / 2 / 3   dig / carry / dump
    V          camera: chase, far chase, the rover's webcam, overview
    mouse      look around (the camera swings back behind when you drive)
    C          look behind      F4  free fly (W A S D Q E)
    Esc        pause            N   a new random arena
    H          detail panel     F1  the controls card      F10 quit
The arrow keys drive too.
"""
import argparse
import glob
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arena3d import PAYLOAD_TARGET_KG, Arena3D  # noqa: E402
from driver import MODES, Driver  # noqa: E402
from unreal_link import SCENE_DIR, Link, export_scene  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.join(HERE, 'unreal', 'ZaneArena', 'ZaneArena.uproject')
PACKAGED = os.path.join(HERE, 'unreal', 'ZaneArena', 'Packaged', 'Windows', 'ZaneArena.exe')
KEY_PAUSE, KEY_NEW = 80, 78
KEY_PRESETS = {49: 1, 50: 2, 51: 3, 268: 1, 266: 2, 267: 3}   # 1 2 3, Home PgUp PgDn
KEY_NUDGE = {260: 15.0, 261: -15.0}                            # Insert, Delete
STALE = 0.3          # s without a fresh frame of keys from Unreal: let go of them

#: --demo: a dig cycle played through the same Driver as the keys, for a
#: first look (start the rover facing a heap: --seed 42 --start 7.15,3.19,0).
#: From each time (s): drive, steer, bucket, handbrake, precise, bucket preset.
DEMO = (
    (0.0, 0, 0, 0, True, False, 1),       # bucket down to dig
    (1.0, 1, 0, 0, False, False, None),   # drive into the heap
    (4.0, 0, 0, 0, True, False, 2),       # stop, curl to carry
    (5.6, -1, 0, 0, False, False, None),  # back out
    (7.2, 0, 1, 0, False, False, None),   # pivot left
    (8.8, 1, 0, 0, False, False, None),   # drive on
    (11.0, 0, 0, 0, True, False, 3),      # stop and dump
    (14.0, 0, 0, 0, False, False, None),  # over to you
)


def find_editor(explicit=None):
    """UnrealEditor.exe: --engine, then $ZANE_UE_EDITOR, then the newest
    launcher install."""
    for path in (explicit, os.environ.get('ZANE_UE_EDITOR')):
        if path and os.path.exists(path):
            return path
    found = sorted(glob.glob(r'C:\Program Files\Epic Games\UE_5.*\Engine\Binaries'
                             r'\Win64\UnrealEditor.exe'))
    return found[-1] if found else None


def launch(editor):
    """Start the renderer: the packaged game if built, else the editor in
    game mode (needs the C++ module compiled once, see the README)."""
    size = ['-windowed', '-ResX=1600', '-ResY=900']
    if os.path.exists(PACKAGED):
        return subprocess.Popen([PACKAGED] + size)
    if editor is None:
        sys.exit('Unreal Engine not found: install UE 5.8, or pass --engine '
                 'path\\to\\UnrealEditor.exe, or start it yourself and use --no-launch')
    return subprocess.Popen([editor, PROJECT, '-game'] + size)


def build(args, seed):
    """A fresh arena and driver, settled."""
    t0 = time.perf_counter()
    start = None
    if args.start:
        x, y, yaw = (float(v) for v in args.start.split(','))
        start = (x, y, math.radians(yaw))
    arena = Arena3D(seed=seed, start=start, markings=not args.plain,
                    quality='lite' if args.lite else 'high', cells=args.cells, rock=args.rock)
    driver = Driver(arena.profile, limits=arena.servo.limits)
    arena.set_bucket(driver.bucket)
    arena.advance(0.3)
    export_scene(arena, SCENE_DIR, markings=not args.plain)
    print(f'arena seed {arena.seed}: {len(arena.rocks)} rocks, {len(arena.piles)} sand heaps '
          f'(built and exported in {time.perf_counter() - t0:.1f} s)', flush=True)
    return arena, driver


def panel(arena, driver, sim_rate, paused):
    """The detail panel's rows, 'label<TAB>value'."""
    x, y, yaw = arena.pose()
    litres, kg = arena.bucket_load()
    p = arena.power_report()
    slip = np.mean([w['slip'] for w in arena.wheel])
    sink = np.mean([w['sinkage'] for w in arena.wheel]) * 1000
    rows = [
        ('seed', str(arena.seed)),
        ('sand', f'M-sand from {arena.soil.rock}, Zone II (FM '
                 f'{arena.soil.grading.fineness_modulus:.2f}), grains < 4.75 mm'),
        ('time', f'{arena.time:6.1f} s   ({sim_rate:.2f}x real time)'),
        ('position', f'({x:.2f}, {y:.2f}) m  {math.degrees(yaw):+.0f} deg'),
        ('zone', arena.layout.zone_at(x, y)),
        ('ground', f'slip {slip:+.2f}  sink {sink:.0f} mm  thrown {arena.thrown}'),
        ('drive', f'{"paused" if paused else driver.mode}  demand L {driver.left:+.2f} R {driver.right:+.2f}'),
        ('PWM', f'{arena.duty[0]:.2f} / {arena.duty[1]:.2f} %'),
        ('battery', f'{p["volts"]:.1f} V  {p["amps"]:.1f} A  {p["soc"] * 100:.0f} %  {p["wh"]:.2f} Wh'),
        ('motors', ' '.join(f'{a:.1f}' for a in p['motor_amps']) + ' A'),
        ('servo', f'{math.degrees(arena.bucket_angle):+.0f} deg (target '
                  f'{math.degrees(driver.bucket):+.0f})  {p["servo_use"] * 100:.0f} % of 60 kg-cm'),
        ('payload', f'{kg:.2f} kg of {PAYLOAD_TARGET_KG:.1f} kg  ({litres:.2f} L)'),
        ('berm', f'{arena.berm_volume():.2f} L in target'),
        ('hits', f'rocks {len(arena.touched_rocks)}  walls {arena.wall_hits}'),
    ]
    return '\n'.join(f'{k}\t{v}' for k, v in rows), kg, p, slip, sink


def main():
    """Run the physics and feed the renderer until its window closes."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=None, help='repeat an arena')
    parser.add_argument('--lite', action='store_true', help='fewer, larger particles')
    parser.add_argument('--plain', action='store_true', help='no zone markings on the sand')
    parser.add_argument('--cells', type=int, default=6, help='LiPo cells (default 6S)')
    parser.add_argument('--rock', choices=('granite', 'basalt'), default='granite',
                        help='what the M-sand was crushed from')
    parser.add_argument('--start', help='rover start "x,y,yaw_deg" (default: the start zone)')
    parser.add_argument('--engine', help='path to UnrealEditor.exe')
    parser.add_argument('--no-launch', action='store_true', help='Unreal is already running')
    parser.add_argument('--demo', action='store_true', help='play a scripted dig cycle first')
    args = parser.parse_args()

    try:
        link = Link()
    except RuntimeError as e:
        sys.exit(str(e))
    arena, driver = build(args, args.seed)
    link.publish_scene(arena, SCENE_DIR)
    proc = None if args.no_launch else launch(find_editor(args.engine))
    frame, paused = 1.0 / 60.0, False
    last_seq, last_fresh, sim_rate = None, 0.0, 1.0
    demo = list(DEMO) if args.demo else []
    demo_keys, demo_t0 = None, None
    try:
        while proc is None or proc.poll() is None:
            start = time.perf_counter()
            fresh = link.take_command() == 1
            for code in link.pressed():
                if code == KEY_PAUSE:
                    paused = not paused
                elif code == KEY_NEW:
                    fresh = True
                elif code in KEY_PRESETS:
                    driver.preset(KEY_PRESETS[code])
                elif code in KEY_NUDGE:
                    driver.nudge_bucket(KEY_NUDGE[code])
            if fresh:
                arena, driver = build(args, None)
                link.publish_scene(arena, SCENE_DIR)
            seq, drive, steer, bucket, handbrake, precise = link.held()
            stale = False
            if seq != last_seq:
                last_seq, last_fresh = seq, start
            elif start - last_fresh > STALE:
                stale = True
                # Unreal has stopped sending (closed, or hung): a real
                # transmitter out of range fails safe to neutral.
                drive = steer = bucket = 0.0
                handbrake = True
            if demo or demo_keys:
                if not stale and (drive or steer or bucket or handbrake or precise):
                    demo, demo_keys = [], None          # a key: the driver takes over
                else:
                    if demo_t0 is None and not stale and seq != 0:
                        demo_t0 = arena.time + 3.0      # Unreal is up: start once it has loaded
                    while demo and demo_t0 is not None and arena.time - demo_t0 >= demo[0][0]:
                        *demo_keys, preset = demo.pop(0)[1:]
                        if preset:
                            driver.preset(preset)
                    if demo_keys:
                        drive, steer, bucket, handbrake, precise = demo_keys
                    if not demo:
                        demo_keys = None
            if not paused:
                t0 = arena.time
                left, right, target = driver.update(frame, drive, steer, bucket, handbrake,
                                                    precise, speed=arena.speed())
                arena.set_duty(left, right)
                arena.set_bucket(target)
                arena.advance(frame)
                used = time.perf_counter() - start
                sim_rate += 0.05 * ((arena.time - t0) / max(used, frame) - sim_rate)
            text, kg, p, slip, sink = panel(arena, driver, sim_rate, paused)
            link.telemetry(dict(
                speed=arena.speed(), left=driver.left, right=driver.right,
                duty_left=arena.duty[0], duty_right=arena.duty[1],
                bucket_deg=math.degrees(arena.bucket_angle),
                bucket_target_deg=math.degrees(driver.bucket), payload_kg=kg,
                volts=p['volts'], soc=p['soc'], wh=p['wh'], slip=slip, sink_mm=sink,
                sim_rate=sim_rate, amps=p['amps'],
                mode=MODES.index('paused' if paused else driver.mode)))
            link.write(arena, text)
            spare = frame - (time.perf_counter() - start)
            if spare > 0:
                time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == '__main__':
    main()

"""Which tilt angle actually sees a competition crater? Sweep and find out.

The first guess at 7 degrees missed shallow craters entirely, and the reason
is geometric rather than a tuning accident: a crater is a dish, not a step,
and a beam descending more gently than the dish's far wall rises simply
grazes the far rim and comes back at nearly the range flat ground would have
given. Detection needs

        tan(tilt)  >  crater depth / crater radius

which for a shallow 50 cm crater 5 cm deep means tan(tilt) > 0.2, or about
11 degrees -- well past the 7 degrees that looked comfortable on lookahead
alone. That is the whole trade: tilt further and shallow holes appear, tilt
further still and there is no lookahead left to stop in.

Run:  python3 test_cases/crater_detection/study_tilt.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_ground import Ground, cast_tilted_scan, scan_angles  # noqa: E402
from tilted_lidar import TiltedLidar  # noqa: E402

HEIGHT = 0.15
DEPTHS = [0.05, 0.08, 0.12, 0.20, 0.35]
TILTS = [5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0]
CRATER_RADIUS = 0.25            # 50 cm wide, the competition maximum
ROUGHNESS = 0.02                # tilled sand


def detections(tilt, depth, roughness=0.0, noise=0.01, seed=3):
    """Count crater returns for one crater at the lookahead distance."""
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=tilt)
    angles = scan_angles(720)
    ground = Ground(roughness=roughness, seed=seed)
    ground.add_crater(lidar.lookahead, 0.0, CRATER_RADIUS, depth)
    ranges = cast_tilted_scan(ground, angles, height=HEIGHT, tilt_deg=tilt,
                              noise=noise, seed=seed)
    return len(lidar.classify(ranges, angles)['crater'])


def false_alarms(tilt, roughness, noise=0.01, seed=5):
    """Crater returns on ground with no crater in it at all."""
    lidar = TiltedLidar(height=HEIGHT, tilt_deg=tilt)
    angles = scan_angles(720)
    ranges = cast_tilted_scan(Ground(roughness=roughness, seed=seed), angles,
                              height=HEIGHT, tilt_deg=tilt, noise=noise,
                              seed=seed)
    parts = lidar.classify(ranges, angles)
    total = len(parts['flat']) + len(parts['crater'])
    return len(parts['crater']), total


def main():
    """Print the tilt-versus-depth detection table."""
    print(f'LiDAR height {HEIGHT * 100:.0f} cm, crater 50 cm wide, '
          f'720 beams, 1 cm range noise')
    print()
    header = '  tilt  lookahead | ' + ' '.join(
        f'{d * 100:5.0f}cm' for d in DEPTHS) + ' | false/beams (rough sand)'
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for tilt in TILTS:
        lidar = TiltedLidar(height=HEIGHT, tilt_deg=tilt)
        counts = [detections(tilt, d) for d in DEPTHS]
        bad, total = false_alarms(tilt, ROUGHNESS)
        cells = ' '.join(f'{c:5d}  ' if c >= 3 else f'{c:5d}* ' for c in counts)
        print(f'  {tilt:4.0f}   {lidar.lookahead:5.2f} m | {cells}| '
              f'{bad:3d}/{total:3d}  ({bad / max(total, 1):4.0%})')
    print()
    print('  * fewer than 3 returns: treat as not detected')
    print()
    print('  Predicted threshold, tan(tilt) > depth / radius:')
    for depth in DEPTHS:
        need = math.degrees(math.atan(depth / CRATER_RADIUS))
        print(f'    {depth * 100:5.0f} cm deep  ->  tilt > {need:4.1f} deg')
    print()

    # Stopping distance is what the lookahead has to buy. At a given speed
    # the rover needs time to notice, settle and turn.
    print('  Lookahead against speed (time from seeing to arriving):')
    print('     tilt   lookahead |  0.12 m/s   0.25 m/s   0.40 m/s')
    for tilt in TILTS:
        look = TiltedLidar(height=HEIGHT, tilt_deg=tilt).lookahead
        times = '  '.join(f'{look / v:7.1f}s' for v in (0.12, 0.25, 0.40))
        print(f'     {tilt:4.0f}     {look:5.2f} m |  {times}')
    print()
    print('  Mounting higher buys lookahead at any tilt (x = h / tan(tilt)):')
    for h in (0.15, 0.25, 0.35, 0.45):
        row = '  '.join(f'{h / math.tan(math.radians(t)):5.2f}' for t in TILTS)
        print(f'     h = {h:.2f} m :  {row}')


if __name__ == '__main__':
    main()

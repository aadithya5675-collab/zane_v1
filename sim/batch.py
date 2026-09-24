"""Run many randomised episodes in parallel and summarise them.

    python sim/batch.py --seeds 0-19                 # 20 random rock fields
    python sim/batch.py --seeds 0-9 --sheet runs.png # plus a contact sheet
    python sim/batch.py --seeds 0-9 --low-rocks      # rocks down to 8 cm tall

One episode says little; the question is how often the stack fails and how.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _one(job):
    from run import draw_plot, run_episode
    seed, kw = job
    ep = run_episode(seed, **kw)
    return seed, ep.summary(), dict(
        outcome=ep.outcome, time=ep.time, touched=ep.touched,
        walls=ep.wall_hits, penalty=ep.penalty,
        clearance=ep.min_clearance,
        legs=len(ep.arrivals), false=sum(1 for a in ep.arrivals if not a[4]),
        errors=[float(np.hypot(a[3][0] - a[2][0], a[3][1] - a[2][1]))
                for a in ep.arrivals if a[3] is not None]), draw_plot(ep)


def parse_seeds(text):
    """'0-9' or '1,4,7'."""
    if '-' in text:
        a, b = text.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in text.split(',')]


def main():
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', default='0-9')
    parser.add_argument('--layout', choices=['random', 'diagram'], default='random')
    parser.add_argument('--cycles', type=int, default=2)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--low-rocks', action='store_true',
                        help='rock heights 0.08-0.40 m: some sit under the scan plane')
    parser.add_argument('--no-fence', action='store_true')
    parser.add_argument('--sheet', help='write a grid of trajectory plots here')
    args = parser.parse_args()

    kw = dict(layout_kind=args.layout, cycles=args.cycles,
              fence=not args.no_fence)
    if args.low_rocks:
        kw['boulder_heights'] = (0.08, 0.40)
    jobs = [(s, kw) for s in parse_seeds(args.seeds)]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for seed, line, stats, plot in pool.map(_one, jobs):
            print(f'seed {seed:3d}  {line}', flush=True)
            results.append((seed, stats, plot))

    n = len(results)
    done = sum(r[1]['outcome'] == 'DONE' for r in results)
    touched = sum(r[1]['touched'] for r in results)
    walls = sum(r[1]['walls'] for r in results)
    times = [r[1]['time'] for r in results if r[1]['outcome'] == 'DONE']
    errors = [e for r in results for e in r[1]['errors']]
    print()
    print(f'{done}/{n} completed both cycles with every arrival real')
    print(f'rocks touched: {touched} total ({touched / n:.2f} per run), '
          f'wall hits: {walls}')
    if times:
        print(f'mission time when completed: median {np.median(times):.0f}s, '
              f'worst {max(times):.0f}s')
    if errors:
        print(f'position error at arrival: median {np.median(errors) * 100:.0f}cm, '
              f'worst {max(errors) * 100:.0f}cm')

    if args.sheet:
        tiles = [cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2))
                 for _, _, p in results]
        cols = 3
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(args.sheet, np.vstack(rows))
        print(f'contact sheet: {args.sheet}')


if __name__ == '__main__':
    main()

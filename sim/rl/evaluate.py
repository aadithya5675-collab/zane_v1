"""RL policy vs the hand-written camera-only seek on the same 100 layouts.

    python sim/rl/evaluate.py [policy.zip]
"""
import os
import sys

import numpy as np
from stable_baselines3 import PPO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zane_env import ZaneEnv, run_seeker  # noqa: E402

SEEDS = range(10_000, 10_100)                    # training never draws below 100_000


def run_policy(model, seed):
    env = ZaneEnv(seeds=[seed])
    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            return info['reached'], info['collided'], info['time']


def table(name, rows):
    rows = np.array(rows, dtype=float)
    ok = rows[:, 0] == 1
    t = np.median(rows[ok, 2]) if ok.any() else float('nan')
    print(f'| {name} | {ok.mean():.0%} | {rows[:, 1].mean():.0%} | '
          f'{1 - ok.mean() - rows[:, 1].mean():.0%} | {t:.0f} s |')


if __name__ == '__main__':
    model = PPO.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'zane_ppo'), device='cpu')
    rl = [run_policy(model, s) for s in SEEDS]
    seek = [run_seeker(s) for s in SEEDS]
    both = sum(a[0] and b[0] for a, b in zip(rl, seek))
    print('| driver | reached | contact | timed out | median time (reached) |')
    print('|---|---|---|---|---|')
    table('RL (PPO)', rl)
    table('MarkerSeeker, camera-only', seek)
    print(f'both reached: {both}/100')

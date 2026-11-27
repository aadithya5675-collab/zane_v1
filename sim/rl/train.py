"""Train the camera-only driving policy with PPO.

    python sim/rl/train.py [steps]      -> sim/rl/zane_ppo.zip
"""
import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zane_env import ZaneEnv  # noqa: E402

if __name__ == '__main__':
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
    env = make_vec_env(ZaneEnv, n_envs=8, vec_env_cls=SubprocVecEnv, seed=0)
    # a small MLP: CPU beats the GPU's transfer overhead here
    model = PPO('MlpPolicy', env, n_steps=1024, batch_size=1024, gamma=0.995,
                gae_lambda=0.95, ent_coef=0.005, learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[128, 128]), device='cpu', verbose=1, seed=0)
    model.learn(steps)
    model.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'zane_ppo'))

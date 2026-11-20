"""Train a PPO tracking policy on CPU with Stable-Baselines3 (works on Windows).

Uses the Gymnasium wrapper (ur7e_bench.rl_env) with domain randomization.
For GPU-scale training later, port the same env/reward to MJX + Brax (Linux/WSL2).

Install once:  pip install "stable-baselines3>=2.4"
Usage:         python scripts/train_ppo.py --steps 1000000 --envs 8 --seed 0
Output:        results/ppo_seed{seed}.zip (+ TensorBoard-free CSV log)
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def make_env(rank: int, seed: int):
    def _init():
        from ur7e_bench.rl_env import URTrackingEnv
        return URTrackingEnv(seed=seed * 1000 + rank)
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    venv = VecMonitor(SubprocVecEnv([make_env(i, args.seed) for i in range(args.envs)]))
    model = PPO(
        "MlpPolicy", venv, seed=args.seed, n_steps=1024, batch_size=1024,
        learning_rate=3e-4, gamma=0.98, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), verbose=1,
    )
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    model.set_logger(configure(str(out / f"ppo_seed{args.seed}_log"), ["stdout", "csv"]))
    t0 = time.time()
    model.learn(total_timesteps=args.steps)
    model.save(out / f"ppo_seed{args.seed}")
    print(f"saved results/ppo_seed{args.seed}.zip in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
"""Train optional tracking_1mm_bonus with standard PPO and the frozen benchmark.

Usage: python -B ppo/train_reward_variant.py --reward tracking_1mm_bonus --task figure8
The adapter is process-local; no pinned files used by running jobs are edited.
All model/normalization saving, validation, selection and PPO updates use train.py.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo import train as trainer
from ur7e_bench.tracking_1mm_bonus import PROFILE, reward_parameters

_CONFIG = trainer.experiment_config
_CALLBACK = trainer.make_callback


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reward", choices=("shaped", "exact", "tracking", "tracking_shared_cost", "tracking_1mm_bonus"),
                        default="tracking_1mm_bonus")
    known, remaining = parser.parse_known_args(argv)
    requested = known.reward
    if "--help" in remaining or "-h" in remaining:
        print("This entry point additionally supports --reward tracking_1mm_bonus (default).")
    args = trainer.parse_args(remaining + ["--reward", "tracking_shared_cost" if requested == "tracking_1mm_bonus" else requested])
    args.reward = requested
    return args


def make_env(rank, seed, task="figure8", cost="position", constraint_penalty_weight=1000.,
             reward_mode="tracking_1mm_bonus", interface="v1", residual_base=None,
             residual_params=None, residual_scale=None, feasible_ref=False):
    if reward_mode != "tracking_1mm_bonus" or residual_base is not None:
        raise ValueError("This adapter is for pure PPO tracking_1mm_bonus")
    if feasible_ref:
        raise ValueError("This adapter tracks the raw task reference; --feasible-ref is not supported")

    def initialize():
        from ur7e_bench.rl_env_1mm_bonus import URTracking1mmBonusEnv
        return URTracking1mmBonusEnv(seed=seed * 1000 + rank, task=task, cost=cost,
                                    constraint_penalty_weight=constraint_penalty_weight, interface=interface)
    return initialize


def experiment_config(args, seed):
    config, conditions = _CONFIG(args, seed)
    config.update(training_reward_profile=PROFILE, training_reward_parameters=reward_parameters(),
                  training_entry_point="ppo/train_reward_variant.py",
                  reward_adapter="ur7e_bench.rl_env_1mm_bonus.URTracking1mmBonusEnv")
    return config, conditions


def make_callback(*args, **kwargs):
    callback = _CALLBACK(*args, **kwargs)
    original = callback._on_step

    def on_step():
        result = original()
        for info in callback.locals["infos"]:
            for key, value in info.get("reward_components", {}).items():
                callback.logger.record_mean("reward_components/" + key, value)
            if not info["failed"]:
                for key, value in info.get("reward_cost_components", {}).items():
                    callback.logger.record_mean("reward_costs/" + key, value)
        return result
    callback._on_step = on_step
    return callback


def run(args):
    if args.check_only:
        trainer.preflight(args)
        return
    if args.reward != "tracking_1mm_bonus":
        for seed in args.seeds or [args.seed]:
            trainer.train(args, seed)
        return
    originals = trainer.make_env, trainer.experiment_config, trainer.make_callback
    try:
        trainer.make_env, trainer.experiment_config, trainer.make_callback = make_env, experiment_config, make_callback
        for seed in args.seeds or [args.seed]:
            trainer.train(args, seed)
    finally:
        trainer.make_env, trainer.experiment_config, trainer.make_callback = originals


if __name__ == "__main__":
    run(parse_args())

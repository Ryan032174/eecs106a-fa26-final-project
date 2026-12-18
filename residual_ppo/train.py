"""Train residual PPO in isolation with benchmark-compatible checkpoints and validation."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppo import train as shared
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL, DEFAULT_CONSTRAINT_PENALTY
from ur7e_bench.metrics import COST_PROTOCOL
from residual_ppo.rewards import PROFILE, reward_parameters

BENCHMARK_PROFILE = "integration-residual-ppo-v1"
DEFAULT_BASE = "PID+ModelFF (feasible ref)"
# An explicit fixed candidate, also exercised in the benchmark's residual parity
# test. These are not fitted gains or the frozen table's tuned baseline.
FIXED_BASE_PARAMS = dict(kp=30.0, ki=500.0, kd=1.0, i_limit=0.05,
                         rate_hz=500.0, plan_w_ori=1e-2)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("figure8", "wrist"), default="figure8",
                        help="wrist is the benchmark's near-singularity task")
    parser.add_argument("--cost", choices=("position", "pose"),
                        help="default: position for figure8, pose for wrist")
    parser.add_argument("--reward", choices=("shaped", "tracking", "exact"), default="shaped")
    parser.add_argument("--residual-base", default=DEFAULT_BASE)
    parser.add_argument("--base-gains", type=Path, help="current-protocol tuned gains; otherwise use the explicit fixed base")
    parser.add_argument("--residual-scale", type=float, default=0.05, help="rad/s per unit action")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=4)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=0)
    seeds.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--rollout-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--validation-conditions", type=int, default=6)
    parser.add_argument("--validation-seed", type=int, default=20_000)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--constraint-penalty", type=float, default=DEFAULT_CONSTRAINT_PENALTY)
    parser.add_argument("--lr-schedule", choices=("constant", "linear"), default="constant")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--tensorboard-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    args.cost = args.cost or ("pose" if args.task == "wrist" else "position")
    args.out_dir = args.out_dir or ROOT / "residual_ppo/models" / f"{args.task}_{args.cost}_{args.reward}"
    args.interface, args.ppo_profile = "v1", "standard"
    for key in ("steps", "envs", "rollout_steps", "batch_size", "eval_every", "validation_conditions", "torch_threads"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    rollout = args.envs * args.rollout_steps
    if args.batch_size < 2 or rollout < 2 or rollout % args.batch_size:
        parser.error("batch size must be at least two and divide envs * rollout-steps")
    if args.steps % rollout:
        parser.error("steps must be divisible by envs * rollout-steps for an exact PPO transition budget")
    if (args.validation_seed < 0 or args.validation_seed == 9999
            or 1000 <= args.validation_seed < 2000):
        parser.error("validation seed must differ from held-out and classical training seeds")
    training_seeds = args.seeds or [args.seed]
    if any(seed < 0 for seed in training_seeds) or len(set(training_seeds)) != len(training_seeds):
        parser.error("training seeds must be distinct and nonnegative")
    if not math.isfinite(args.residual_scale) or args.residual_scale <= 0:
        parser.error("residual scale must be finite and positive")
    if not math.isfinite(args.constraint_penalty) or args.constraint_penalty < 0:
        parser.error("constraint penalty must be finite and nonnegative")
    if not args.residual_base or (args.base_gains is None and args.residual_base != DEFAULT_BASE):
        parser.error("a different residual base requires --base-gains")
    return args


def base_configuration(args, seed):
    """Resolve and validate gains without importing the simulator or rewriting old gains."""
    if args.base_gains is None:
        return dict(params=dict(FIXED_BASE_PARAMS), selection="fixed candidate; not tuned",
                    gains_file=None, gains_sha256=None, tuning_seed=None)
    path = args.base_gains
    gains = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(task=args.task, cost=args.cost, mode="velocity", cost_protocol=COST_PROTOCOL,
                    constraint_protocol=CONSTRAINT_PROTOCOL, constraint_penalty_weight=args.constraint_penalty)
    for key, value in expected.items():
        if gains.get(key) != value:
            raise ValueError(f"base gains {key}={gains.get(key)!r}, expected {value!r}; tune with the current protocol")
    runs = gains.get("controllers", {}).get(args.residual_base)
    if not runs:
        raise ValueError(f"base gains do not contain {args.residual_base!r}")
    run = runs[seed % len(runs)]
    return dict(params=dict(run["best_params"]), selection="tuned; training seed modulo tuning runs",
                gains_file=path.name, gains_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                tuning_seed=run["seed"])


def experiment_config(args, seed):
    # Reuse benchmark provenance, PPO settings and validation distribution. The
    # base is resolved here rather than through the historical gains filenames.
    common = copy.copy(args)
    # options the shared PPO trainer gained on integration (e.g. --log-std-init, --feasible-ref)
    # that this runner does not expose: take the shared trainer's defaults
    for name, value in vars(shared.parse_args([])).items():
        if not hasattr(common, name):
            setattr(common, name, value)
    common.residual_base = None
    common.reward = "shaped" if args.reward == "tracking" else args.reward
    config, conditions = shared.experiment_config(common, seed)
    config["source_sha256"] = {relative.replace("\\", "/"): digest
                               for relative, digest in config["source_sha256"].items()}
    base = base_configuration(args, seed)
    from ur7e_bench.controllers.factory import make_controller
    controller = make_controller(args.residual_base, base["params"])
    if controller.output != "velocity" or controller.rate_hz != 500.0:
        raise ValueError("this residual runner requires a velocity base at the benchmark's 500 Hz stream rate")
    config.update(algorithm="PPO", benchmark_profile=BENCHMARK_PROFILE,
                  residual_base=args.residual_base, residual_base_params=base["params"],
                  residual_scale=args.residual_scale, residual_base_selection=base["selection"],
                  residual_base_gains_file=base["gains_file"], residual_base_gains_sha256=base["gains_sha256"],
                  residual_base_tuning_seed=base["tuning_seed"], base_rate_hz=controller.rate_hz,
                  action_scale=args.residual_scale, reward_mode=args.reward,
                  command_hold="residual held for 20 ms; base and final shared limiter update at 500 Hz",
                  observation_reference="base tracked reference; physical costs use original task reference",
                  training_entry_point="residual_ppo/train.py", zero_initial_actor_mean=True,
                  training_reward_profile=PROFILE if args.reward == "tracking" else args.reward,
                  training_reward_parameters=reward_parameters() if args.reward == "tracking" else None)
    config["ppo"]["policy_kwargs"]["log_std_init"] = -2.0
    for source in (ROOT / "residual_ppo").glob("*.py"):
        config["source_sha256"][source.relative_to(ROOT).as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    return config, conditions


def make_env(rank, seed, config):
    def initialize():
        from residual_ppo.env import ResidualTrackingEnv
        return ResidualTrackingEnv(seed=seed * 1000 + rank, task=config["task"], cost=config["cost"],
                    reward_mode=config["reward_mode"], constraint_penalty_weight=config["constraint_penalty_weight"],
                    residual_base=config["residual_base"], residual_params=config["residual_base_params"],
                    residual_scale=config["residual_scale"])
    return initialize


def make_model(config, env, seed):
    import torch
    from stable_baselines3 import PPO

    settings = copy.deepcopy(config["ppo"])
    if config["lr_schedule"] == "linear":
        initial_lr = settings["learning_rate"]
        settings["learning_rate"] = lambda remaining: initial_lr * remaining
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=1, **settings)
    # Step-zero deterministic validation is exactly the base controller. The
    # Gaussian still explores small corrections during PPO data collection.
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    return model


def train(args, seed):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(args.torch_threads)
    prefix = args.out_dir / f"ppo_seed{seed}"
    if not args.overwrite and any(args.out_dir.glob(f"ppo_seed{seed}*")):
        raise FileExistsError(f"{prefix} already exists; choose --out-dir or --overwrite")
    config, conditions = experiment_config(args, seed)
    config["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shared.write_json(prefix.with_name(prefix.name + "_source.json"),
                      {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in config["source_sha256"]
                       if Path(rel).suffix.lower() != ".stl"})
    prefix.with_name(prefix.name + "_requirements.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in sorted(config["packages"].items())) + "\n",
        encoding="utf-8")
    factories = [make_env(rank, seed, config) for rank in range(args.envs)]
    workers = DummyVecEnv(factories) if args.envs == 1 else SubprocVecEnv(factories)
    env = VecNormalize(VecMonitor(workers, filename=str(prefix.with_name(prefix.name + "_monitor.csv")),
                       info_keywords=("episode_cost", "training_episode_cost", "ppo_episode_cost", "failed")),
                       norm_obs=True, norm_reward=config["norm_reward"], clip_obs=config["clip_obs"],
                       clip_reward=config["clip_reward"], gamma=config["ppo"]["gamma"])
    model = callback = None
    try:
        model = make_model(config, env, seed)
        env.seed(seed * 1000)
        model.set_logger(shared.configure_training_logger(prefix, config["tensorboard_dir"]))
        callback = shared.make_callback(prefix, env, config, conditions)
        original_step = callback._on_step

        def log_step():
            result = original_step()
            for info in callback.locals["infos"]:
                for key, value in info.get("reward_components", {}).items():
                    callback.logger.record_mean("residual_reward/" + key, value)
            return result

        callback._on_step = log_step
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=1)
        if model.num_timesteps != args.steps:
            raise RuntimeError("PPO did not finish the exact requested transition budget")
    except BaseException as error:
        if model is not None:
            shared.save_checkpoint(model, env, prefix.with_name(prefix.name + "_interrupted"), config)
        if callback is not None:
            callback.manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                     error=f"{type(error).__name__}: {error}")
            callback.write_manifest()
        raise
    finally:
        if model is not None:
            model.logger.close()
        env.close()


def preflight(args, seed):
    """Full nominal zero-residual episodes at every training speed, with exact cost checks."""
    import numpy as np
    import torch
    from residual_ppo.env import ResidualTrackingEnv
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.env import STREAM_HZ, UREnv
    from ur7e_bench.metrics import ppo_episode_cost, tracking_metrics
    from ur7e_bench.model import NOMINAL
    from ur7e_bench.randomization import TRAIN_SPEEDS

    torch.set_num_threads(args.torch_threads)
    config, _ = experiment_config(args, seed)
    rows = []
    for speed in TRAIN_SPEEDS:
        env = ResidualTrackingEnv(task=args.task, cost=args.cost, plant=NOMINAL, randomize=False,
                    sensor_noise_std=0, reward_mode=args.reward, residual_base=args.residual_base,
                    residual_params=config["residual_base_params"], residual_scale=args.residual_scale,
                    constraint_penalty_weight=args.constraint_penalty)
        try:
            obs, _ = env.reset(seed=seed, options={"speed": speed, "sim_seed": 7})
            total_reward = 0.0
            while True:
                if obs.shape != (90,) or not np.all(np.isfinite(obs)):
                    raise RuntimeError("preflight produced invalid observations")
                obs, reward, done, truncated, info = env.step(np.zeros(6, np.float32))
                if not np.isfinite(reward) or truncated:
                    raise RuntimeError("preflight produced invalid reward or termination")
                total_reward += reward
                if done:
                    break
            if info["failed"]:
                raise RuntimeError(f"zero-residual base failed at speed {speed}: {info['failure_reason']}")
            # Zero correction must reproduce this same base in the public harness.
            rollout = UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=0, seed=7).run(
                make_controller(args.residual_base, config["residual_base_params"]), env.ref,
                ori_lever_m=config["weights"]["ori_lever_m"])
            objective = ppo_episode_cost(rollout, args.constraint_penalty,
                                         ori_lever_m=config["weights"]["ori_lever_m"])
            if rollout.failed or not np.isclose(objective, info["ppo_episode_cost"], rtol=1e-10, atol=1e-10):
                raise RuntimeError("zero-residual objective differs from the benchmark base rollout")
            if not np.allclose(env.sim.data.qpos, rollout.q[-1], rtol=0, atol=1e-10):
                raise RuntimeError("zero-residual final state differs from the benchmark base rollout")
            if args.reward == "exact" and not np.isclose(-total_reward, objective):
                raise RuntimeError("exact reward does not sum to the benchmark objective")
            metrics = tracking_metrics(rollout)
            rows.append(dict(speed=speed, stream_steps=env.stream_steps,
                             simulated_time_s=env.stream_steps / STREAM_HZ,
                             learning_return=total_reward, ppo_episode_cost=objective,
                             ee_rmse_mm=metrics["ee_rmse_mm"], ori_rms_deg=metrics["ori_rms_deg"],
                             failed=False))
        finally:
            env.close()
    return dict(task=args.task, cost=args.cost, reward=args.reward, seed=seed,
                base_selection=config["residual_base_selection"], checks=rows)


def main():
    args = parse_args()
    for seed in args.seeds or [args.seed]:
        if args.check_only:
            print(json.dumps(preflight(args, seed), indent=2), flush=True)
        else:
            train(args, seed)


if __name__ == "__main__":
    main()

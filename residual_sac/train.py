"""Train residual SAC with benchmark-shaped or millimetre tracking rewards."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from residual_sac import BENCHMARK_PROFILE
from residual_ppo import train as residual_reference
from residual_ppo.rewards import PROFILE, reward_parameters
from sac import train as sac_reference


def parse_args(argv=None):
    parser = sac_reference.build_parser(description=__doc__, tasks=("figure8", "wrist"),
                                        rewards=("benchmark", "shaped", "tracking"))
    parser.set_defaults(steps=1_000_000, envs=1, cost=None,
                        models_dir=ROOT / "residual_sac/models", logs_dir=ROOT / "residual_sac/logs")
    parser.add_argument("--residual-base", default=residual_reference.DEFAULT_BASE)
    parser.add_argument("--base-gains", type=Path, help="default: the task/cost's current-protocol tuned gains")
    parser.add_argument("--residual-scale", type=float, default=0.05, help="rad/s per actor action unit")
    args = sac_reference.parse_args(argv, parser=parser)
    args.cost = args.cost or ("pose" if args.task == "wrist" else "position")
    args.reward = "shaped" if args.reward == "benchmark" else args.reward
    # Reward roots always differ, including when a caller supplies a custom root.
    args.models_dir = args.models_dir / args.reward
    args.logs_dir = args.logs_dir / args.reward
    if args.base_gains is None:
        suffix = ("" if args.task == "figure8" else "_" + args.task) + ("" if args.cost == "position" else "_" + args.cost)
        args.base_gains = ROOT / "results" / f"tuned_gains_velocity_dr{suffix}.json"
    import math
    if not math.isfinite(args.residual_scale) or args.residual_scale <= 0:
        parser.error("--residual-scale must be finite and positive")
    args.constraint_penalty = 1000.0
    return args


def experiment_config(args):
    common = copy.copy(args)
    # Tracking is the residual PPO adapter's reward, not plain SAC's raw-joint bonus.
    common.reward = "shaped"
    config, conditions = sac_reference.experiment_config(common)
    base = residual_reference.base_configuration(args, args.seed)
    from ur7e_bench.controllers.factory import make_controller
    controller = make_controller(args.residual_base, base["params"], mode="velocity")
    if controller.output != "velocity" or controller.rate_hz != 500.0:
        raise ValueError("residual SAC requires a velocity base at the benchmark's 500 Hz stream rate")
    config.update(benchmark_profile=BENCHMARK_PROFILE, reward_mode=args.reward,
                  residual_base=args.residual_base, residual_base_params=base["params"],
                  residual_base_selection=base["selection"], residual_scale=args.residual_scale,
                  residual_base_gains_file=base["gains_file"], residual_base_gains_sha256=base["gains_sha256"],
                  residual_base_tuning_seed=base["tuning_seed"], base_rate_hz=500.0,
                  action_scale=args.residual_scale,
                  command_hold="residual held for 20 ms; base and final shared limiter update at 500 Hz",
                  observation_reference="base tracked reference; physical costs use original task reference",
                  training_reward_profile=PROFILE if args.reward == "tracking" else "shaped",
                  training_reward_parameters=reward_parameters() if args.reward == "tracking" else None,
                  training_entry_point="residual_sac/train.py", zero_initial_actor_mean=True,
                  residual_environment="residual_ppo.env.ResidualTrackingEnv",
                  replay_buffer_saved=False)
    config["source_sha256"] = {path.replace("\\", "/"): value for path, value in config["source_sha256"].items()}
    for folder in ("residual_ppo", "residual_sac", "rl_results"):
        for path in (ROOT / folder).glob("*.py"):
            config["source_sha256"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config, conditions


def make_env(rank, seed, config):
    def initialize():
        from residual_ppo.env import ResidualTrackingEnv
        return ResidualTrackingEnv(seed=seed * 1000 + rank, task=config["task"], cost=config["cost"],
                    reward_mode=config["reward_mode"], constraint_penalty_weight=config["constraint_penalty_weight"],
                    residual_base=config["residual_base"], residual_params=config["residual_base_params"],
                    residual_scale=config["residual_scale"])
    return initialize


def make_model(config, env, seed=0):
    import torch
    model = sac_reference.make_model(config, env, seed)
    # Deterministic step-zero validation is exactly the base; SAC's entropy and
    # uniform warmup still explore bounded corrections during data collection.
    with torch.no_grad():
        model.actor.mu.weight.zero_()
        model.actor.mu.bias.zero_()
    return model


def train(args):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(args.torch_threads)
    run_dir = args.models_dir / f"{args.task}_{args.cost}_seed{args.seed}"
    prefix = run_dir / f"sac_seed{args.seed}"
    if not args.overwrite and any(run_dir.glob(f"sac_seed{args.seed}*")):
        raise FileExistsError(f"{prefix} already exists; choose a new --models-dir")
    config, conditions = experiment_config(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    shared = sac_reference.shared
    shared.write_json(run_dir / "config.json", config)
    sac_reference.snapshot_sources(prefix, config)
    factories = [make_env(rank, args.seed, config) for rank in range(args.envs)]
    workers = DummyVecEnv(factories) if config["vector_environment"] == "dummy" else SubprocVecEnv(factories)
    env = VecNormalize(VecMonitor(workers, info_keywords=("episode_cost", "ppo_episode_cost", "failed")),
                       norm_obs=True, norm_reward=config["norm_reward"], clip_obs=config["clip_obs"],
                       clip_reward=config["clip_reward"], gamma=config["sac"]["gamma"])
    model = callback = None
    try:
        model = make_model(config, env, args.seed)
        config["device"] = str(model.device)
        shared.write_json(run_dir / "config.json", config)
        env.seed(args.seed * 1000)
        model.set_logger(shared.configure_training_logger(
            args.logs_dir / f"{args.task}_{args.cost}_seed{args.seed}", config["tensorboard_dir"]))
        callback = shared.make_callback(prefix, env, config, conditions)
        original_step = callback._on_step

        def log_step():
            result = original_step()
            for info in callback.locals["infos"]:
                for key, value in info.get("reward_components", {}).items():
                    callback.logger.record_mean("residual_reward/" + key, value)
            return result

        callback._on_step = log_step
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=10)
        if model.num_timesteps != args.steps:
            raise RuntimeError("SAC did not finish the exact requested transition budget")
        callback.manifest["sac_training"] = dict(gradient_updates=model._n_updates,
                    replay_transitions_stored=model.replay_buffer.size() * model.n_envs,
                    replay_buffer_saved=False, learning_starts=args.learning_starts,
                    sac_profile=args.sac_profile,
                    configured_updates_per_transition=config["gradient_updates_per_transition"],
                    actual_updates_per_transition=model._n_updates / max(model.num_timesteps, 1))
        callback.write_manifest()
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


def preflight(args):
    """Check complete zero-residual episodes against the exact embedded benchmark base."""
    import numpy as np
    import torch
    from residual_ppo.env import ResidualTrackingEnv
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.env import UREnv
    from ur7e_bench.metrics import ppo_episode_cost, tracking_metrics
    from ur7e_bench.model import NOMINAL
    from ur7e_bench.randomization import TRAIN_SPEEDS

    torch.set_num_threads(args.torch_threads)
    config, _ = experiment_config(args)
    checks = []
    for speed in TRAIN_SPEEDS:
        env = ResidualTrackingEnv(task=args.task, cost=args.cost, plant=NOMINAL, randomize=False,
                    sensor_noise_std=0, reward_mode=args.reward, residual_base=args.residual_base,
                    residual_params=config["residual_base_params"], residual_scale=args.residual_scale)
        try:
            obs, _ = env.reset(seed=args.seed, options={"speed": speed, "sim_seed": 7})
            while True:
                obs, reward, done, truncated, info = env.step(np.zeros(6, np.float32))
                if obs.shape != (90,) or not np.all(np.isfinite(obs)) or not np.isfinite(reward) or truncated:
                    raise RuntimeError("preflight produced an invalid observation, reward or termination")
                if done:
                    break
            rollout = UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=0, seed=7).run(
                make_controller(args.residual_base, config["residual_base_params"]), env.ref,
                ori_lever_m=config["weights"]["ori_lever_m"])
            objective = ppo_episode_cost(rollout, ori_lever_m=config["weights"]["ori_lever_m"])
            if info["failed"] or rollout.failed:
                raise RuntimeError(f"zero-residual base failed at {speed}x")
            if not np.isclose(objective, info["ppo_episode_cost"], rtol=1e-10, atol=1e-10):
                raise RuntimeError("zero-residual cost differs from the benchmark base")
            np.testing.assert_allclose(env.sim.data.qpos, rollout.q[-1], rtol=0, atol=1e-10)
            metrics = tracking_metrics(rollout)
            checks.append(dict(speed=speed, failed=False, ppo_episode_cost=objective,
                               ee_rmse_mm=metrics["ee_rmse_mm"], ori_rms_deg=metrics["ori_rms_deg"]))
        finally:
            env.close()
    return dict(task=args.task, cost=args.cost, reward=args.reward, seed=args.seed,
                base_selection=config["residual_base_selection"], checks=checks)


def main():
    args = parse_args()
    if args.check_only:
        print(json.dumps(preflight(args), indent=2), flush=True)
    else:
        train(args)


if __name__ == "__main__":
    main()

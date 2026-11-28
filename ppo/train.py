"""Train a PPO tracking policy on CPU with Stable-Baselines3 (works on Windows).

Usage: python ppo/train.py --steps 1000000 --envs 8 --seeds 0 1 2
Install requirements-ppo.txt first. See docs/PPO_BENCHMARK.md for the protocol.

The default is direct-velocity, model-free PPO with dense tracking rewards.
Legacy benchmark and explicitly hybrid modes remain available for old experiments.
Fixed physical input scales are used for pure PPO; rewards can be normalized. Every saved
policy has its own normalization snapshot and checksums. Checkpoints are selected
on a fixed, separate validation bank, never the held-out evaluation plants.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ur7e_bench.constraints import DEFAULT_CONSTRAINT_PENALTY


def make_env(rank: int, seed: int, task="figure8", cost="position",
             constraint_penalty_weight=DEFAULT_CONSTRAINT_PENALTY,
             control_config=None, reward_profile="benchmark", reset_config=None):
    def _init():
        from ur7e_bench.rl_env import URTrackingEnv
        return URTrackingEnv(seed=seed * 1000 + rank, task=task, cost=cost,
                             constraint_penalty_weight=constraint_penalty_weight,
                             control_config=control_config, reward_profile=reward_profile,
                             **(reset_config or {}))
    return _init


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=8)
    seeds = ap.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=0)
    seeds.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--task", choices=("circle", "figure8", "wrist"), default="figure8")
    ap.add_argument("--cost", choices=("position", "pose"), default="position")
    ap.add_argument("--rollout-steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--validation-conditions", type=int, default=6)
    ap.add_argument("--validation-seed", type=int, default=20_000)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--normalize-reward", action=argparse.BooleanOptionalAction, default=None,
                    help="normalize training returns without changing raw reward metrics or clipping rewards")
    ap.add_argument("--log-std-init", type=float, default=None,
                    help="initial log standard deviation of the Gaussian policy")
    ap.add_argument("--control-mode", choices=("pure_ppo", "legacy", "pi_residual_v2"), default="pure_ppo")
    ap.add_argument("--reward-profile", choices=("benchmark", "tracking-mm-v2", "tracking-v3"))
    ap.add_argument("--velocity-scale", type=float,
                    help="pure PPO full-command scale in rad/s (circle: 1, other tasks: pi)")
    ap.add_argument("--episode-steps", type=int,
                    help="training fragment length (pure PPO: 128; full reference otherwise)")
    ap.add_argument("--random-start-probability", type=float)
    ap.add_argument("--initial-error-std", type=float,
                    help="joint reset perturbation in rad, only at randomized training starts")
    ap.add_argument("--plant-refresh-episodes", type=int,
                    help="reuse a compiled plant across training resets (pure PPO: 8; legacy: 1)")
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--learning-rate-final", type=float,
                    help="linear annealing endpoint (pure PPO: 3e-5; constant otherwise)")
    ap.add_argument("--zero-init-actor", action="store_true")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "ppo/models")
    ap.add_argument("--tensorboard-dir", type=pathlib.Path,
                    help="event root (default: out-dir/tensorboard), one subdirectory per seed")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--constraint-penalty", type=float, default=DEFAULT_CONSTRAINT_PENALTY,
                    help="negative reward per violating joint/constraint per 20 ms (0 disables)")
    ap.add_argument("--check-only", action="store_true", help="check dependencies and reference rollouts; do not train")
    args = ap.parse_args(argv)
    pure = args.control_mode == "pure_ppo"
    if args.reward_profile is None:
        args.reward_profile = "tracking-v3" if pure else "benchmark"
    if args.normalize_reward is None:
        args.normalize_reward = pure
    if args.log_std_init is None:
        args.log_std_init = -1.8 if pure else -1.0
    if args.velocity_scale is None:
        args.velocity_scale = 1.0 if args.task == "circle" else math.pi
    if args.episode_steps is None and pure:
        args.episode_steps = 128
    if args.random_start_probability is None:
        args.random_start_probability = 0.8 if pure else 0.0
    if args.initial_error_std is None:
        args.initial_error_std = 0.015 if pure else 0.0
    if args.plant_refresh_episodes is None:
        args.plant_refresh_episodes = 8 if pure else 1
    if args.learning_rate_final is None:
        args.learning_rate_final = 3e-5 if pure else args.learning_rate
    for key in ("steps", "envs", "rollout_steps", "batch_size", "eval_every",
                "validation_conditions", "torch_threads"):
        if getattr(args, key) <= 0:
            ap.error(f"--{key.replace('_', '-')} must be positive")
    if args.batch_size < 2 or args.rollout_steps * args.envs < 2:
        ap.error("PPO needs a rollout and batch of at least two transitions")
    if (args.rollout_steps * args.envs) % args.batch_size:
        ap.error("batch size must divide envs * rollout-steps")
    if args.validation_seed < 0 or args.validation_seed == 9999 or 1000 <= args.validation_seed < 2000:
        ap.error("validation seed must differ from held-out and classical training seeds")
    if any(sd < 0 for sd in (args.seeds or [args.seed])):
        ap.error("seeds must be nonnegative")
    if len(set(args.seeds or [args.seed])) != len(args.seeds or [args.seed]):
        ap.error("training seeds must be distinct")
    if not math.isfinite(args.constraint_penalty) or args.constraint_penalty < 0:
        ap.error("--constraint-penalty must be finite and nonnegative")
    if not math.isfinite(args.log_std_init):
        ap.error("--log-std-init must be finite")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        ap.error("--learning-rate must be positive and finite")
    if not math.isfinite(args.learning_rate_final) or not 0 < args.learning_rate_final <= args.learning_rate:
        ap.error("--learning-rate-final must be positive and no larger than --learning-rate")
    if not math.isfinite(args.velocity_scale) or not 0 < args.velocity_scale <= math.pi:
        ap.error("--velocity-scale must be in (0, pi]")
    if args.episode_steps is not None and args.episode_steps <= 0:
        ap.error("--episode-steps must be positive")
    if not math.isfinite(args.random_start_probability) or not 0 <= args.random_start_probability <= 1:
        ap.error("--random-start-probability must be between zero and one")
    if not math.isfinite(args.initial_error_std) or args.initial_error_std < 0:
        ap.error("--initial-error-std must be finite and nonnegative")
    if args.plant_refresh_episodes <= 0:
        ap.error("--plant-refresh-episodes must be positive")
    return args


def json_value(value):
    """Portable JSON: nonfinite evaluation costs are null alongside failure counts."""
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pathlib.Path):
        return str(value)
    return value


def write_json(path, value):
    pathlib.Path(path).write_text(json.dumps(json_value(value), indent=2, allow_nan=False), encoding="utf-8")


def save_checkpoint(model, vecnorm, prefix, config):
    """Always save model + matching observation statistics + a verified pair manifest."""
    prefix = pathlib.Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(prefix))
    norm_path = prefix.with_name(prefix.name + "_vecnorm.pkl")
    vecnorm.save(str(norm_path))
    record = {"timesteps": model.num_timesteps, "config": config,
              "policy_sha256": hashlib.sha256(prefix.with_suffix(".zip").read_bytes()).hexdigest(),
              "vecnorm_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest()}
    write_json(prefix.with_name(prefix.name + "_checkpoint.json"), record)
    return record


def experiment_config(args, seed):
    from ur7e_bench.env import (SERVO_ACC_LIMIT, SERVO_BANDWIDTH, SERVO_DELAY_STEPS,
                                STREAM_HZ, UNSAFE_JOINT_ERR)
    from ur7e_bench.metrics import COST_PROTOCOL, FAILURE_COST, MAX_STREAM_COST, W_DTAU, W_TAU
    from ur7e_bench.model import PHYSICS_DT
    from ur7e_bench.randomization import (FRICTION_SCALE, GRIPPER_SCALE, PAYLOAD_RANGE_KG,
                                          TRAIN_SPEEDS, training_conditions)
    from ur7e_bench.rl_env import ACTION_SCALE, CONTROL_HZ, PREVIEW_H, REWARD_SCALE
    from ur7e_bench.constraints import (ACCELERATION_TOLERANCE, CONSTRAINT_PROTOCOL,
                                       PENALTY_INTERVAL_S, SPEED_TOLERANCE)
    from ur7e_bench.references import CIRCLE_CONFIG

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    paths = [*ROOT.glob("ur7e_bench/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("scripts/*.sh"), *ROOT.glob("ppo/*.py"), *ROOT.glob("ppo/*.sh"),
             *ROOT.glob("models/**/*.xml"), *ROOT.glob("models/**/*.stl"), ROOT / "requirements.txt",
             ROOT / "requirements-ppo.txt"]
    from ur7e_bench.policy_interface import TrackingCommand
    pure = args.control_mode == "pure_ppo"
    control_config = TrackingCommand(dict(mode=args.control_mode, **(
        {"velocity_scale": args.velocity_scale} if pure else {}))).config
    ppo = dict(n_steps=args.rollout_steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
               gamma=0.98 if pure else 1.0, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2, target_kl=0.02,
               n_epochs=10, vf_coef=0.5, max_grad_norm=0.5, normalize_advantage=True,
               policy_kwargs=dict(net_arch=dict(pi=[128, 128] if pure else [256, 256],
                                                vf=[128, 128] if pure else [256, 256]),
                                  log_std_init=args.log_std_init))
    conditions = training_conditions(args.validation_conditions, seed=args.validation_seed)
    config = dict(
        cost_protocol=COST_PROTOCOL, task=args.task, cost=args.cost, mode="velocity", seed=seed,
        control_config=control_config, reward_profile=args.reward_profile, zero_init_actor=args.zero_init_actor,
        algorithm="PPO", pure_ppo=pure,
        training_reset=dict(episode_steps=args.episode_steps,
                            random_start_probability=args.random_start_probability,
                            initial_error_std=args.initial_error_std,
                            plant_refresh_episodes=args.plant_refresh_episodes),
        learning_rate_final=args.learning_rate_final,
        constraint_protocol=CONSTRAINT_PROTOCOL, constraint_penalty_weight=args.constraint_penalty,
        constraint_tolerances=dict(speed_rad_s=SPEED_TOLERANCE, acceleration_rad_s2=ACCELERATION_TOLERANCE),
        constraint_penalty_interval_s=PENALTY_INTERVAL_S, constraint_offset_observer_gain=0.2,
        constraint_evaluation="raw command and measured velocity before clipping; nominal input-offset observer",
        trajectory_config=CIRCLE_CONFIG if args.task == "circle" else {"task": args.task},
        requested_transitions=args.steps, envs=args.envs, environment_seeds=[seed * 1000 + i for i in range(args.envs)],
        rate_hz=CONTROL_HZ, stream_hz=STREAM_HZ, physics_dt=PHYSICS_DT,
        observation_dim=90,
        observation_order=(["(q_ref-q)/0.05", "qd_ref", "q/pi", "qd", "(future_q-q_ref)/0.05", "previous_action"]
                           if pure else ["q_ref-q", "qd_ref-qd", "q", "qd", "future_q-q", "previous_action"]),
        preview_horizon=PREVIEW_H, preview_dt=1 / CONTROL_HZ, action_dim=6,
        action_scale=control_config.get("velocity_scale", control_config.get("residual_scale", ACTION_SCALE)),
        command_hold="full direct PPO command" if pure else "full command including feedforward", sensor_noise_std=1e-4,
        weights=dict(w_tau=W_TAU, w_dtau=W_DTAU, ori_lever_m=0.1 if args.cost == "pose" else 0.0),
        reward_scale=REWARD_SCALE, norm_obs=not pure, norm_reward=args.normalize_reward, clip_obs=10.0,
        reward_clipping="disabled",
        termination="natural completion and failure terminal; training fragment time limits truncated",
        failure_policy=dict(joint_error_rad=UNSAFE_JOINT_ERR, max_stream_cost=MAX_STREAM_COST,
                            failure_cost=FAILURE_COST, benchmark_failure_cost="infinity"),
        servo=dict(bandwidth=SERVO_BANDWIDTH, delay_steps=SERVO_DELAY_STEPS, accel_limit=SERVO_ACC_LIMIT),
        training_distribution=dict(speeds=TRAIN_SPEEDS, gripper_scale=GRIPPER_SCALE,
                                   payload_kg=PAYLOAD_RANGE_KG, friction_scale=FRICTION_SCALE),
        validation_seed=args.validation_seed, validation_noise_seeds=[30_000 + i for i in range(len(conditions))],
        validation_conditions=[dict(plant=p, speed=s) for p, s in conditions],
        selection=("fewest failures, then mean squared TCP RMSE" if args.reward_profile != "benchmark" else
                   "fewest validation failures, then lowest mean ppo_episode_cost (negative raw return)"),
        eval_every=args.eval_every, ppo=ppo, device="cpu", torch_threads=args.torch_threads,
        tensorboard_dir=str((args.tensorboard_dir or args.out_dir / "tensorboard") / f"ppo_seed{seed}"),
        log_interval_rollouts=1,
        python=sys.version, platform=platform.platform(), git_commit=git.stdout.strip(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(paths) if p.exists()},
        packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    )
    return json_value(config), conditions


def make_callback(prefix, vecnorm, config, conditions, reference_factory=None):
    """Build a validation/checkpoint callback without importing SB3 for normal module imports."""
    import numpy as np
    from stable_baselines3.common.callbacks import BaseCallback
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.env import STREAM_HZ, UREnv
    from ur7e_bench.metrics import episode_cost, ppo_episode_cost, tracking_metrics, training_episode_cost
    from ur7e_bench.rl_env import _reference

    reference_factory = reference_factory or (lambda speed: _reference(speed, config["task"]))
    validation = [(UREnv(plant=p, mode="velocity", sensor_noise_std=1e-4, seed=30_000 + i),
                   reference_factory(s), 30_000 + i) for i, (p, s) in enumerate(conditions)]

    class BenchmarkCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.started = time.perf_counter()
            self.validation_wall_s = 0.0
            self.stream_steps = self.physics_steps = self.episodes = self.failures = 0
            self.speed_violations = self.acceleration_violations = 0
            self.constraint_penalty_total = 0.0
            self.validation_stream_steps = self.validation_episodes = 0
            self.next_eval = config["eval_every"]
            self.best = (math.inf, math.inf)
            self.manifest = {"config": config, "status": "running", "checkpoints": []}
            self.history = prefix.with_name(prefix.name + "_validation.csv")
            self.history.write_text("", encoding="utf-8")

        def _on_training_start(self):
            self.validate()

        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                self.stream_steps += info["stream_steps"]
                self.physics_steps += info["physics_steps"]
                self.speed_violations += info["speed_constraint_count"]
                self.acceleration_violations += info["acceleration_constraint_count"]
                self.constraint_penalty_total += info["constraint_penalty"] + info["failure_constraint_penalty"]
                self.logger.record_mean("constraints/penalty_per_transition", info["constraint_penalty"])
                self.logger.record_mean("constraints/speed_count_per_transition", info["speed_constraint_count"])
                self.logger.record_mean("constraints/acceleration_count_per_transition", info["acceleration_constraint_count"])
                if done:
                    self.episodes += 1
                    self.failures += int(info["failed"])
                    self.logger.record_mean("safety/failure_rate", float(info["failed"]))
                    self.logger.record_mean("benchmark/ppo_episode_cost", info["ppo_episode_cost"])
                    self.logger.record_mean("benchmark/learning_episode_return", info["learning_episode_return"])
                    if not info["failed"]:
                        self.logger.record_mean("benchmark/episode_cost_completed", info["episode_cost"])
            return True

        def _on_rollout_start(self):
            # Called after the previous PPO update, so validation tests the updated policy.
            if self.num_timesteps >= self.next_eval:
                self.validate()

        def validate(self):
            t0 = time.perf_counter()
            ctrl = PolicyController(self.model, obs_mean=vecnorm.obs_rms.mean.copy() if vecnorm.norm_obs else None,
                                    obs_var=vecnorm.obs_rms.var.copy() if vecnorm.norm_obs else None, clip_obs=vecnorm.clip_obs,
                                    eps=vecnorm.epsilon, control_config=config.get("control_config"))
            rows = []
            for env, ref, noise_seed in validation:
                env.rng = np.random.default_rng(noise_seed)
                r = env.run(ctrl, ref, ori_lever_m=config["weights"]["ori_lever_m"])
                rows.append(dict(episode_cost=episode_cost(r, **config["weights"]),
                                 training_episode_cost=training_episode_cost(r, config["weights"]["ori_lever_m"]),
                                 ppo_episode_cost=ppo_episode_cost(r, config["constraint_penalty_weight"],
                                                                   ori_lever_m=config["weights"]["ori_lever_m"]),
                                 **tracking_metrics(r)))
                self.validation_stream_steps += len(r.t)
                self.validation_episodes += 1
            failures = sum(int(row["failed"]) for row in rows)
            finite_cost = float(np.mean([row["training_episode_cost"] for row in rows]))
            augmented_cost = float(np.mean([row["ppo_episode_cost"] for row in rows]))
            position_mse = float(np.mean([(row["ee_rmse_mm"] / 1000) ** 2 for row in rows]))
            score = (failures, position_mse if config.get("reward_profile", "benchmark") != "benchmark" else augmented_cost)
            record = dict(transitions=self.num_timesteps, failures=failures, episodes=len(rows),
                          failure_rate=failures / len(rows),
                          episode_cost=float(np.mean([row["episode_cost"] for row in rows])),
                          training_episode_cost=finite_cost,
                          ppo_episode_cost=augmented_cost,
                          speed_constraint_count=sum(row["speed_constraint_count"] for row in rows),
                          acceleration_constraint_count=sum(row["acceleration_constraint_count"] for row in rows),
                          ee_rmse_mm=float(np.mean([row["ee_rmse_mm"] for row in rows])),
                          position_mse_m2=position_mse,
                          wall_s=time.perf_counter() - self.started)
            for key, value in record.items():
                if key != "transitions" and math.isfinite(value):
                    self.logger.record("validation/" + key, value)
            self.logger.dump(step=self.num_timesteps)
            with self.history.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(record))
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(record)
            checkpoint = prefix.parent / (prefix.name + "_checkpoints") / f"step{self.num_timesteps}"
            save_checkpoint(self.model, vecnorm, checkpoint, config)
            self.manifest["checkpoints"].append(dict(path=str(checkpoint), validation=record))
            if score < self.best:
                self.best = score
                save_checkpoint(self.model, vecnorm, prefix, config)
                self.manifest["best"] = record
            self.next_eval = (self.num_timesteps // config["eval_every"] + 1) * config["eval_every"]
            self.validation_wall_s += time.perf_counter() - t0
            self.write_manifest()
            print(f"validation seed {config['seed']} step {self.num_timesteps}: "
                  f"failures={failures}/{len(rows)} cost={record['episode_cost']:.6g} "
                  f"TCP_RMSE={record['ee_rmse_mm']:.3f}mm ppo_cost={augmented_cost:.6g}", flush=True)

        def write_manifest(self):
            wall = time.perf_counter() - self.started
            self.manifest["budget"] = dict(transitions=self.num_timesteps, stream_steps=self.stream_steps,
                                           physics_steps=self.physics_steps, simulated_time_s=self.stream_steps / STREAM_HZ,
                                           completed_or_failed_episodes=self.episodes, failed_episodes=self.failures,
                                           speed_constraint_count=self.speed_violations,
                                           acceleration_constraint_count=self.acceleration_violations,
                                           constraint_penalty_total=self.constraint_penalty_total,
                                           wall_s=wall, validation_wall_s=self.validation_wall_s,
                                           training_wall_s=wall - self.validation_wall_s,
                                           validation_episodes=self.validation_episodes,
                                           validation_stream_steps=self.validation_stream_steps,
                                           validation_simulated_time_s=self.validation_stream_steps / STREAM_HZ)
            write_json(prefix.with_name(prefix.name + "_manifest.json"), self.manifest)

        def _on_training_end(self):
            self.validate()  # final update; the last rollout-end callback runs BEFORE that update
            save_checkpoint(self.model, vecnorm, prefix.with_name(prefix.name + "_final"), config)
            self.manifest["status"] = "complete"
            self.write_manifest()

    return BenchmarkCallback()


def configure_training_logger(prefix, tensorboard_dir):
    """Keep stdout/CSV logs and write live TensorBoard events in a separate directory."""
    from stable_baselines3.common.logger import TensorBoardOutputFormat, configure
    logger = configure(str(prefix.with_name(prefix.name + "_log")), ["stdout", "csv"])
    pathlib.Path(tensorboard_dir).mkdir(parents=True, exist_ok=True)
    logger.output_formats.append(TensorBoardOutputFormat(str(tensorboard_dir)))
    return logger


def snapshot_sources(prefix, config):
    """Save text sources as JSON and binary model assets byte-for-byte."""
    text_sources = {}
    for rel in config["source_sha256"]:
        source = ROOT / rel
        if source.suffix == ".stl":
            destination = prefix.with_name(prefix.name + "_source_assets") / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
        else:
            text_sources[rel] = source.read_text(encoding="utf-8")
    write_json(prefix.with_name(prefix.name + "_source.json"), text_sources)


def train(args, seed):
    import torch

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
    torch.set_num_threads(args.torch_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_dir / f"ppo_seed{seed}"
    if not args.overwrite and (prefix.with_suffix(".zip").exists()
                               or prefix.with_name(prefix.name + "_manifest.json").exists()):
        raise FileExistsError(f"{prefix} already exists; choose --out-dir or explicitly use --overwrite")
    config, conditions = experiment_config(args, seed)
    config["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    diff = subprocess.run(["git", "diff", "--binary"], cwd=ROOT, text=True, capture_output=True)
    prefix.with_name(prefix.name + "_source.patch").write_text(diff.stdout, encoding="utf-8")
    snapshot_sources(prefix, config)
    prefix.with_name(prefix.name + "_requirements.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in sorted(config["packages"].items())) + "\n",
        encoding="utf-8")
    venv = VecMonitor(SubprocVecEnv([make_env(i, seed, args.task, args.cost, args.constraint_penalty,
                                             config["control_config"], args.reward_profile, config["training_reset"])
                                    for i in range(args.envs)]),
                      filename=str(prefix.with_name(prefix.name + "_monitor.csv")),
                      info_keywords=("episode_cost", "training_episode_cost", "ppo_episode_cost", "failed"))
    venv = VecNormalize(venv, norm_obs=config["norm_obs"], norm_reward=args.normalize_reward,
                        clip_obs=10.0, clip_reward=float("inf"), gamma=config["ppo"]["gamma"])
    try:
        ppo_kwargs = dict(config["ppo"])
        initial_lr, final_lr = args.learning_rate, args.learning_rate_final
        ppo_kwargs["learning_rate"] = lambda remaining: final_lr + (initial_lr - final_lr) * remaining
        model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=1, **ppo_kwargs)
        if args.zero_init_actor:
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
        venv.seed(seed * 1000)  # override SB3's default seed+rank to match the recorded worker seeds
        model.set_logger(configure_training_logger(prefix, config["tensorboard_dir"]))
        callback = make_callback(prefix, venv, config, conditions)
        try:
            model.learn(total_timesteps=args.steps, callback=callback, log_interval=1)
        except KeyboardInterrupt:
            save_checkpoint(model, venv, prefix.with_name(prefix.name + "_interrupted"), config)
            callback.manifest["status"] = "interrupted"
            callback.write_manifest()
            raise
        except Exception as exc:
            callback.manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            callback.write_manifest()
            raise
    finally:
        if "model" in locals():
            model.logger.close()
        venv.close()


def preflight(args):
    """Actual reference/servo smoke checks without learning or saving policy files."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO  # validate the training dependency before launching workers
    from ur7e_bench.model import NOMINAL
    from ur7e_bench.randomization import TRAIN_SPEEDS
    from ur7e_bench.rl_env import URTrackingEnv

    torch.set_num_threads(args.torch_threads)
    rows = []
    for speed in TRAIN_SPEEDS:
        env = URTrackingEnv(task=args.task, cost=args.cost, plant=NOMINAL, randomize=False,
                            sensor_noise_std=0, constraint_penalty_weight=args.constraint_penalty,
                            control_config=dict(mode=args.control_mode, **(
                                {"velocity_scale": args.velocity_scale} if args.control_mode == "pure_ppo" else {})),
                            reward_profile=args.reward_profile)
        obs, _ = env.reset(seed=0, options={"speed": speed})
        total_reward = 0.0
        while True:
            if obs.shape != (90,) or not np.all(np.isfinite(obs)):
                raise RuntimeError("reference preflight produced an invalid policy observation")
            # Exercise the reference/servo channel only. This analytic signal is
            # never used for a PPO rollout, weight initialization, or supervision.
            action = (env.ref.at(env.sim.data.time)[1] / args.velocity_scale
                      if args.control_mode == "pure_ppo" else np.zeros(6))
            if np.max(np.abs(action)) > 1:
                raise RuntimeError("velocity scale cannot cover the reference; increase --velocity-scale")
            obs, reward, terminated, truncated, info = env.step(action.astype(np.float32))
            total_reward += reward
            if terminated or truncated:
                break
        if info["failed"]:
            raise RuntimeError(f"reference/servo check failed at speed {speed}: {info['failure_reason']}")
        if args.reward_profile == "benchmark" and not np.isclose(total_reward, -info["ppo_episode_cost"]):
            raise RuntimeError("preflight return does not match the configured PPO objective")
        rows.append(dict(speed=speed, stream_steps=env.stream_steps,
                         episode_cost=info["episode_cost"], ppo_episode_cost=info["ppo_episode_cost"]))
        env.close()
    print(json.dumps(dict(task=args.task, constraint_penalty=args.constraint_penalty, checks=rows), indent=2))
    print("Training preflight passed. No learning run was started.")


def main():
    args = parse_args()
    if args.check_only:
        try:
            preflight(args)
        except (ImportError, OSError) as exc:
            cause = exc.__cause__ or exc.__context__
            details = str(exc) + (f" ({cause})" if cause is not None else "")
            raise SystemExit(f"Training preflight blocked by a runtime dependency: {details}\n"
                             "Use an approved working MuJoCo/Python runtime with requirements-ppo.txt installed. "
                             "No training was started.") from exc
        return
    for seed in args.seeds or [args.seed]:
        train(args, seed)


if __name__ == "__main__":
    main()

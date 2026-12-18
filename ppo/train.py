"""Train a PPO tracking policy on CPU with Stable-Baselines3 (works on Windows).

Usage: python scripts/train_ppo.py --steps 1000000 --envs 8 --seeds 0 1 2
Install requirements-ppo.txt first. See docs/PPO_BENCHMARK.md for the protocol.

The default shaped reward rescales the shared stream cost and failure/constraint
charges; exact mode retains the raw benchmark mapping. VecNormalize normalizes
observations and, in shaped mode, rewards. Every saved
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
             constraint_penalty_weight=DEFAULT_CONSTRAINT_PENALTY, reward_mode="shaped", interface="v1",
             residual_base=None, residual_params=None, residual_scale=None, feasible_ref=False):
    def _init():
        from ur7e_bench.rl_env import URTrackingEnv
        return URTrackingEnv(seed=seed * 1000 + rank, task=task, cost=cost,
                             constraint_penalty_weight=constraint_penalty_weight, reward_mode=reward_mode,
                             interface=interface, residual_base=residual_base,
                             residual_params=residual_params, residual_scale=residual_scale,
                             feasible_ref=feasible_ref)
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
    ap.add_argument("--rollout-steps", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--validation-conditions", type=int, default=6)
    ap.add_argument("--validation-seed", type=int, default=20_000)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "ppo/models")
    ap.add_argument("--tensorboard-dir", type=pathlib.Path,
                    help="event root (default: out-dir/tensorboard), one subdirectory per seed")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reward", choices=("shaped", "exact", "tracking", "tracking_shared_cost"), default="shaped",
                    help="training reward: 'shaped' (learnable scale, default) or 'exact' (raw shared "
                         "objective), 'tracking' (integration joint/TCP/velocity bonuses), or "
                         "'tracking_shared_cost' (20/3 mm shared-cost bonuses); "
                         "checkpoints are always selected on the exact objective")
    ap.add_argument("--constraint-penalty", type=float, default=DEFAULT_CONSTRAINT_PENALTY,
                    help="negative reward per violating joint/constraint per 20 ms (0 disables)")
    ap.add_argument("--interface", choices=("v1", "v2", "r100", "r250", "t1", "t2"), default="v1",
                    help="policy interface: v1 = original 90 obs at 50 Hz; v2 = + integral-of-error "
                         "features at 100 Hz decisions; r100 / r250 = v1 deciding at 100 / 250 Hz (rate check); t1 = v2 on the TORQUE interface (torque "
                         "correction on the reference's inverse-dynamics feedforward); t2 = torque "
                         "with PD-target actions (fixed joint PD towards q_ref + 0.02 rad x action) "
                         "(policy_interface.INTERFACES)")
    ap.add_argument("--log-std-init", type=float, default=-1.0,
                    help="initial log std of the Gaussian policy (default -1.0, std 0.37); lower = "
                         "gentler initial exploration")
    ap.add_argument("--lr-schedule", choices=("constant", "linear"), default="constant",
                    help="learning rate: constant 3e-4, or linear decay 3e-4 -> 0 over the run")
    ap.add_argument("--ppo-profile", choices=("standard", "precision"), default="standard",
                    help="precision: actor LR 1e-4 -> 3e-5, independent critic LR 3e-4, "
                         "clip 0.1, KL target 0.01, initial log std -2; shared reward/interface unchanged")
    ap.add_argument("--residual-base", metavar="CONTROLLER",
                    help="residual RL: learn a correction on top of this tuned velocity controller, e.g. "
                         "\"PID+ModelFF (feasible ref)\"; its gains come from results/tuned_gains_velocity_dr*.json "
                         "for --task/--cost (tuning seed = training seed mod number of tuning seeds)")
    ap.add_argument("--residual-scale", type=float, default=None,
                    help="residual correction, rad/s per unit action (default learned.RESIDUAL_SCALE = 0.05)")
    ap.add_argument("--feasible-ref", action="store_true",
                    help="track the speed/acceleration-feasible re-planned joint reference, as the "
                         "'(feasible ref)' classical controllers do (evaluated as 'PPO (feasible ref)')")
    ap.add_argument("--check-only", action="store_true", help="check dependencies and reference rollouts; do not train")
    args = ap.parse_args(argv)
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
    if args.residual_base and args.interface != "v1":
        ap.error("--residual-base uses the v1 interface")
    if args.reward in ("tracking", "tracking_shared_cost") and args.residual_base:
        ap.error("--reward tracking is a pure PPO experiment without a residual base")
    return args


def _residual_default():
    from ur7e_bench.controllers.learned import RESIDUAL_SCALE
    return RESIDUAL_SCALE


def residual_gains(args, seed):
    """(params, gains file name, its sha256, tuning seed) of the residual base for this training seed."""
    if not args.residual_base:
        return None, None, None, None
    sfx = ("" if args.task == "figure8" else "_" + args.task) + ("" if args.cost == "position" else "_" + args.cost)
    path = ROOT / "results" / f"tuned_gains_velocity_dr{sfx}.json"
    if not path.exists():
        raise SystemExit(f"{path.name} not found: tune the base controller first")
    tuned = json.loads(path.read_text())
    runs = tuned["controllers"].get(args.residual_base)
    if not runs:
        raise SystemExit(f"{args.residual_base!r} is not in {path.name}")
    if tuned.get("constraint_penalty_weight") != args.constraint_penalty:
        raise SystemExit("residual base was tuned with a different constraint penalty")
    run = runs[seed % len(runs)]
    return (dict(run["best_params"]), path.name, hashlib.sha256(path.read_bytes()).hexdigest(), run["seed"])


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


# interfaces whose gamma / GAE lambda are scaled per decision to the 50 Hz time horizon
RATE_SCALED_INTERFACES = ("r100", "r250")


def experiment_config(args, seed):
    from ur7e_bench.env import (MEASURED_JOINT_NOISE_STD, SERVO_ACC_LIMIT, SERVO_BANDWIDTH, SERVO_DELAY_STEPS,
                                STREAM_HZ, UNSAFE_JOINT_ERR)
    from ur7e_bench.metrics import COST_PROTOCOL, FAILURE_COST, MAX_STREAM_COST, W_DTAU, W_TAU
    from ur7e_bench.model import PHYSICS_DT
    from ur7e_bench.randomization import (FRICTION_SCALE, GRIPPER_SCALE, PAYLOAD_RANGE_KG,
                                          TRAIN_SPEEDS, training_conditions)
    from ur7e_bench.rl_env import ACTION_SCALE, PREVIEW_H, REWARD_SCALE
    from ur7e_bench.policy_interface import INTEGRAL_LIMIT, PREVIEW_DT, interface_spec
    spec = interface_spec(args.interface)
    from ur7e_bench.constraints import (ACCELERATION_TOLERANCE, CONSTRAINT_PROTOCOL,
                                       PENALTY_INTERVAL_S, SPEED_TOLERANCE)
    from ur7e_bench.references import CIRCLE_CONFIG

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    paths = [*ROOT.glob("ur7e_bench/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("scripts/*.sh"), *ROOT.glob("ppo/*.py"), *ROOT.glob("ppo/*.sh"),
             *ROOT.glob("models/**/*.xml"), *ROOT.glob("models/**/*.stl"), ROOT / "requirements.txt",
             ROOT / "requirements-ppo.txt"]
    # model._generated_*.xml are temporary files that parallel tuning jobs create and delete
    paths = [p for p in paths if not p.name.startswith("_generated")]
    ppo = dict(n_steps=args.rollout_steps, batch_size=args.batch_size, learning_rate=3e-4,
               # shaped/tracking (and the reward variants): 0.98 per 20 ms decision (~1 s horizon); v2/t1/t2
               # decide every 10 ms -> 0.99; GAE lambda 0.95. Only the rate-check interfaces r100/r250 scale
               # gamma and GAE lambda per decision so both cover the same time as at 50 Hz (r100: 0.98995, 0.9747)
               gamma=((0.98 ** (50.0 / spec["rate_hz"])) if args.interface in RATE_SCALED_INTERFACES
                      else (0.98 if spec["rate_hz"] <= 50 else 0.99))
               if args.reward != "exact" else 1.0,
               gae_lambda=(0.95 ** (50.0 / spec["rate_hz"])) if args.interface in RATE_SCALED_INTERFACES else 0.95,
               ent_coef=0.0,
               clip_range=0.2, target_kl=0.02,
               n_epochs=10, vf_coef=0.5, max_grad_norm=0.5, normalize_advantage=True,
               policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=args.log_std_init))
    precision = args.ppo_profile == "precision"
    if precision:
        ppo.update(learning_rate=1e-4, clip_range=0.1, target_kl=0.01)
        ppo["policy_kwargs"]["log_std_init"] = -2.0
    conditions = training_conditions(args.validation_conditions, seed=args.validation_seed)
    base_params, base_file, base_sha, base_seed = residual_gains(args, seed)
    config = dict(
        residual_base=args.residual_base, residual_base_params=base_params,
        residual_scale=(args.residual_scale if args.residual_scale is not None else _residual_default())
        if args.residual_base else None, residual_base_gains_file=base_file,
        residual_base_gains_sha256=base_sha, residual_base_tuning_seed=base_seed,
        cost_protocol=COST_PROTOCOL, task=args.task, cost=args.cost, mode="velocity", seed=seed,
        constraint_protocol=CONSTRAINT_PROTOCOL, constraint_penalty_weight=args.constraint_penalty,
        constraint_tolerances=dict(speed_rad_s=SPEED_TOLERANCE, acceleration_rad_s2=ACCELERATION_TOLERANCE),
        constraint_penalty_interval_s=PENALTY_INTERVAL_S, constraint_offset_observer_gain=0.2,
        constraint_evaluation="raw command and measured velocity before clipping; nominal input-offset observer",
        trajectory_config=CIRCLE_CONFIG if args.task == "circle" else {"task": args.task},
        requested_transitions=args.steps, envs=args.envs, environment_seeds=[seed * 1000 + i for i in range(args.envs)],
        policy_interface=args.interface, lr_schedule="linear_floor" if precision else args.lr_schedule,
        log_std_init=ppo["policy_kwargs"]["log_std_init"], feasible_ref=bool(args.feasible_ref),
        ppo_profile=args.ppo_profile,
        optimizer=dict(implementation="ppo.precision.PrecisionPPO" if precision else "stable_baselines3.PPO",
                       actor_learning_rate_initial=ppo["learning_rate"],
                       actor_learning_rate_final=3e-5 if precision else (0.0 if args.lr_schedule == "linear" else ppo["learning_rate"]),
                       critic_learning_rate=3e-4 if precision else "same as actor",
                       critic_continues_after_actor_kl_stop=precision),
        rate_hz=spec["rate_hz"], stream_hz=STREAM_HZ, physics_dt=PHYSICS_DT,
        observation_dim=spec["obs_dim"],
        observation_order=["q_ref-q", "qd_ref-qd", "q", "qd", "future_q-q", "previous_action"]
        + (["integral(q_ref-q)/integral_limit"] if spec["integral"] else []),
        integral_limit=INTEGRAL_LIMIT if spec["integral"] else None,
        preview_horizon=PREVIEW_H, preview_dt=PREVIEW_DT, action_dim=6, action_scale=ACTION_SCALE,
        command_hold="full command including feedforward", sensor_noise_std=MEASURED_JOINT_NOISE_STD,
        weights=dict(w_tau=W_TAU, w_dtau=W_DTAU, ori_lever_m=0.1 if args.cost == "pose" else 0.0),
        reward_scale=REWARD_SCALE, reward_mode=args.reward, norm_obs=True,
        norm_reward=args.reward != "exact", clip_obs=10.0, clip_reward=100.0,
        training_reward_profile=("shared-cost-multiscale-v1" if args.reward == "tracking_shared_cost"
                                 else "joint-tcp-velocity-v1" if args.reward == "tracking" else args.reward),
        training_reward_parameters=(dict(broad_width_m=0.02, fine_width_m=0.003, fine_weight=0.5,
                                         violation_exponent=0.1, failure_reward=-5.0,
                                         raw_joint_reference_bonus=False)
                                    if args.reward == "tracking_shared_cost" else None),
        termination="natural completion and failure are terminal; truncated=False",
        failure_policy=dict(joint_error_rad=UNSAFE_JOINT_ERR, max_stream_cost=MAX_STREAM_COST,
                            failure_cost=FAILURE_COST, benchmark_failure_cost="infinity"),
        servo=dict(bandwidth=SERVO_BANDWIDTH, delay_steps=SERVO_DELAY_STEPS, accel_limit=SERVO_ACC_LIMIT),
        training_distribution=dict(speeds=TRAIN_SPEEDS, gripper_scale=GRIPPER_SCALE,
                                   payload_kg=PAYLOAD_RANGE_KG, friction_scale=FRICTION_SCALE),
        validation_seed=args.validation_seed, validation_noise_seeds=[30_000 + i for i in range(len(conditions))],
        validation_conditions=[dict(plant=p, speed=s) for p, s in conditions],
        selection="fewest validation failures, then lowest mean ppo_episode_cost (negative raw return)",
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
    from ur7e_bench.env import MEASURED_JOINT_NOISE_STD, STREAM_HZ, UREnv
    from ur7e_bench.metrics import episode_cost, ppo_episode_cost, tracking_metrics, training_episode_cost
    from ur7e_bench.rl_env import _reference

    reference_factory = reference_factory or (lambda speed: _reference(speed, config["task"]))
    from ur7e_bench.policy_interface import interface_spec
    # validate in the command mode the policy outputs (torque for t1/t2): checkpoint selection
    # must see the same interface as training and the held-out evaluation
    val_mode = interface_spec(config.get("policy_interface", "v1"))["output"]
    validation = [(UREnv(plant=p, mode=val_mode, sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=30_000 + i),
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
                    if not info["failed"]:
                        self.logger.record_mean("benchmark/episode_cost_completed", info["episode_cost"])
            return True

        def _on_rollout_start(self):
            # Called after the previous PPO update, so validation tests the updated policy.
            if self.num_timesteps >= self.next_eval:
                self.validate()

        def validate(self):
            t0 = time.perf_counter()
            stats = dict(obs_mean=vecnorm.obs_rms.mean.copy(), obs_var=vecnorm.obs_rms.var.copy(),
                         clip_obs=vecnorm.clip_obs, eps=vecnorm.epsilon)
            if config.get("residual_base"):
                from ur7e_bench.controllers.factory import make_controller
                from ur7e_bench.controllers.learned import ResidualPolicyController
                ctrl = ResidualPolicyController(make_controller(config["residual_base"],
                                                                config["residual_base_params"]),
                                                self.model, scale=config["residual_scale"], **stats)
            else:
                ctrl = PolicyController(self.model, interface=config.get("policy_interface", "v1"), **stats)
                if config.get("feasible_ref"):
                    from ur7e_bench.controllers.factory import FeasibleReference
                    ctrl = FeasibleReference(ctrl, max(config["weights"]["ori_lever_m"] ** 2, 1e-4))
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
            score = (failures, augmented_cost)
            record = dict(transitions=self.num_timesteps, failures=failures, episodes=len(rows),
                          failure_rate=failures / len(rows),
                          episode_cost=float(np.mean([row["episode_cost"] for row in rows])),
                          training_episode_cost=finite_cost,
                          ppo_episode_cost=augmented_cost,
                          speed_constraint_count=sum(row.get("speed_constraint_count", 0) for row in rows),  # none on torque
                          acceleration_constraint_count=sum(row.get("acceleration_constraint_count", 0) for row in rows),
                          ee_rmse_mm=float(np.mean([row["ee_rmse_mm"] for row in rows])),
                          ori_rms_deg=float(np.mean([row.get("ori_rms_deg", np.nan) for row in rows])),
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
                  f"ppo_cost={augmented_cost:.6g}", flush=True)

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
    # text sources only: the meshes (.stl) are binary and are pinned by their hash in the manifest
    write_json(prefix.with_name(prefix.name + "_source.json"),
               {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in config["source_sha256"]
                if pathlib.Path(rel).suffix.lower() != ".stl" and (ROOT / rel).exists()})
    prefix.with_name(prefix.name + "_requirements.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in sorted(config["packages"].items())) + "\n",
        encoding="utf-8")
    venv = VecMonitor(SubprocVecEnv([make_env(i, seed, args.task, args.cost, args.constraint_penalty, args.reward,
                                              args.interface, args.residual_base, config["residual_base_params"],
                                              config["residual_scale"], args.feasible_ref)
                                    for i in range(args.envs)]),
                      filename=str(prefix.with_name(prefix.name + "_monitor.csv")),
                      info_keywords=("episode_cost", "training_episode_cost", "ppo_episode_cost", "failed"))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=config["norm_reward"], clip_obs=10.0,
                        clip_reward=100.0, gamma=config["ppo"]["gamma"])
    try:
        ppo_kwargs = dict(config["ppo"])
        model_class = PPO
        if config["ppo_profile"] == "precision":
            from ppo.precision import LinearFloorSchedule, PrecisionPPO
            model_class = PrecisionPPO
            ppo_kwargs["learning_rate"] = LinearFloorSchedule()
            ppo_kwargs["critic_learning_rate"] = config["optimizer"]["critic_learning_rate"]
        if config["lr_schedule"] == "linear":
            lr0 = ppo_kwargs["learning_rate"]
            ppo_kwargs["learning_rate"] = lambda progress_remaining: lr0 * progress_remaining
        model = model_class("MlpPolicy", venv, seed=seed, device="cpu", verbose=1, **ppo_kwargs)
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
        # exact mode: checks that the raw return equals the shared objective exactly
        env = URTrackingEnv(task=args.task, cost=args.cost, plant=NOMINAL, randomize=False,
                            sensor_noise_std=0, constraint_penalty_weight=args.constraint_penalty,
                            reward_mode="exact", interface=args.interface,
                            residual_base=args.residual_base, residual_params=residual_gains(args, 0)[0],
                            residual_scale=args.residual_scale, feasible_ref=args.feasible_ref)
        dim = env.observation_space.shape[0]
        obs, _ = env.reset(seed=0, options={"speed": speed})
        total_reward = 0.0
        while True:
            if obs.shape != (dim,) or not np.all(np.isfinite(obs)):
                raise RuntimeError("reference preflight produced an invalid policy observation")
            obs, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
            total_reward += reward
            if terminated or truncated:
                break
        if info["failed"]:
            raise RuntimeError(f"zero-residual reference check failed at speed {speed}: {info['failure_reason']}")
        if not np.isclose(total_reward, -info["ppo_episode_cost"]):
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

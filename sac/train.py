"""Train standalone SAC with the PPO tracking environment and 128 x 128 networks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import train_ppo as shared


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", choices=("circle", "figure8", "wrist"), default="circle")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "sac/models")
    parser.add_argument("--logs-dir", type=Path, default=ROOT / "sac/logs")
    parser.add_argument("--buffer-size", type=int, default=300_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--learning-rate-final", type=float, default=3e-5)
    parser.add_argument("--gradient-steps", type=int, default=-1,
                        help="-1 gives one gradient update per collected transition")
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--validation-conditions", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    for key in ("steps", "envs", "buffer_size", "batch_size", "eval_every", "validation_conditions"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if args.seed < 0 or args.learning_starts < 0:
        parser.error("seed and learning-starts must be nonnegative")
    if args.gradient_steps != -1 and args.gradient_steps <= 0:
        parser.error("gradient-steps must be -1 or positive")
    if args.buffer_size < max(args.batch_size, args.envs):
        parser.error("buffer-size must cover batch-size and envs")
    if args.steps % args.envs:
        parser.error("steps must be divisible by envs for an exact transition budget")
    if not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.learning_rate_final)):
        parser.error("learning rates must be positive and finite")
    if args.learning_rate_final > args.learning_rate:
        parser.error("learning-rate-final cannot exceed learning-rate")
    return args


def experiment_config(args):
    # Reuse the PPO task's physical protocol, reset distribution and validation
    # bank. PPO-specific optimization settings are removed from the SAC record.
    base = shared.parse_args(["--task", args.task, "--steps", str(args.steps),
                              "--envs", str(args.envs), "--seed", str(args.seed),
                              "--rollout-steps", "500", "--batch-size", "500",
                              "--eval-every", str(args.eval_every),
                              "--validation-conditions", str(args.validation_conditions),
                              "--no-normalize-reward", "--out-dir", str(args.models_dir)])
    config, conditions = shared.experiment_config(base, args.seed)
    config.pop("ppo")
    config.pop("zero_init_actor")
    config.pop("log_interval_rollouts")
    config.update(algorithm="SAC", pure_ppo=False, standalone_learned_controller=True,
                  command_hold="full direct SAC command", learning_rate_final=args.learning_rate_final,
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  tensorboard_dir=str(args.logs_dir / "tensorboard" / f"{args.task}_seed{args.seed}"),
                  sac=dict(learning_rate=args.learning_rate, buffer_size=args.buffer_size,
                           learning_starts=args.learning_starts, batch_size=args.batch_size,
                           gamma=.98, tau=.005, train_freq=1, gradient_steps=args.gradient_steps,
                           ent_coef="auto_0.01", target_entropy="auto", target_update_interval=1,
                           policy_kwargs=dict(net_arch=dict(pi=[128, 128], qf=[128, 128]),
                                              activation_fn="Tanh", n_critics=2)),
                  initial_actor_log_std=-1.8,
                  replay_buffer_saved=False)
    for source in (ROOT / "sac").glob("*.py"):
        config["source_sha256"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    return config, conditions


def make_model(config, env, seed=0):
    import torch
    from stable_baselines3 import SAC

    settings = dict(config["sac"])
    settings["policy_kwargs"] = dict(settings["policy_kwargs"], activation_fn=torch.nn.Tanh)
    initial_lr, final_lr = settings["learning_rate"], config["learning_rate_final"]
    settings["learning_rate"] = lambda remaining: final_lr + (initial_lr - final_lr) * remaining
    model = SAC("MlpPolicy", env, seed=seed, device="cpu", verbose=1, **settings)
    # SAC's ordinary Gaussian has a learned log-std head; log_std_init alone
    # only configures SB3's gSDE path. Initialize the actual head explicitly.
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(config["initial_actor_log_std"])
    return model


def train(args):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(1)
    run_dir = args.models_dir / f"{args.task}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prefix = run_dir / f"sac_seed{args.seed}"
    if not args.overwrite and any(run_dir.glob(f"sac_seed{args.seed}*")):
        raise FileExistsError(f"{run_dir} already contains a run; choose --models-dir or --overwrite")
    config, conditions = experiment_config(args)
    shared.write_json(run_dir / "config.json", config)
    shared.snapshot_sources(prefix, config)
    factories = [shared.make_env(i, args.seed, args.task, "position", config["constraint_penalty_weight"],
                                 config["control_config"], config["reward_profile"], config["training_reset"])
                 for i in range(args.envs)]
    workers = DummyVecEnv(factories) if args.envs == 1 else SubprocVecEnv(factories)
    env = VecNormalize(VecMonitor(workers), norm_obs=False, norm_reward=False, gamma=.98)
    model = callback = None
    try:
        model = make_model(config, env, args.seed)
        env.seed(args.seed * 1000)
        model.set_logger(shared.configure_training_logger(
            args.logs_dir / f"{args.task}_sac_seed{args.seed}", config["tensorboard_dir"]))
        # predict() and callback lifecycle are shared by SB3 PPO and SAC.
        callback = shared.make_callback(prefix, env, config, conditions)
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=10)
    except BaseException as exc:
        if model is not None:
            shared.save_checkpoint(model, env, prefix.with_name(prefix.name + "_interrupted"), config)
        if callback is not None:
            callback.manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                     error=f"{type(exc).__name__}: {exc}")
            callback.write_manifest()
        raise
    finally:
        if model is not None:
            model.logger.close()
        env.close()


if __name__ == "__main__":
    train(parse_args())

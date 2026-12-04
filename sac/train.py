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

from ppo import train as shared

BENCHMARK_PROFILE = "integration-shared-v1"


def build_parser(*, description=__doc__, tasks=("circle", "figure8", "wrist"),
                 rewards=("shaped", "exact", "tracking", "tracking_shared_cost")):
    """Expose the common SAC options to runners that share the optimizer protocol."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--envs", type=int, default=None)
    parser.add_argument("--sac-profile", choices=("standard", "batched", "fast"), default="standard",
                        help="standard: original SAC; batched: same update ratio; fast: one update per four transitions")
    parser.add_argument("--train-freq", type=int, default=None,
                        help="environment steps per collection block (per environment)")
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--vec-env", choices=("auto", "dummy", "subproc"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", choices=tasks, default="figure8")
    parser.add_argument("--cost", choices=("position", "pose"), default="position")
    parser.add_argument("--reward", choices=rewards, default="shaped")
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument("--buffer-size", type=int, default=300_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--learning-rate-final", type=float, default=3e-5)
    parser.add_argument("--gradient-steps", type=int, default=None,
                        help="-1 gives one gradient update per collected transition")
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--validation-conditions", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser


def parse_args(argv=None, *, parser=None):
    parser = build_parser() if parser is None else parser
    args = parser.parse_args(argv)
    if args.envs is None:
        args.envs = 4 if args.sac_profile == "standard" else 1
    if args.train_freq is None:
        args.train_freq = 1 if args.sac_profile == "standard" else 4
    if args.gradient_steps is None:
        args.gradient_steps = args.envs if args.sac_profile == "fast" else -1
    if args.models_dir is None:
        args.models_dir = ROOT / ("sac/models/frozen" if args.sac_profile == "standard"
                                  else f"sac/models/{args.sac_profile}")
    if args.logs_dir is None:
        args.logs_dir = ROOT / ("sac/logs" if args.sac_profile == "standard"
                                else f"sac/logs/{args.sac_profile}")
    for key in ("steps", "envs", "buffer_size", "batch_size", "eval_every", "validation_conditions",
                "train_freq", "torch_threads"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if args.seed < 0 or args.learning_starts < 0:
        parser.error("seed and learning-starts must be nonnegative")
    if args.gradient_steps != -1 and args.gradient_steps <= 0:
        parser.error("gradient-steps must be -1 or positive")
    if args.buffer_size < max(args.batch_size, args.envs):
        parser.error("buffer-size must cover batch-size and envs")
    if args.steps % (args.envs * args.train_freq):
        parser.error("steps must be divisible by envs * train-freq for an exact transition budget")
    if not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.learning_rate_final)):
        parser.error("learning rates must be positive and finite")
    if args.learning_rate_final > args.learning_rate:
        parser.error("learning-rate-final cannot exceed learning-rate")
    return args


def experiment_config(args):
    # Use integration's unchanged environment, reward and validation bank.
    base = shared.parse_args(["--task", args.task, "--cost", args.cost, "--reward", args.reward,
                              "--steps", str(args.steps),
                              "--envs", str(args.envs), "--seed", str(args.seed),
                              "--rollout-steps", "500", "--batch-size", "500",
                              "--eval-every", str(args.eval_every),
                              "--validation-conditions", str(args.validation_conditions),
                              "--out-dir", str(args.models_dir)])
    config, conditions = shared.experiment_config(base, args.seed)
    config.pop("ppo")
    config.pop("log_interval_rollouts")
    config.pop("ppo_profile", None)
    config["optimizer"] = dict(implementation="stable_baselines3.SAC",
                                learning_rate_initial=args.learning_rate,
                                learning_rate_final=args.learning_rate_final)
    config.update(algorithm="SAC", benchmark_profile=BENCHMARK_PROFILE,
                  sac_profile=args.sac_profile, device_requested=args.device, device=args.device,
                  torch_threads=args.torch_threads,
                  vector_environment=("dummy" if args.envs == 1 else "subproc") if args.vec_env == "auto" else args.vec_env,
                  gradient_updates_per_transition=(1. if args.gradient_steps == -1
                        else args.gradient_steps / (args.train_freq * args.envs)),
                  learning_rate_final=args.learning_rate_final,
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  tensorboard_dir=str(args.logs_dir / "tensorboard" / f"{args.task}_{args.cost}_seed{args.seed}"),
                  sac=dict(learning_rate=args.learning_rate, buffer_size=args.buffer_size,
                           learning_starts=args.learning_starts, batch_size=args.batch_size,
                           gamma=.98 if args.reward != "exact" else 1.0,
                           tau=.005, train_freq=args.train_freq, gradient_steps=args.gradient_steps,
                           ent_coef="auto_0.01", target_entropy="auto", target_update_interval=1,
                           policy_kwargs=dict(net_arch=dict(pi=[128, 128], qf=[128, 128]),
                                              activation_fn="Tanh", n_critics=2)),
                  initial_actor_log_std=-1.8,
                  replay_buffer_saved=False)
    config["lr_schedule"] = "linear_to_final"
    for source in [*(ROOT / "sac").glob("*.py"), ROOT / "sac/requirements.txt"]:
        config["source_sha256"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    return config, conditions


def snapshot_sources(prefix, config):
    """Save sources and matching binary assets without changing shared code."""
    text_sources = {}
    for relative in config["source_sha256"]:
        source = ROOT / relative
        if source.suffix.lower() == ".stl":
            destination = prefix.with_name(prefix.name + "_source_assets") / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
        else:
            text_sources[relative] = source.read_text(encoding="utf-8")
    shared.write_json(prefix.with_name(prefix.name + "_source.json"), text_sources)


def make_model(config, env, seed=0):
    import torch
    from stable_baselines3 import SAC

    settings = dict(config["sac"])
    settings["policy_kwargs"] = dict(settings["policy_kwargs"], activation_fn=torch.nn.Tanh)
    initial_lr, final_lr = settings["learning_rate"], config["learning_rate_final"]
    settings["learning_rate"] = lambda remaining: final_lr + (initial_lr - final_lr) * remaining
    if config.get("device") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but this PyTorch runtime has no CUDA device")
    model = SAC("MlpPolicy", env, seed=seed, device=config.get("device", "cpu"), verbose=1, **settings)
    # SAC's ordinary Gaussian has a learned log-std head; log_std_init alone
    # only configures SB3's gSDE path. Initialize the actual head explicitly.
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(config["initial_actor_log_std"])
    return model


def train(args):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(args.torch_threads)
    run_dir = args.models_dir / f"{args.task}_{args.cost}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prefix = run_dir / f"sac_seed{args.seed}"
    if not args.overwrite and any(run_dir.glob(f"sac_seed{args.seed}*")):
        raise FileExistsError(f"{run_dir} already contains a run; choose --models-dir or --overwrite")
    config, conditions = experiment_config(args)
    shared.write_json(run_dir / "config.json", config)
    snapshot_sources(prefix, config)
    factories = [shared.make_env(i, args.seed, args.task, args.cost, config["constraint_penalty_weight"],
                                 args.reward, "v1")
                 for i in range(args.envs)]
    workers = DummyVecEnv(factories) if config["vector_environment"] == "dummy" else SubprocVecEnv(factories)
    env = VecNormalize(VecMonitor(workers), norm_obs=True, norm_reward=config["norm_reward"],
                       clip_obs=config["clip_obs"], clip_reward=config["clip_reward"],
                       gamma=config["sac"]["gamma"])
    model = callback = None
    try:
        model = make_model(config, env, args.seed)
        config["device"] = str(model.device)
        shared.write_json(run_dir / "config.json", config)
        env.seed(args.seed * 1000)
        model.set_logger(shared.configure_training_logger(
            args.logs_dir / f"{args.task}_{args.cost}_sac_seed{args.seed}", config["tensorboard_dir"]))
        # predict() and callback lifecycle are shared by SB3 PPO and SAC.
        callback = shared.make_callback(prefix, env, config, conditions)
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=10)
        callback.manifest["sac_training"] = dict(gradient_updates=model._n_updates,
                    replay_transitions_stored=model.replay_buffer.size() * model.n_envs,
                    replay_buffer_saved=False, learning_starts=args.learning_starts,
                    sac_profile=args.sac_profile,
                    configured_updates_per_transition=config["gradient_updates_per_transition"],
                    actual_updates_per_transition=model._n_updates / max(model.num_timesteps, 1))
        callback.write_manifest()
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


def main():
    args = parse_args()
    if args.check_only:
        shared.preflight(shared.parse_args(["--task", args.task, "--cost", args.cost]))
    else:
        train(args)


if __name__ == "__main__":
    main()

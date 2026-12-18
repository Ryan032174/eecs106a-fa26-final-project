"""Prepare reproducible residual SAC runs for both tasks and both reward versions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from ppo.benchmark import protocol_sources
from residual_sac import BENCHMARK_PROFILE
from residual_sac.train import parse_args as training_args, residual_reference
from rl_results.benchmark import read, relative, sha, write

CASES = (("figure8", "position"), ("wrist", "pose"))
DEFAULT_PLAN = ROOT / "residual_sac/run_plan.json"


def training_settings(args):
    keys = ("sac_profile", "batch_size", "buffer_size", "learning_starts", "learning_rate",
            "learning_rate_final", "train_freq", "gradient_steps", "device", "torch_threads", "vec_env",
            "eval_every", "validation_conditions", "residual_base", "residual_scale")
    return {key: getattr(args, key) for key in keys}


def make_plan(seeds=(0,), steps=1_000_000, *, envs=1, benchmark_root=None):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("training seeds must be distinct and nonnegative")
    jobs, gains = [], {}
    for seed in seeds:
        for task, cost in CASES:
            for reward in ("shaped", "tracking"):
                command = ["-m", "residual_sac.train", "--task", task, "--cost", cost, "--reward", reward,
                           "--steps", str(steps), "--envs", str(envs), "--seed", str(seed),
                           "--sac-profile", "standard"]
                args = training_args(command[2:])
                base = residual_reference.base_configuration(args, seed)
                gains[relative(args.base_gains)] = sha(args.base_gains)
                evaluate = ["-m", "residual_sac.evaluate", "--models-dir", relative(args.models_dir),
                            "--task", task, "--cost", cost, "--seed", str(seed)]
                name = f"{task}_{cost}_{reward}_seed{seed}"
                report = f"residual_sac/reports/{name}"
                evaluate += ["--out-dir", report]
                if benchmark_root is not None:
                    evaluate += ["--benchmark-root", relative(benchmark_root)]
                jobs.append(dict(name=name, task=task, cost=cost, reward=reward, seed=seed, steps=steps,
                                 envs=envs, model_root=relative(args.models_dir), base=base,
                                 training_settings=training_settings(args),
                                 train=command, preflight=command + ["--check-only"], evaluate=evaluate))
    sources = protocol_sources(ROOT)
    for folder in ("sac", "residual_ppo", "residual_sac", "rl_results"):
        sources.update({path.relative_to(ROOT).as_posix(): sha(path) for path in (ROOT / folder).glob("*.py")})
    evaluator_sources = {}
    if benchmark_root is not None:
        evaluator_sources = {relative(path): sha(path) for path in (Path(benchmark_root) / "ur7e_bench").rglob("*.py")}
        if not evaluator_sources:
            raise ValueError("benchmark checkout does not contain ur7e_bench")
    return dict(schema_version=1, profile=BENCHMARK_PROFILE,
                created_at_utc=datetime.now(timezone.utc).isoformat(), concurrency=1,
                total_transitions=sum(job["steps"] for job in jobs),
                source_sha256=sources, gains_sha256=gains, evaluator_source_sha256=evaluator_sources,
                evaluation_episodes_per_policy=20, learning_returns_comparable=False,
                selection="fewest validation failures, then exact ppo_episode_cost", jobs=jobs)


def verify_plan(plan):
    if plan.get("profile") != BENCHMARK_PROFILE or not plan.get("jobs"):
        raise ValueError("not a residual SAC benchmark plan")
    for relative_path, digest in {**plan["source_sha256"], **plan["gains_sha256"],
                                  **plan.get("evaluator_source_sha256", {})}.items():
        path = ROOT / relative_path
        if not path.is_file() or sha(path) != digest:
            raise RuntimeError(f"planned source or gains changed: {relative_path}; regenerate the plan")
    for job in plan["jobs"]:
        args = training_args(job["train"][2:])
        if any(getattr(args, key) != job[key] for key in ("task", "cost", "reward", "seed", "steps", "envs")):
            raise ValueError(f"job and command disagree: {job['name']}")
        if args.sac_profile != "standard" or args.gradient_steps != -1:
            raise ValueError("the comparison plan requires the full SAC update budget")
        if training_settings(args) != job["training_settings"]:
            raise ValueError(f"planned training settings changed: {job['name']}")
        if residual_reference.base_configuration(args, args.seed) != job["base"]:
            raise ValueError(f"planned residual base changed: {job['name']}")


def completed(job, source_sha256):
    prefix = ROOT / job["model_root"] / f"{job['task']}_{job['cost']}_seed{job['seed']}" / f"sac_seed{job['seed']}"
    path = prefix.with_name(prefix.name + "_manifest.json")
    if not path.exists():
        return False
    manifest = read(path)
    if manifest.get("status") != "complete":
        raise RuntimeError(f"existing run is incomplete: {job['name']}; inspect it or use a new directory")
    config = manifest["config"]
    args = training_args(job["train"][2:])
    expected = dict(benchmark_profile=BENCHMARK_PROFILE, algorithm="SAC", task=job["task"], cost=job["cost"],
                    reward_mode=job["reward"], seed=job["seed"], requested_transitions=job["steps"], envs=job["envs"],
                    sac_profile="standard", residual_base_params=job["base"]["params"],
                    residual_base_gains_sha256=job["base"]["gains_sha256"], residual_scale=args.residual_scale,
                    residual_base=args.residual_base, eval_every=args.eval_every,
                    gradient_updates_per_transition=1.0, learning_rate_final=args.learning_rate_final)
    if (any(config.get(key) != value for key, value in expected.items())
            or manifest["budget"]["transitions"] != job["steps"]):
        raise RuntimeError(f"existing run has a different configuration or budget: {job['name']}")
    expected_sac = dict(buffer_size=args.buffer_size, batch_size=args.batch_size,
                        learning_starts=args.learning_starts, learning_rate=args.learning_rate,
                        train_freq=args.train_freq, gradient_steps=args.gradient_steps)
    if any(config["sac"].get(key) != value for key, value in expected_sac.items()):
        raise RuntimeError(f"existing run has different optimizer settings: {job['name']}")
    for path, digest in source_sha256.items():
        if config["source_sha256"].get(path) != digest:
            raise RuntimeError(f"existing run has different sources: {job['name']}: {path}")
    return True


def execute(plan, action, dry_run=False):
    verify_plan(plan)
    for job in plan["jobs"]:
        for stage in (("preflight",) if action == "check" else ("preflight", "train", "evaluate")):
            command = [sys.executable, "-B", *job[stage]]
            print(shlex.join(command), flush=True)
            if dry_run:
                continue
            if stage == "train" and completed(job, plan["source_sha256"]):
                print(f"Already complete: {job['name']}", flush=True)
                continue
            verify_plan(plan)
            log = ROOT / "residual_sac/logs" / f"{job['name']}_{stage}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w", encoding="utf-8") as handle:
                subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "run"))
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        plan = make_plan(args.seeds, args.steps, envs=args.envs, benchmark_root=args.benchmark_root)
        write(args.plan, plan)
        print(f"Prepared {len(plan['jobs'])} runs, {plan['total_transitions']:,} transitions: {args.plan}")
    else:
        execute(read(args.plan), args.action, args.dry_run)


if __name__ == "__main__":
    main()

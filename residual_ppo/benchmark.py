"""Prepare and run the two-task, two-reward residual PPO experiment sequentially."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppo.benchmark import protocol_sources, write_json
from residual_ppo.train import BENCHMARK_PROFILE, base_configuration, parse_args as training_args

CASES = (("figure8", "position"), ("wrist", "pose"))
DEFAULT_PLAN = ROOT / "residual_ppo/run_plan.json"


def make_plan(seeds=(0,), steps=1_000_000, envs=4, rollout_steps=1000, batch_size=1000,
              base_gains=None):
    jobs = []
    base_gains = base_gains or {}
    for seed in seeds:
        for task, cost in CASES:
            for reward in ("shaped", "tracking"):
                name = f"{task}_{cost}_{reward}_seed{seed}"
                model_dir = f"residual_ppo/models/{task}_{cost}_{reward}"
                report_dir = f"residual_ppo/reports/{name}"
                command = ["residual_ppo/train.py", "--task", task, "--cost", cost,
                           "--reward", reward, "--seed", str(seed), "--steps", str(steps),
                           "--envs", str(envs), "--rollout-steps", str(rollout_steps),
                           "--batch-size", str(batch_size), "--out-dir", model_dir]
                if task in base_gains:
                    path = Path(base_gains[task]).resolve()
                    command += ["--base-gains", path.relative_to(ROOT).as_posix()]
                args = training_args(command[1:])
                base = base_configuration(args, seed)
                jobs.append(dict(name=name, task=task, cost=cost, reward=reward, seed=seed, steps=steps,
                                 base=base, model_dir=model_dir, report_dir=report_dir, train=command,
                                 preflight=command + ["--check-only"],
                                 evaluate=["residual_ppo/evaluate.py", "--models-dir", model_dir,
                                           "--out-dir", report_dir, "--seed", str(seed)]))
    sources = protocol_sources(ROOT)
    for path in (ROOT / "residual_ppo").glob("*.py"):
        sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    gains_sha256 = {Path(path).resolve().relative_to(ROOT).as_posix():
                    hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in base_gains.values()}
    return dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                profile=BENCHMARK_PROFILE, total_transitions=sum(job["steps"] for job in jobs),
                concurrency=1, selection="fewest validation failures, then exact ppo_episode_cost",
                learning_returns_comparable=False, evaluation_episodes_per_policy=20,
                source_sha256=sources, base_gains_sha256=gains_sha256, jobs=jobs)


def verify_plan(plan):
    if plan.get("profile") != BENCHMARK_PROFILE or not plan.get("jobs"):
        raise ValueError("not a residual PPO run plan")
    for relative, expected in {**plan["source_sha256"], **plan.get("base_gains_sha256", {})}.items():
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"planned source/gains changed: {relative}; regenerate the plan")
    for job in plan["jobs"]:
        args = training_args(job["train"][1:])
        if any(getattr(args, key) != job[key] for key in ("task", "cost", "reward", "seed", "steps")):
            raise ValueError(f"job and command disagree: {job['name']}")
        if base_configuration(args, job["seed"]) != job["base"]:
            raise ValueError(f"planned base changed: {job['name']}")


def completed(job, source_sha256):
    prefix = ROOT / job["model_dir"] / f"ppo_seed{job['seed']}"
    path = prefix.with_name(prefix.name + "_manifest.json")
    if not path.exists():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise RuntimeError(f"{job['name']} has an incomplete run; choose a new output directory or inspect it")
    config = manifest["config"]
    args = training_args(job["train"][1:])
    expected = dict(task=job["task"], cost=job["cost"], reward_mode=job["reward"], seed=job["seed"],
                    requested_transitions=job["steps"], benchmark_profile=BENCHMARK_PROFILE,
                    envs=args.envs, residual_base=args.residual_base, residual_scale=args.residual_scale,
                    residual_base_params=job["base"]["params"], lr_schedule=args.lr_schedule,
                    residual_base_gains_sha256=job["base"]["gains_sha256"],
                    constraint_penalty_weight=args.constraint_penalty, validation_seed=args.validation_seed,
                    eval_every=args.eval_every)
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"existing model has a different configuration: {job['name']}")
    if config["ppo"]["n_steps"] != args.rollout_steps or config["ppo"]["batch_size"] != args.batch_size:
        raise RuntimeError(f"existing model has different PPO rollout settings: {job['name']}")
    for relative, expected_sha in source_sha256.items():
        if config["source_sha256"].get(relative) != expected_sha:
            raise RuntimeError(f"existing model has different sources: {job['name']}: {relative}")
    if manifest["budget"]["transitions"] != job["steps"]:
        raise RuntimeError(f"existing model has a different transition budget: {job['name']}")
    return True


def execute(plan, action, dry_run=False):
    verify_plan(plan)
    status_path = ROOT / "residual_ppo/logs/status.json"
    for job in plan["jobs"]:
        stages = ("preflight",) if action == "check" else ("preflight", "train", "evaluate")
        for stage in stages:
            if stage == "train" and not dry_run and completed(job, plan["source_sha256"]):
                print(f"Already complete: {job['name']}", flush=True)
                continue
            command = [sys.executable, "-B", *job[stage]]
            print(shlex.join(command), flush=True)
            if dry_run:
                continue
            verify_plan(plan)
            log_path = ROOT / "residual_ppo/logs" / f"{job['name']}_{stage}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(status_path, dict(status="running", job=job["name"], stage=stage, log=str(log_path)))
            try:
                with log_path.open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            except BaseException as error:
                write_json(status_path, dict(status="failed", job=job["name"], stage=stage,
                                             log=str(log_path), error=f"{type(error).__name__}: {error}"))
                raise
    if not dry_run:
        write_json(status_path, dict(status="checks_passed" if action == "check" else "complete",
                                     jobs=len(plan["jobs"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "run"))
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--figure8-base-gains", type=Path)
    parser.add_argument("--wrist-base-gains", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("training seeds must be distinct")
        gains = {task: path for task, path in (("figure8", args.figure8_base_gains), ("wrist", args.wrist_base_gains))
                 if path is not None}
        plan = make_plan(args.seeds, args.steps, args.envs, args.rollout_steps, args.batch_size, gains)
        write_json(args.plan, plan)
        print(f"Prepared {len(plan['jobs'])} sequential runs, {plan['total_transitions']:,} transitions: {args.plan}")
    else:
        execute(json.loads(args.plan.read_text(encoding="utf-8")), args.action, args.dry_run)


if __name__ == "__main__":
    main()

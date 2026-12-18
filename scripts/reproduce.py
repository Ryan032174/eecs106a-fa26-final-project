"""Regenerate every result in results/ from the code, with one command.

    python scripts/reproduce.py                 # tune everything to convergence, then evaluate (hours)
    python scripts/reproduce.py --jobs 7        # all 6 tuning jobs and PPO training at once
    python scripts/reproduce.py --eval-only     # keep the tuned gains, redo evaluations and plots
    python scripts/reproduce.py --out-dir results  # evaluations overwrite the committed tables (see below)
    python scripts/reproduce.py --only torque   # only the jobs whose name contains "torque"
    python scripts/reproduce.py --dry-run       # print the commands only

Tuning jobs and PPO training are independent and safe to run in parallel (each process
builds its own model file; PPO training uses 6 environment processes of its own). Evaluations run after all tuning has finished. Every job's output
goes to results/logs/<name>.log; the script stops at the first failure.

Evaluations write to results/reproduced/ by default, not over the committed tables: those also
hold rows this script does not regenerate (PPO residual, wrist PPO), so compare instead of
overwriting. Tuning (without --eval-only) does overwrite results/tuned_gains_*.json.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY = [sys.executable, "-u"]
PPO_STEPS = "3000000"     # per training seed

TUNE = {
    "tune_velocity_figure8": ["scripts/tune.py", "--mode", "velocity", "--dr", "6", "--task", "figure8"],
    "tune_velocity_wrist": ["scripts/tune.py", "--mode", "velocity", "--dr", "6", "--task", "wrist"],
    "tune_velocity_wrist_pose": ["scripts/tune.py", "--mode", "velocity", "--dr", "6", "--task", "wrist",
                                 "--cost", "pose"],
    "tune_torque_figure8": ["scripts/tune.py", "--mode", "torque", "--dr", "6", "--task", "figure8"],
    "tune_torque_wrist": ["scripts/tune.py", "--mode", "torque", "--dr", "6", "--task", "wrist"],
    "tune_torque_wrist_pose": ["scripts/tune.py", "--mode", "torque", "--dr", "6", "--task", "wrist",
                               "--cost", "pose"],
    # PPO on the same task, cost and objective (docs/PPO_BENCHMARK.md); 3 training seeds
    "train_ppo_figure8": ["scripts/train_ppo.py", "--task", "figure8", "--cost", "position", "--steps", PPO_STEPS,
                          "--envs", "6", "--seeds", "0", "1", "2", "--overwrite", "--out-dir", "results/ppo_reproduced"],
}
EVAL = {
    "eval_velocity_figure8": ["scripts/evaluate_velocity.py", "--ppo", "0", "1", "2", "--ppo-dir", "results/ppo_reproduced"],
    "eval_velocity_wrist": ["scripts/evaluate_velocity.py", "--task", "wrist"],
    "eval_velocity_wrist_pose": ["scripts/evaluate_velocity.py", "--task", "wrist", "--cost", "pose"],
    "eval_torque_figure8": ["scripts/evaluate_velocity.py", "--mode", "torque"],
    "eval_torque_wrist": ["scripts/evaluate_velocity.py", "--mode", "torque", "--task", "wrist"],
    "eval_torque_wrist_pose": ["scripts/evaluate_velocity.py", "--mode", "torque", "--task", "wrist",
                               "--cost", "pose"],
    "plot_convergence": ["scripts/plot_convergence.py"],
}


def run_batch(jobs: dict, parallel: int, logdir: pathlib.Path) -> bool:
    pending = list(jobs.items())
    running = []
    ok = True
    while pending or running:
        while pending and len(running) < parallel and ok:
            name, args = pending.pop(0)
            log = open(logdir / f"{name}.log", "w")
            print(f"start  {name}: {' '.join(args)}", flush=True)
            running.append((name, subprocess.Popen(PY + args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT),
                            log, time.time()))
        if not ok and not running:
            break
        time.sleep(1.0)
        for item in list(running):
            name, proc, log, t0 = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            status = "done  " if proc.returncode == 0 else "FAILED"
            print(f"{status} {name} ({time.time() - t0:.0f} s, log: results/logs/{name}.log)", flush=True)
            if proc.returncode != 0:
                ok = False
                pending.clear()
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=2, help="tuning jobs to run at the same time")
    ap.add_argument("--eval-only", action="store_true", help="skip tuning; use the gains in results/")
    ap.add_argument("--out-dir", default="results/reproduced",
                    help="where evaluations write metrics/plots (default results/reproduced, so the "
                         "committed tables are not overwritten)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    ap.add_argument("--only", nargs="+", metavar="TEXT",
                    help="run only the jobs whose name contains one of these (e.g. --only torque)")
    args = ap.parse_args()

    def pick(jobs):
        return {k: v for k, v in jobs.items() if not args.only or any(t in k for t in args.only)}

    for name, cmd in EVAL.items():
        if cmd[0] == "scripts/evaluate_velocity.py":
            cmd += ["--out-dir", args.out_dir]

    batches = ([] if args.eval_only else [("tuning", pick(TUNE), max(1, args.jobs))]) + [("evaluation", pick(EVAL), max(1, args.jobs))]
    if args.dry_run:
        for label, jobs, _ in batches:
            print(f"# {label}")
            for args_ in jobs.values():
                print("python " + " ".join(args_))
        return 0
    logdir = ROOT / "results" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for label, jobs, n in batches:
        print(f"== {label} ({len(jobs)} jobs, {n} at a time)", flush=True)
        if not run_batch(jobs, n, logdir):
            print(f"stopped: a {label} job failed; see results/logs/")
            return 1
    print(f"all results regenerated in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())

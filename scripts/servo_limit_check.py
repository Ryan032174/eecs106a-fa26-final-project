"""Plant-side check of the acceleration limit: how often does the simulated servo itself hit it?

The benchmark's constraint count (the 1000-per-violation penalty, "violations per run" in the
tables) judges each command with an observer's estimate of the servo's state, and MPC/NMPC are
judged with their own observer. This script measures the same thing on the plant instead, the
same way for every controller: the share of 2 ms stream steps in which the velocity servo's
commanded acceleration exceeded its 40 rad/s^2 limit on any joint (so the plant clipped it).
For MPC/NMPC it also counts the decisions where the QP solver failed and the controller fell
back to the reference feedforward (otherwise silent).

    python scripts/servo_limit_check.py                       # figure-8 and wrist (pose), 1.0x
    python scripts/servo_limit_check.py --tasks wrist --speed 0.75

Classical controllers come from the frozen tuned gains (all tuning seeds); RL policies from their
usual folders when present (PPO tracking reward, SAC tracking reward, PPO residual), skipped with
a note otherwise. Held-out plants (seed 9999, as evaluate_velocity.py). Prints a table and writes
results/servo_limit/servo_limit_<task>.csv and results/servo_limit/servo_limit.md.
Median over seeds of the mean over plants; FAIL = a run broke the benchmark's failure rule.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ur7e_bench.controllers.factory import make_controller  # noqa: E402
from ur7e_bench.env import MEASURED_JOINT_NOISE_STD, UREnv  # noqa: E402
from ur7e_bench.metrics import tracking_metrics  # noqa: E402
from ur7e_bench.randomization import sample_plant  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

HELDOUT_SEED = 9999
SETUPS = {   # task: (cost, gains file, PPO tracking folder, SAC tracking folder)
    "figure8": ("position", "results/tuned_gains_velocity_dr.json", "results/ppo_tracking_figure8",
                "sac/models/tracking"),
    "wrist": ("pose", "results/tuned_gains_velocity_dr_wrist_pose.json", "results/ppo_tracking_wrist_pose",
              "sac/models/tracking_wrist"),
}
CLASSICAL = ["MPC (feasible ref)", "NMPC", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)",
             "VelPID+FF (feasible ref)", "MPC"]


def _sweep():
    spec = importlib.util.spec_from_file_location("robustness_sweep", ROOT / "scripts/robustness_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def controllers(task, cost, gains, ppo_dir, sac_dir, seeds):
    """(name, seed, factory) for every controller available for this task."""
    out = []
    tuned = json.loads((ROOT / gains).read_text())["controllers"]
    for name in CLASSICAL:
        for run in tuned.get(name, []):
            if run["seed"] in seeds:
                out.append((name, run["seed"], lambda n=name, p=run["best_params"]: make_controller(n, p)))
    from ur7e_bench.controllers.learned import load_ppo
    ppo_dir = ROOT / ppo_dir
    for sd in seeds:
        if (ppo_dir / f"ppo_seed{sd}.zip").exists():
            out.append(("PPO (tracking reward)", sd,
                        lambda s=sd: load_ppo(s, ppo_dir, expected_task=task, expected_cost=cost)))
        else:
            print(f"  no PPO seed {sd} in {ppo_dir}: skipped")
    sac_dir = ROOT / sac_dir
    for sd in seeds:
        if (sac_dir / f"{task}_{cost}_seed{sd}").exists():
            from sac.controller import load_sac
            out.append(("SAC (tracking reward)", sd, lambda s=sd: load_sac(sac_dir, s, task=task, cost=cost)))
        else:
            print(f"  no SAC seed {sd} in {sac_dir}: skipped")
    res = _sweep().find_residual_dir(task, cost)
    if res:
        for sd in res[1]:
            if sd in seeds:
                out.append(("PPO residual", sd, lambda s=sd, d=res[0]: load_ppo(s, d, name="PPO residual",
                                                                               expected_task=task, expected_cost=cost)))
    else:
        print(f"  no PPO residual for {task}/{cost}: skipped")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", choices=sorted(SETUPS), default=["figure8", "wrist"])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--plants", type=int, default=4, help="first N held-out plants (evaluate_velocity uses 4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "results/servo_limit")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(HELDOUT_SEED)
    plants = [sample_plant(rng) for _ in range(args.plants)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md = [f"# Plant-side acceleration limit, speed {args.speed:g}x, held-out plants\n",
          "servo at limit = % of 2 ms steps in which the plant's servo clipped the acceleration (any joint); "
          "monitor = the benchmark's constraint count per run (observer-based). Median over seeds of the "
          "mean over plants. L2 position RMSE in mm. Solver failures: total over all runs (MPC/NMPC; "
          "0 for controllers without a solver).\n"]
    for task in args.tasks:
        cost, gains, ppo_dir, sac_dir = SETUPS[task]
        lever = 0.1 if cost == "pose" else 0.0
        ref = TASKS[task](speed=args.speed)
        print(f"== {task} ({cost} cost), {args.speed:g}x", flush=True)
        rows = []
        for name, sd, build in controllers(task, cost, gains, ppo_dir, sac_dir, args.seeds):
            for i, plant in enumerate(plants):
                env = UREnv(plant=plant, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=i)
                ctrl = build()
                r = env.run(ctrl, ref, ori_lever_m=lever)
                m = tracking_metrics(r)
                rows.append({"controller": name, "seed": sd, "plant_index": i, "failed": r.failed,
                             "failure_reason": r.failure_reason,
                             "servo_acc_limit_pct": 100.0 * float(np.mean(r.servo_acc_limited)),
                             "monitor_violations": int(r.constraint_speed.sum() + r.constraint_acceleration.sum()),
                             "ee_rmse_mm": m["ee_rmse_mm"],
                             "solver_failures": getattr(ctrl, "fail_count", 0)})
        with open(args.out_dir / f"servo_limit_{task}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        md += [f"\n## {task} ({cost} cost)\n", "| controller | servo at limit (% of steps) | monitor (violations/run) | "
               "L2 RMSE (mm) | solver failures |", "|---|---|---|---|---|"]
        print(f"{'controller':28s} {'servo at limit %':>17s} {'monitor/run':>12s} {'L2 RMSE mm':>11s} {'solver fails':>13s}")
        for name in dict.fromkeys(r["controller"] for r in rows):
            per = {}
            for r in rows:
                if r["controller"] == name:
                    per.setdefault(r["seed"], []).append(r)
            failed = any(r["failed"] for v in per.values() for r in v)
            med = lambda k: float(np.median([np.mean([r[k] for r in v]) for v in per.values()]))  # noqa: E731
            lim, mon, rmse = med("servo_acc_limit_pct"), med("monitor_violations"), med("ee_rmse_mm")
            rm = "FAIL" if failed else f"{rmse:.2f}"
            fails = sum(r["solver_failures"] for v in per.values() for r in v)
            print(f"{name:28s} {lim:17.1f} {mon:12.1f} {rm:>11s} {fails:13d}", flush=True)
            md.append(f"| {name} | {lim:.1f} | {mon:.1f} | {rm} | {fails} |")
    (args.out_dir / "servo_limit.md").write_text("\n".join(md) + "\n")
    print("saved", args.out_dir / "servo_limit.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

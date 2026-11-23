"""Tune controllers with Optuna on the shared episode cost.

Same objective the RL reward uses (metrics.episode_cost). With --dr N, every
trial is scored on N (plant, speed) conditions drawn from the SAME training
distribution the RL policy trains on (ur7e_bench/randomization.py), seeded per
tuning seed. Several independent tuning seeds give the classical side a
"seed" spread like RL. The budget (trials, environment steps, wall time) is
recorded so it can be reported next to RL training budgets.

Usage:
  python scripts/tune.py                              # torque mode, fixed plant (original baselines)
  python scripts/tune.py --mode velocity --dr 6       # velocity mode, randomized plants (fair protocol)
  python scripts/tune.py --mode velocity --dr 6 --only MPC --trials 40 --seeds 3
  python scripts/tune.py --mode velocity --dr 6 --plateau          # tune each controller until it stops improving

--plateau (same stopping rule for every controller): run --trials trials, then
keep adding batches of --patience trials while the batch still lowers the best
cost by more than --tol (relative), up to --max-trials. The trial count then
differs per controller and seed, and is recorded with the best-so-far curve.
Seeds stay the same for every controller (seed = which training robots).

Output: results/tuned_gains.json (torque, no DR) or
        results/tuned_gains_<mode>[_dr].json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import optuna

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ur7e_bench.controllers.classical import (  # noqa: E402
    ComputedTorque, PIDFeedforward, VelocityPIDFeedforward,
)
from ur7e_bench.controllers.mpc import VelocityMPC  # noqa: E402
from ur7e_bench.controllers.nmpc import TaskSpaceNMPC  # noqa: E402
from ur7e_bench.env import UREnv  # noqa: E402
from ur7e_bench.metrics import episode_cost  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.randomization import training_conditions  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

FIXED_PLANT_SPEEDS = (0.5, 1.0)   # used without --dr (original torque baselines)
# Joint-angle noise std [rad] (velocity noise is 10x). PLACEHOLDER until measured.
SENSOR_NOISE = 1e-4

SPACES = {
    "torque": {
        "CTC": lambda tr: ComputedTorque(
            wn=tr.suggest_float("wn", 5, 150, log=True), zeta=tr.suggest_float("zeta", 0.4, 3.0)),
        "PID+FF": lambda tr: PIDFeedforward(
            wn=tr.suggest_float("wn", 5, 150, log=True),
            zeta=tr.suggest_float("zeta", 0.4, 3.0),
            ki_frac=tr.suggest_float("ki_frac", 0.0, 2.0)),
    },
    "velocity": {
        "VelPID+FF": lambda tr: VelocityPIDFeedforward(
            kp=tr.suggest_float("kp", 1.0, 100.0, log=True),
            ki=tr.suggest_float("ki", 0.0, 2000.0)),
        "MPC": lambda tr: VelocityMPC(
            w_v=tr.suggest_float("w_v", 1e-7, 1e-1, log=True),
            w_du=tr.suggest_float("w_du", 1e-6, 1e-1, log=True),
            # > 1 would over-correct the disturbance estimate every step: a real limit
            dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0)),
        "NMPC": lambda tr: TaskSpaceNMPC(
            w_r=tr.suggest_float("w_r", 1e-5, 1.0, log=True),
            w_v=tr.suggest_float("w_v", 1e-7, 1e-1, log=True),
            w_du=tr.suggest_float("w_du", 1e-6, 1e-1, log=True),
            dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0)),
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(SPACES), default="torque")
    ap.add_argument("--dr", type=int, default=0, help="number of randomized training conditions (0 = fixed plant)")
    ap.add_argument("--trials", type=int, default=30, help="trials per seed (minimum trials with --plateau)")
    ap.add_argument("--plateau", action="store_true", help="keep tuning until the best cost stops improving")
    ap.add_argument("--patience", type=int, default=20, help="--plateau: trials per extra batch")
    ap.add_argument("--tol", type=float, default=0.02, help="--plateau: min relative improvement per batch")
    ap.add_argument("--max-trials", type=int, default=300, help="--plateau: hard cap on trials per seed")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="+", help="tune only these controllers")
    ap.add_argument("--task", choices=sorted(TASKS), default="figure8",
                    help="figure8 (default) or wrist (hard: sweep near the wrist singularity)")
    ap.add_argument("--cost", choices=("position", "pose"), default="position",
                    help="position (default) or pose (adds orientation error, 0.1 m lever)")
    ap.add_argument("--out")
    args = ap.parse_args()

    spaces = SPACES[args.mode]
    if args.only:
        unknown = set(args.only) - set(spaces)
        if unknown:
            ap.error(f"unknown controller(s) {sorted(unknown)} for mode {args.mode}: {sorted(spaces)}")
        spaces = {k: v for k, v in spaces.items() if k in args.only}
    out = pathlib.Path(args.out or ("results/tuned_gains.json" if args.mode == "torque" and not args.dr
                                    else f"results/tuned_gains_{args.mode}{'_dr' if args.dr else ''}"
                                         f"{'' if args.task == 'figure8' else '_' + args.task}"
                                         f"{'' if args.cost == 'position' else '_' + args.cost}.json"))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    refs = {}

    def ref(speed):
        if speed not in refs:
            refs[speed] = TASKS[args.task](speed=speed)
        return refs[speed]

    lever = 0.1 if args.cost == "pose" else 0.0
    results = {"task": args.task, "cost": args.cost, "mode": args.mode, "dr_conditions": args.dr, "trials_per_seed": (f"plateau(min={args.trials},patience={args.patience},tol={args.tol},max={args.max_trials})"
                                   if args.plateau else args.trials),
               "sensor_noise_std": SENSOR_NOISE, "controllers": {}}
    if not args.dr:
        results["train_speeds"] = FIXED_PLANT_SPEEDS
    for name, make in spaces.items():
        runs = []
        for seed in range(args.seeds):
            if args.dr:
                conds = training_conditions(args.dr, seed=1000 + seed)
            else:
                conds = [(PlantParams(), s) for s in FIXED_PLANT_SPEEDS]
            envs = [UREnv(plant=p, mode=args.mode, sensor_noise_std=SENSOR_NOISE, seed=i)
                    for i, (p, _) in enumerate(conds)]
            t0, steps = time.time(), 0

            def objective(trial):
                nonlocal steps
                costs = []
                for env, (_, speed) in zip(envs, conds):
                    r = env.run(make(trial), ref(speed))
                    steps += len(r.t)
                    costs.append(episode_cost(r, ori_lever_m=lever))
                return float(np.mean(costs))

            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective, n_trials=args.trials)
            stop = "fixed budget"
            if args.plateau:
                stop = "max trials"
                while len(study.trials) < args.max_trials:
                    before = study.best_value
                    study.optimize(objective, n_trials=min(args.patience, args.max_trials - len(study.trials)))
                    gain = (before - study.best_value) / before if np.isfinite(before) and before > 0 else np.inf
                    if gain < args.tol:
                        stop = f"plateau (last {args.patience} trials improved {100 * gain:.2f}% < {100 * args.tol:g}%)"
                        break
            runs.append({
                "seed": seed, "best_params": study.best_params, "best_cost": study.best_value,
                "best_so_far": np.minimum.accumulate([t.value for t in study.trials]).tolist(),
                "n_trials": len(study.trials), "stopped": stop,
                "env_steps": steps, "wall_s": time.time() - t0,
                "conditions": [{"speed": s, "payload_kg": p.extra_payload_kg,
                                "gripper_kg": p.gripper_mass_kg} for p, s in conds],
            })
            for pname, dist in study.best_trial.distributions.items():
                lo, hi = dist.low, dist.high
                v = study.best_params[pname]
                edge = (v - lo) / (hi - lo) if not getattr(dist, "log", False) else \
                    (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
                if edge > 0.97 or edge < 0.03:
                    print(f"  WARNING {name} seed {seed}: {pname}={v:.4g} is at the edge of "
                          f"[{lo:g}, {hi:g}]; widen the range unless the bound is physical", flush=True)
            print(f"{name} seed {seed}: cost {study.best_value:.3e} params {study.best_params} "
                  f"({len(study.trials)} trials, {stop}, {time.time() - t0:.0f} s)", flush=True)
        results["controllers"][name] = runs

    out.parent.mkdir(parents=True, exist_ok=True)
    if args.only and out.exists():
        # Re-tuning a subset: keep the other controllers' results in the file.
        old = json.loads(out.read_text())
        defaults = {"task": "figure8", "cost": "position"}
        for k in ("task", "cost", "mode", "dr_conditions", "trials_per_seed"):
            if old.get(k, defaults.get(k)) != results[k]:
                raise SystemExit(f"{out} was made with {k}={old.get(k)}, not {results[k]}; use --out")
        old["controllers"].update(results["controllers"])
        results = old
    out.write_text(json.dumps(results, indent=2))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
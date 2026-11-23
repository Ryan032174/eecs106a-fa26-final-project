"""Tune controllers with Optuna on the shared episode cost.

The original objective is metrics.episode_cost. With --constraint-penalty W,
use PPO's augmented objective (including constraint penalties) for every trial.
With --dr N, every
trial is scored on N (plant, speed) conditions drawn from the SAME training
distribution the RL policy trains on (ur7e_bench/randomization.py), seeded per
tuning seed. Several independent tuning seeds give the classical side a
"seed" spread like RL. The budget (trials, environment steps, wall time) is
recorded so it can be reported next to RL training budgets.

Usage:
  python scripts/tune.py                              # torque mode, fixed plant (original baselines)
  python scripts/tune.py --mode velocity --dr 6       # velocity mode, randomized plants (fair protocol)
  python scripts/tune.py --mode velocity --dr 6 --only MPC --trials 40 --seeds 3

Output: results/tuned_gains.json (torque, no DR) or
        results/tuned_gains_<mode>[_dr].json
"""
from __future__ import annotations

import argparse
import json
import importlib.metadata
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
from ur7e_bench.env import STREAM_HZ, SUBSTEPS, UNSAFE_JOINT_ERR, UREnv  # noqa: E402
from ur7e_bench.metrics import COST_PROTOCOL, MAX_STREAM_COST, episode_cost, ppo_episode_cost  # noqa: E402
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.randomization import training_conditions  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

FIXED_PLANT_SPEEDS = (0.5, 1.0)   # used without --dr (original torque baselines)
# Joint-angle noise std [rad] (velocity noise is 10x). PLACEHOLDER until measured.
SENSOR_NOISE = 1e-4

SPACES = {
    "torque": {
        "CTC": lambda tr, rate_hz=500.0: ComputedTorque(
            wn=tr.suggest_float("wn", 5, 150, log=True), zeta=tr.suggest_float("zeta", 0.4, 3.0), rate_hz=rate_hz),
        "PID+FF": lambda tr, rate_hz=500.0: PIDFeedforward(
            wn=tr.suggest_float("wn", 5, 150, log=True),
            zeta=tr.suggest_float("zeta", 0.4, 3.0),
            ki_frac=tr.suggest_float("ki_frac", 0.0, 2.0), rate_hz=rate_hz),
    },
    "velocity": {
        "VelPID+FF": lambda tr, rate_hz=500.0: VelocityPIDFeedforward(
            kp=tr.suggest_float("kp", 1.0, 100.0, log=True),
            ki=tr.suggest_float("ki", 0.0, 2000.0), rate_hz=rate_hz),
        "MPC": lambda tr, rate_hz=50.0: VelocityMPC(
            w_v=tr.suggest_float("w_v", 1e-7, 1e-1, log=True),
            w_du=tr.suggest_float("w_du", 1e-6, 1e-1, log=True),
            # > 1 would over-correct the disturbance estimate every step: a real limit
            dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0), rate_hz=rate_hz),
        "NMPC": lambda tr, rate_hz=50.0: TaskSpaceNMPC(
            w_r=tr.suggest_float("w_r", 1e-5, 1.0, log=True),
            w_v=tr.suggest_float("w_v", 1e-7, 1e-1, log=True),
            w_du=tr.suggest_float("w_du", 1e-6, 1e-1, log=True),
            dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0), rate_hz=rate_hz),
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(SPACES), default="torque")
    ap.add_argument("--dr", type=int, default=0, help="number of randomized training conditions (0 = fixed plant)")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="+", help="tune only these controllers")
    ap.add_argument("--task", choices=sorted(TASKS), default="figure8",
                    help="figure8 (default) or wrist (hard: sweep near the wrist singularity)")
    ap.add_argument("--cost", choices=("position", "pose"), default="position",
                    help="position (default) or pose (adds orientation error, 0.1 m lever)")
    ap.add_argument("--out")
    ap.add_argument("--rate-hz", type=float, help="retune every selected controller at this decision rate")
    ap.add_argument("--constraint-penalty", type=float, default=0.0,
                    help="use PPO's augmented objective with this constraint penalty (0 keeps original objective)")
    args = ap.parse_args()
    if args.rate_hz is not None and (not np.isfinite(args.rate_hz) or args.rate_hz <= 0
                                    or args.rate_hz > STREAM_HZ
                                    or not np.isclose(STREAM_HZ / args.rate_hz, round(STREAM_HZ / args.rate_hz))):
        ap.error("rate must be a positive divisor of the 500 Hz stream")
    if args.trials <= 0 or args.seeds <= 0 or args.dr < 0:
        ap.error("trials/seeds must be positive and dr nonnegative")
    if not np.isfinite(args.constraint_penalty) or args.constraint_penalty < 0:
        ap.error("constraint penalty must be finite and nonnegative")
    if args.mode != "velocity" and args.constraint_penalty:
        ap.error("MPC velocity constraints apply to the velocity interface")

    spaces = SPACES[args.mode]
    if args.only:
        unknown = set(args.only) - set(spaces)
        if unknown:
            ap.error(f"unknown controller(s) {sorted(unknown)} for mode {args.mode}: {sorted(spaces)}")
        spaces = {k: v for k, v in spaces.items() if k in args.only}
    legacy = args.mode == "torque" and not args.dr and args.task == "figure8" and args.cost == "position" and args.rate_hz is None
    out = pathlib.Path(args.out or ("results/tuned_gains.json" if legacy
                                    else f"results/tuned_gains_{args.mode}{'_dr' if args.dr else ''}"
                                         f"{'' if args.task == 'figure8' else '_' + args.task}"
                                         f"{'' if args.cost == 'position' else '_' + args.cost}"
                                         f"{'' if args.rate_hz is None else '_' + format(args.rate_hz, 'g') + 'hz'}"
                                         f"{'' if not args.constraint_penalty else '_cp' + format(args.constraint_penalty, 'g')}.json"))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    refs = {}

    def ref(speed):
        if speed not in refs:
            refs[speed] = TASKS[args.task](speed=speed)
        return refs[speed]

    lever = 0.1 if args.cost == "pose" else 0.0
    results = {"task": args.task, "cost": args.cost, "mode": args.mode, "dr_conditions": args.dr, "trials_per_seed": args.trials,
               "sensor_noise_std": SENSOR_NOISE, "rate_hz": args.rate_hz,
               "cost_protocol": COST_PROTOCOL,
               "constraint_protocol": CONSTRAINT_PROTOCOL,
               "constraint_penalty_weight": args.constraint_penalty,
               "objective": "ppo_episode_cost" if args.constraint_penalty else "episode_cost",
               "python": sys.version,
               "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
               "failure_policy": {"joint_error_rad": UNSAFE_JOINT_ERR, "max_stream_cost": MAX_STREAM_COST},
               "controllers": {}}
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
            t0, steps, decisions = time.time(), 0, 0

            def objective(trial):
                nonlocal steps, decisions
                costs = []
                base_costs = []
                failures = 0
                for i, (env, (_, speed)) in enumerate(zip(envs, conds)):
                    env.rng = np.random.default_rng(i)
                    controller = make(trial, **({"rate_hz": args.rate_hz} if args.rate_hz is not None else {}))
                    r = env.run(controller, ref(speed), ori_lever_m=lever)
                    steps += len(r.t)
                    decisions += len(r.compute_s)
                    base_costs.append(episode_cost(r, ori_lever_m=lever))
                    failures += int(r.failed)
                    costs.append(ppo_episode_cost(r, args.constraint_penalty, ori_lever_m=lever)
                                 if args.constraint_penalty else base_costs[-1])
                trial.set_user_attr("failed_episodes", failures)
                trial.set_user_attr("base_cost", float(np.mean(base_costs)) if not failures else None)
                return float(np.mean(costs))

            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective, n_trials=args.trials)
            runs.append({
                "seed": seed, "best_params": study.best_params,
                "best_cost": study.best_value if np.isfinite(study.best_value) else None,
                "finite_trials": sum(bool(np.isfinite(t.value)) for t in study.trials),
                "best_failed_episodes": study.best_trial.user_attrs["failed_episodes"],
                "best_base_cost": study.best_trial.user_attrs["base_cost"],
                "best_so_far": [float(v) if np.isfinite(v) else None
                                for v in np.minimum.accumulate([t.value for t in study.trials])],
                "env_steps": steps, "stream_steps": steps, "physics_steps": steps * SUBSTEPS,
                "decisions": decisions, "simulated_time_s": steps / STREAM_HZ, "wall_s": time.time() - t0,
                "conditions": [{"speed": s, "payload_kg": p.extra_payload_kg,
                                "gripper_kg": p.gripper_mass_kg, "viscous": p.viscous.tolist(),
                                "coulomb": p.coulomb.tolist()} for p, s in conds],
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
                  f"({time.time() - t0:.0f} s)", flush=True)
        results["controllers"][name] = runs

    out.parent.mkdir(parents=True, exist_ok=True)
    if args.only and out.exists():
        # Re-tuning a subset: keep the other controllers' results in the file.
        old = json.loads(out.read_text())
        defaults = {"task": "figure8", "cost": "position"}
        for k in ("task", "cost", "mode", "dr_conditions", "trials_per_seed", "rate_hz", "cost_protocol", "constraint_penalty_weight"):
            if old.get(k, defaults.get(k)) != results[k]:
                raise SystemExit(f"{out} was made with {k}={old.get(k)}, not {results[k]}; use --out")
        old["controllers"].update(results["controllers"])
        results = old
    out.write_text(json.dumps(results, indent=2, allow_nan=False))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()

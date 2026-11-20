"""Tune classical controllers with Optuna on the shared episode cost.

Same objective the RL reward uses (metrics.episode_cost), same training
references, same plant. Several independent tuning seeds are run so the
classical side has a "seed" spread like RL. Budget is reported.

Usage:  python scripts/tune.py --trials 30 --seeds 3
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
from ur7e_bench.controllers.classical import ComputedTorque, PIDFeedforward  # noqa: E402
from ur7e_bench.env import UREnv  # noqa: E402
from ur7e_bench.metrics import episode_cost  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.references import figure_eight  # noqa: E402

TRAIN_SPEEDS = (0.5, 1.0)
# Joint-angle noise std [rad] (velocity noise is 10x). PLACEHOLDER until measured.
SENSOR_NOISE = 1e-4

SPACES = {
    "CTC": lambda tr: ComputedTorque(
        wn=tr.suggest_float("wn", 5, 150, log=True), zeta=tr.suggest_float("zeta", 0.4, 3.0)
    ),
    "PID+FF": lambda tr: PIDFeedforward(
        wn=tr.suggest_float("wn", 5, 150, log=True),
        zeta=tr.suggest_float("zeta", 0.4, 3.0),
        ki_frac=tr.suggest_float("ki_frac", 0.0, 2.0),
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/tuned_gains.json")
    args = ap.parse_args()

    refs = [figure_eight(speed=s) for s in TRAIN_SPEEDS]
    env = UREnv(plant=PlantParams(), mode="torque", sensor_noise_std=SENSOR_NOISE)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    results = {"train_speeds": TRAIN_SPEEDS, "trials_per_seed": args.trials, "sensor_noise_std": SENSOR_NOISE, "controllers": {}}
    for name, make in SPACES.items():
        runs = []
        for seed in range(args.seeds):
            t0 = time.time()
            steps = 0

            def objective(trial):
                nonlocal steps
                c = make(trial)
                costs = []
                for ref in refs:
                    r = env.run(c, ref)
                    steps += len(r.t)
                    costs.append(episode_cost(r))
                return float(np.mean(costs))

            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective, n_trials=args.trials)
            best_curve = np.minimum.accumulate([t.value for t in study.trials]).tolist()
            runs.append({
                "seed": seed, "best_params": study.best_params, "best_cost": study.best_value,
                "best_so_far": best_curve, "env_steps": steps, "wall_s": time.time() - t0,
            })
            print(f"{name} seed {seed}: cost {study.best_value:.3e} params {study.best_params}")
        results["controllers"][name] = runs

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()

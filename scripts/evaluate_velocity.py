"""Evaluate velocity-interface controllers tuned on randomized plants.

Reads results/tuned_gains_velocity_dr.json (from
`python scripts/tune.py --mode velocity --dr 6`) and evaluates every tuning seed:

* held-out randomized plants: HELDOUT_PLANTS plants drawn from the training
  distribution with a seed never used for tuning, at every sweep speed;
* out-of-distribution: unmodeled +2 kg payload (outside the training range).

Rows are labelled with interface and decision rate. A trained RL policy can be
added later through controllers.learned.PolicyController.

Usage:   python scripts/evaluate_velocity.py
Outputs: results/metrics_velocity.csv, results/rmse_vs_speed_velocity.png
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ur7e_bench.controllers.classical import VelocityPIDFeedforward  # noqa: E402
from ur7e_bench.controllers.mpc import VelocityMPC  # noqa: E402
from ur7e_bench.controllers.nmpc import TaskSpaceNMPC  # noqa: E402
from ur7e_bench.env import UREnv  # noqa: E402
from ur7e_bench.metrics import tracking_metrics  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.randomization import OOD_PAYLOAD_KG, sample_plant  # noqa: E402
from ur7e_bench.references import figure_eight  # noqa: E402

SPEEDS = (0.25, 0.5, 0.75, 1.0)
HELDOUT_PLANTS = 4
HELDOUT_SEED = 9999          # never used by tune.py (it uses 1000 + tuning seed)
SENSOR_NOISE = 1e-4
MAKERS = {"VelPID+FF": VelocityPIDFeedforward, "MPC": VelocityMPC, "NMPC": TaskSpaceNMPC}

COLORS = {"MPC": "#2a78d6", "VelPID+FF": "#eb6834", "NMPC": "#1baf7a"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def main():
    tuned = json.loads((ROOT / "results" / "tuned_gains_velocity_dr.json").read_text())
    rng = np.random.default_rng(HELDOUT_SEED)
    scenarios = {
        "held-out randomized plants": [sample_plant(rng) for _ in range(HELDOUT_PLANTS)],
        f"unmodeled +{OOD_PAYLOAD_KG:g} kg payload (out of distribution)":
            [PlantParams(extra_payload_kg=OOD_PAYLOAD_KG)],
    }
    refs = {s: figure_eight(speed=s) for s in SPEEDS}
    rows, series = [], {}
    for scen, plants in scenarios.items():
        for name, runs in tuned["controllers"].items():
            for s in SPEEDS:
                per_seed = []
                for run in runs:
                    vals = []
                    for i, plant in enumerate(plants):
                        env = UREnv(plant=plant, mode="velocity", sensor_noise_std=SENSOR_NOISE, seed=i)
                        r = env.run(MAKERS[name](**run["best_params"]), refs[s])
                        m = tracking_metrics(r)
                        vals.append(m["ee_rmse_mm"])
                        rows.append({"scenario": scen, "controller": name, "tuning_seed": run["seed"],
                                     "plant_index": i, "mode": r.mode, "rate_hz": r.rate_hz,
                                     "speed": s, **m})
                    per_seed.append(float(np.mean(vals)))   # mean over plants for this tuning seed
                series[(scen, name, s)] = per_seed
            print(scen, name, [f"{np.median(series[(scen, name, s)]):.2f}" for s in SPEEDS])

    out = ROOT / "results"
    with open(out / "metrics_velocity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    for ax, scen in zip(axes, scenarios):
        ax.set_facecolor(SURFACE)
        for name in tuned["controllers"]:
            v = np.array([series[(scen, name, s)] for s in SPEEDS])
            med = np.median(v, axis=1)
            ax.plot(SPEEDS, med, "-o", color=COLORS[name], lw=2, ms=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=name)
            ax.vlines(SPEEDS, v.min(axis=1), v.max(axis=1), color=COLORS[name], lw=2)
        ax.set_title(scen, color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel("trajectory speed (x of base figure-8)")
        ax.set_ylabel("end-effector L2 RMSE [mm]")
        ax.set_xticks(SPEEDS)
        ax.set_xlim(0.15, 1.1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Velocity interface (PolyScope 5.22), all tuned on the same randomized plants; "
                 "markers = median of 3 tuning seeds, bars = min-max", fontsize=9.5, color=INK2,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "rmse_vs_speed_velocity.png", dpi=150, facecolor=SURFACE)
    print("saved results/metrics_velocity.csv and results/rmse_vs_speed_velocity.png")


if __name__ == "__main__":
    main()
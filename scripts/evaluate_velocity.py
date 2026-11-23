"""Evaluate velocity-interface controllers tuned on randomized plants.

Reads results/tuned_gains_velocity_dr[_<task>].json (from
`python scripts/tune.py --mode velocity --dr 6 [--task wrist]`) and evaluates every tuning seed:

* held-out randomized plants: HELDOUT_PLANTS plants drawn from the training
  distribution with a seed never used for tuning, at every sweep speed;
* out-of-distribution: unmodeled +2 kg payload (outside the training range).

Rows are labelled with interface and decision rate. A trained RL policy can be
added later through controllers.learned.PolicyController.

Usage:   python scripts/evaluate_velocity.py [--task figure8|wrist] [--cost position|pose] [--ppo SEED ...]
         --ppo adds trained PPO policies (results/ppo_seed{SEED}.zip + _vecnorm.pkl), one per
         training seed, evaluated exactly like the tuned controllers. The RL env currently
         trains on figure8 with the position cost only, so --ppo is limited to that pair.
Outputs: results/metrics_velocity[_<task>][_pose].csv, results/rmse_vs_speed_velocity[_<task>][_pose].png
         (no task suffix for figure8). Top row: position L2 RMSE; bottom row: orientation
         RMS angle error. Shaded speeds: the joint reference exceeds the speed limit.
"""
from __future__ import annotations

import argparse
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
from ur7e_bench.references import TASKS  # noqa: E402

SPEEDS = (0.25, 0.5, 0.75, 1.0)
HELDOUT_PLANTS = 4
HELDOUT_SEED = 9999          # never used by tune.py (it uses 1000 + tuning seed)
SENSOR_NOISE = 1e-4
MAKERS = {"VelPID+FF": VelocityPIDFeedforward, "MPC": VelocityMPC, "NMPC": TaskSpaceNMPC}

COLORS = {"MPC": "#2a78d6", "VelPID+FF": "#eb6834", "NMPC": "#1baf7a", "PPO": "#8a4fd6"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), default="figure8")
    ap.add_argument("--cost", choices=("position", "pose"), default="position",
                    help="which tuning to evaluate (see tune.py --cost)")
    ap.add_argument("--gains", help="gains file to evaluate (default results/tuned_gains_velocity_dr[_task][_pose].json); "
                    "outputs then get the same suffix as the gains file")
    ap.add_argument("--ppo", type=int, nargs="+", default=[], metavar="SEED",
                    help="also evaluate results/ppo_seed{SEED}.zip (one entry per training seed)")
    args = ap.parse_args()
    if args.ppo and (args.task, args.cost) != ("figure8", "position"):
        raise SystemExit("--ppo: the RL env trains on figure8 with the position cost only")
    sfx = ("" if args.task == "figure8" else "_" + args.task) + ("" if args.cost == "position" else "_" + args.cost)
    gains_path = ROOT / "results" / f"tuned_gains_velocity_dr{sfx}.json"
    if args.gains:
        gains_path = pathlib.Path(args.gains)
        sfx = gains_path.stem.replace("tuned_gains_velocity_dr", "") or sfx
    tuned = json.loads(gains_path.read_text())
    if (tuned.get("task", "figure8"), tuned.get("cost", "position")) != (args.task, args.cost):
        raise SystemExit(f"gains file was tuned on {tuned.get('task', 'figure8')}/{tuned.get('cost', 'position')}, "
                         f"not {args.task}/{args.cost}")
    policies = {}
    if args.ppo:
        from ur7e_bench.controllers.learned import load_ppo
        policies = {sd: load_ppo(sd) for sd in args.ppo}
        tuned["controllers"]["PPO"] = [{"seed": sd, "best_params": {}} for sd in args.ppo]

    def make(name, run):
        return policies[run["seed"]] if name == "PPO" else MAKERS[name](**run["best_params"])

    rng = np.random.default_rng(HELDOUT_SEED)
    scenarios = {
        "held-out randomized plants": [sample_plant(rng) for _ in range(HELDOUT_PLANTS)],
        f"unmodeled +{OOD_PAYLOAD_KG:g} kg payload (out of distribution)":
            [PlantParams(extra_payload_kg=OOD_PAYLOAD_KG)],
    }
    refs = {s: TASKS[args.task](speed=s) for s in SPEEDS}
    over = [s for s in SPEEDS if getattr(refs[s], "limit_ratio", 0.0) > 1.0]
    rows, series = [], {}
    for scen, plants in scenarios.items():
        for name, runs in tuned["controllers"].items():
            for s in SPEEDS:
                per_seed = []
                for run in runs:
                    vals = []
                    for i, plant in enumerate(plants):
                        env = UREnv(plant=plant, mode="velocity", sensor_noise_std=SENSOR_NOISE, seed=i)
                        r = env.run(make(name, run), refs[s])
                        m = tracking_metrics(r)
                        vals.append((m["ee_rmse_mm"], m["ori_rms_deg"]))
                        rows.append({"scenario": scen, "controller": name, "tuning_seed": run["seed"],
                                     "plant_index": i, "mode": r.mode, "rate_hz": r.rate_hz,
                                     "speed": s, **m})
                    per_seed.append(np.mean(vals, axis=0))   # mean over plants for this tuning (or training) seed
                series[(scen, name, s)] = np.array(per_seed)   # (seeds, 2): [mm, deg]
            print(scen, name, "pos mm", [f"{np.median(series[(scen, name, s)][:, 0]):.2f}" for s in SPEEDS],
                  "ori deg", [f"{np.median(series[(scen, name, s)][:, 1]):.2f}" for s in SPEEDS], flush=True)

    out = ROOT / "results"
    with open(out / f"metrics_velocity{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), facecolor=SURFACE, sharex=True)
    ylabels = ("end-effector L2 RMSE [mm]", "orientation RMS error [deg]")
    for col, scen in enumerate(scenarios):
        for row in range(2):
            ax = axes[row, col]
            ax.set_facecolor(SURFACE)
            if over:   # one band from midway below the first infeasible speed to the axis end
                lo = min(over)
                below = [s for s in SPEEDS if s < lo]
                ax.axvspan((lo + max(below)) / 2 if below else 0.15, 1.1, color=GRID, alpha=0.5, lw=0)
            for name in tuned["controllers"]:
                v = np.array([series[(scen, name, s)][:, row] for s in SPEEDS])
                med = np.median(v, axis=1)
                ax.plot(SPEEDS, med, "-o", color=COLORS[name], lw=2, ms=8,
                        markeredgecolor=SURFACE, markeredgewidth=2, label=name)
                ax.vlines(SPEEDS, v.min(axis=1), v.max(axis=1), color=COLORS[name], lw=2)
            if row == 0:
                ax.set_title(scen, color=INK, fontsize=10.5, loc="left")
            else:
                ax.set_xlabel(f"trajectory speed (x of base {args.task} path)")
            ax.set_ylabel(ylabels[row])
            ax.set_xticks(SPEEDS)
            ax.set_xlim(0.15, 1.1)
            if args.task == "wrist":
                ax.set_yscale("log")
            else:
                ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID, lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=9)
    note = "; shaded = joint reference exceeds the joint speed limit" if over else ""
    fig.suptitle(f"Task {args.task}, {args.cost} cost, velocity interface (PolyScope 5.22), all tuned on the same "
                 f"randomized plants\nmarkers = median of 3 tuning seeds, bars = min-max{note}", fontsize=9,
                 color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"rmse_vs_speed_velocity{sfx}.png", dpi=150, facecolor=SURFACE)
    print(f"saved results/metrics_velocity{sfx}.csv and results/rmse_vs_speed_velocity{sfx}.png")


if __name__ == "__main__":
    main()
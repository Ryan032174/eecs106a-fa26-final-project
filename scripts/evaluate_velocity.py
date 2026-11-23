"""Evaluate velocity-interface controllers tuned on randomized plants.

Reads results/tuned_gains_velocity_dr[_<task>].json (from
`python scripts/tune.py --mode velocity --dr 6 [--task wrist]`) and evaluates every tuning seed:

* held-out randomized plants: HELDOUT_PLANTS plants drawn from the training
  distribution with a seed never used for tuning, at every sweep speed;
* out-of-distribution: unmodeled +2 kg payload (outside the training range).

Rows include the exact episode cost, failure reason, completion and compute time.
Use --rate-hz 50 with gains retuned at 50 Hz for the matched-rate comparison.

Usage:   python scripts/evaluate_velocity.py [--task circle|figure8|wrist] [--cost position|pose] [--ppo SEED ...]
         --ppo adds trained PPO policies (results/ppo_seed{SEED}.zip + _vecnorm.pkl), one per
         training seed. Its paired manifest must match the task/cost and cost protocol.
         Use --ppo-dir for checkpoints stored outside results/.
Outputs: results/metrics_velocity[_<task>][_pose].csv, results/rmse_vs_speed_velocity[_<task>][_pose].png
         (no task suffix for figure8). Top row: position L2 RMSE; bottom row: orientation
         RMS angle error. Shaded speeds: the joint reference exceeds the speed limit.
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
import importlib.metadata
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ur7e_bench.controllers.classical import VelocityPIDFeedforward  # noqa: E402
from ur7e_bench.controllers.mpc import VelocityMPC  # noqa: E402
from ur7e_bench.controllers.nmpc import TaskSpaceNMPC  # noqa: E402
from ur7e_bench.env import STREAM_HZ, SUBSTEPS, UREnv  # noqa: E402
from ur7e_bench.metrics import (COST_PROTOCOL, episode_cost, ppo_episode_cost, rollout_constraint_penalty,
                               tracking_metrics, training_episode_cost)  # noqa: E402
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL  # noqa: E402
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


def complete_stat(values, statistic):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(statistic(values)) if values.size else np.nan


def main():
    started = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), default="figure8")
    ap.add_argument("--cost", choices=("position", "pose"), default="position",
                    help="which tuning to evaluate (see tune.py --cost)")
    ap.add_argument("--ppo", type=int, nargs="+", default=[], metavar="SEED",
                    help="also evaluate results/ppo_seed{SEED}.zip (one entry per training seed)")
    ap.add_argument("--ppo-dir", type=pathlib.Path, default=ROOT / "results")
    ap.add_argument("--rate-hz", type=float, help="use gains explicitly retuned at this rate")
    ap.add_argument("--tuned", type=pathlib.Path, help="override the tuned gains file")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "results")
    ap.add_argument("--constraint-penalty", type=float, default=0.0,
                    help="must match the penalty used for baseline tuning and PPO training")
    args = ap.parse_args()
    if not np.isfinite(args.constraint_penalty) or args.constraint_penalty < 0:
        ap.error("constraint penalty must be finite and nonnegative")
    sfx = ("" if args.task == "figure8" else "_" + args.task) + ("" if args.cost == "position" else "_" + args.cost)
    sfx += "" if args.rate_hz is None else f"_{args.rate_hz:g}hz"
    sfx += "" if not args.constraint_penalty else f"_cp{args.constraint_penalty:g}"
    tuned_path = args.tuned or ROOT / "results" / f"tuned_gains_velocity_dr{sfx}.json"
    tuned = json.loads(tuned_path.read_text())
    if tuned.get("mode") != "velocity":
        raise SystemExit("expected velocity-interface gains")
    if (tuned.get("task", "figure8"), tuned.get("cost", "position")) != (args.task, args.cost):
        raise SystemExit(f"gains file was tuned on {tuned.get('task', 'figure8')}/{tuned.get('cost', 'position')}, "
                         f"not {args.task}/{args.cost}")
    if args.rate_hz is not None and tuned.get("rate_hz") != args.rate_hz:
        raise SystemExit("matched-rate evaluation requires gains RETUNED at that rate; use tune.py --rate-hz")
    if args.ppo and tuned.get("cost_protocol") != COST_PROTOCOL:
        raise SystemExit("retune baselines with the current shared failure/cost protocol before comparing PPO")
    if args.ppo and args.rate_hz not in (None, 50.0):
        raise SystemExit("the preserved PPO interface runs at 50 Hz")
    if tuned.get("constraint_penalty_weight", 0.0) != args.constraint_penalty:
        raise SystemExit("retune baselines with the same --constraint-penalty")
    if args.constraint_penalty and tuned.get("constraint_protocol") != CONSTRAINT_PROTOCOL:
        raise SystemExit("retune baselines with the current MPC constraint definitions")
    lever = 0.1 if args.cost == "pose" else 0.0
    policies = {}
    if args.ppo:
        from ur7e_bench.controllers.learned import load_ppo
        policies = {sd: load_ppo(sd, args.ppo_dir, expected_task=args.task, expected_cost=args.cost)
                    for sd in args.ppo}
        for sd, policy in policies.items():
            if policy.benchmark_config.get("constraint_penalty_weight", 0.0) != args.constraint_penalty:
                raise SystemExit(f"PPO seed {sd} was trained with a different constraint penalty")
            if args.constraint_penalty and policy.benchmark_config.get("constraint_protocol") != CONSTRAINT_PROTOCOL:
                raise SystemExit(f"PPO seed {sd} uses a different constraint protocol")
        tuned["controllers"]["PPO"] = [{"seed": sd, "best_params": {}} for sd in args.ppo]

    def make(name, run):
        if name == "PPO":
            return policies[run["seed"]]
        rate = {} if tuned.get("rate_hz") is None else {"rate_hz": tuned["rate_hz"]}
        return MAKERS[name](**run["best_params"], **rate)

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
                        r = env.run(make(name, run), refs[s], ori_lever_m=lever)
                        m = tracking_metrics(r)
                        vals.append((np.nan, np.nan) if r.failed else (m["ee_rmse_mm"], m["ori_rms_deg"]))
                        rows.append({"scenario": scen, "controller": name, "tuning_seed": run["seed"],
                                     "plant_index": i, "mode": r.mode, "rate_hz": r.rate_hz,
                                     "speed": s, "task": args.task, "cost": args.cost, "cost_protocol": COST_PROTOCOL,
                                     "episode_cost": episode_cost(r, ori_lever_m=lever),
                                     "training_episode_cost": training_episode_cost(r, lever),
                                     "ppo_episode_cost": ppo_episode_cost(r, args.constraint_penalty, ori_lever_m=lever),
                                     "constraint_penalty": rollout_constraint_penalty(r, args.constraint_penalty),
                                     "constraint_penalty_weight": args.constraint_penalty,
                                     "stream_steps": len(r.t), "physics_steps": len(r.t) * SUBSTEPS,
                                     "expected_stream_steps": r.expected_stream_steps,
                                     "simulated_time_s": len(r.t) / STREAM_HZ, **m})
                    # Curves only show complete seeds; failures stay visible in the CSV/summary.
                    per_seed.append(np.mean(vals, axis=0))
                series[(scen, name, s)] = np.array(per_seed)   # (seeds, 2): [mm, deg]
            print(scen, name, "pos mm", [f"{complete_stat(series[(scen, name, s)][:, 0], np.median):.2f}" for s in SPEEDS],
                  "ori deg", [f"{complete_stat(series[(scen, name, s)][:, 1], np.median):.2f}" for s in SPEEDS], flush=True)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"metrics_velocity{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for scen in scenarios:
        for name in tuned["controllers"]:
            for speed in SPEEDS:
                group = [r for r in rows if r["scenario"] == scen and r["controller"] == name and r["speed"] == speed]
                complete = [r for r in group if not r["failed"]]
                item = dict(scenario=scen, controller=name, speed=speed, episodes=len(group),
                            failure_rate=sum(r["failed"] for r in group) / len(group),
                            episode_cost=float(np.mean([r["episode_cost"] for r in group])))
                item["ppo_episode_cost"] = float(np.mean([r["ppo_episode_cost"] for r in group]))
                item["speed_constraint_count"] = sum(r["speed_constraint_count"] for r in group)
                item["acceleration_constraint_count"] = sum(r["acceleration_constraint_count"] for r in group)
                for key in ("ee_rmse_mm", "ee_peak_mm", "ori_rms_deg", "ori_peak_deg", "effort_rms_nm",
                            "smooth_rms_nm", "saturation_frac", "compute_ms_median", "compute_ms_p99"):
                    item[key + "_completed_mean"] = float(np.mean([r[key] for r in complete])) if complete else np.nan
                summary.append(item)
    with (out / f"summary_velocity{sfx}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("failures:", {name: sum(r["failed"] for r in rows if r["controller"] == name)
                        for name in tuned["controllers"]}, flush=True)
    metadata = dict(task=args.task, cost=args.cost, cost_protocol=COST_PROTOCOL,
                    constraint_protocol=CONSTRAINT_PROTOCOL, constraint_penalty_weight=args.constraint_penalty,
                    gains_file=str(tuned_path), gains_sha256=hashlib.sha256(tuned_path.read_bytes()).hexdigest(),
                    matched_rate_hz=args.rate_hz, ppo_seeds=args.ppo, ppo_dir=str(args.ppo_dir),
                    heldout_seed=HELDOUT_SEED, heldout_plants=HELDOUT_PLANTS, speeds=SPEEDS,
                    sensor_noise_std=SENSOR_NOISE, ood_payload_kg=OOD_PAYLOAD_KG,
                    episodes=len(rows), failures=sum(r["failed"] for r in rows),
                    stream_steps=sum(r["stream_steps"] for r in rows),
                    physics_steps=sum(r["physics_steps"] for r in rows),
                    simulated_time_s=sum(r["simulated_time_s"] for r in rows),
                    wall_s=time.perf_counter() - started, python=sys.version,
                    packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()})
    (out / f"evaluation_velocity{sfx}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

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
                med = np.array([complete_stat(x, np.median) for x in v])
                ax.plot(SPEEDS, med, "-o", color=COLORS[name], lw=2, ms=8,
                        markeredgecolor=SURFACE, markeredgewidth=2, label=name)
                ax.vlines(SPEEDS, [complete_stat(x, np.min) for x in v],
                          [complete_stat(x, np.max) for x in v], color=COLORS[name], lw=2)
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
    fig.suptitle(f"Task {args.task}, {args.cost} cost, velocity interface; rates and failure rates in CSV\n"
                 f"markers = median over seeds, bars = min-max; complete runs only{note}", fontsize=9,
                 color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"rmse_vs_speed_velocity{sfx}.png", dpi=150, facecolor=SURFACE)
    print(f"saved results/metrics_velocity{sfx}.csv and results/rmse_vs_speed_velocity{sfx}.png")


if __name__ == "__main__":
    main()

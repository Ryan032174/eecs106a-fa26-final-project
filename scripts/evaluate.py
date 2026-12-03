"""Evaluate tuned controllers on a speed sweep and an unmodeled-payload test.

Rows are labelled with interface (mode) and decision rate, as the benchmark
protocol requires. Each tuned controller is evaluated once per tuning seed, so
the spread across tuning seeds is reported (the classical analogue of RL seeds).

Usage:  python scripts/evaluate.py
Outputs: results/metrics.csv, results/rmse_vs_speed.png, results/error_timeseries.png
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
from ur7e_bench.controllers.classical import ComputedTorque, PIDFeedforward  # noqa: E402
from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD  # noqa: E402
from ur7e_bench.metrics import tracking_metrics  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.references import figure_eight  # noqa: E402

SPEEDS = (0.25, 0.5, 0.75, 1.0)
SCENARIOS = {
    "in-distribution (residual friction)": PlantParams(),
    "unmodeled +2 kg payload": PlantParams(extra_payload_kg=2.0),
}
SENSOR_NOISE = MEASURED_JOINT_NOISE_STD   # measured on the lab arm (env.py)

# Reference palette (dataviz skill, light mode): categorical slots 1-3 + ink.
COLORS = {"CTC": "#2a78d6", "PID+FF": "#eb6834", "PID (no feedforward)": "#1baf7a"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def make_controllers(tuned):
    out = {}
    out["CTC"] = [ComputedTorque(**r["best_params"]) for r in tuned["CTC"]]
    out["PID+FF"] = [PIDFeedforward(**r["best_params"]) for r in tuned["PID+FF"]]
    # Ablation: same tuned PID gains, feedforward removed.
    out["PID (no feedforward)"] = [
        PIDFeedforward(**r["best_params"], feedforward=False, name="PID (no feedforward)")
        for r in tuned["PID+FF"]
    ]
    return out


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0],
                            epilog="Takes no options; see the module docstring.").parse_args()
    tuned = json.loads((ROOT / "results" / "tuned_gains.json").read_text())["controllers"]
    ctrls = make_controllers(tuned)
    refs = {s: figure_eight(speed=s) for s in SPEEDS}
    rows, series = [], {}
    ts_example = {}
    for scen, plant in SCENARIOS.items():
        env = UREnv(plant=plant, mode="torque", sensor_noise_std=SENSOR_NOISE)
        for name, seeds in ctrls.items():
            for s in SPEEDS:
                vals = []
                for k, c in enumerate(seeds):
                    r = env.run(c, refs[s])
                    m = tracking_metrics(r)
                    vals.append(m["ee_rmse_mm"])
                    rows.append({"scenario": scen, "controller": name, "tuning_seed": k,
                                 "mode": r.mode, "rate_hz": r.rate_hz, "speed": s, **m})
                    if s == 1.0 and k == 0 and scen.startswith("in-dist"):
                        ts_example[name] = (r.t, 1e3 * np.linalg.norm(r.tcp - r.tcp_ref, axis=1))
                series[(scen, name, s)] = vals
            print(scen, name, [f"{np.median(series[(scen, name, s)]):.2f}" for s in SPEEDS])

    out = ROOT / "results"
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})

    # Figure 1: RMSE vs speed, one panel per scenario (own y-scale each; not dual-axis).
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    for ax, scen in zip(axes, SCENARIOS):
        ax.set_facecolor(SURFACE)
        for name in ctrls:
            v = np.array([series[(scen, name, s)] for s in SPEEDS])  # (speeds, seeds)
            med = np.median(v, axis=1)
            ax.plot(SPEEDS, med, "-o", color=COLORS[name], lw=2, ms=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=name)
            ax.vlines(SPEEDS, v.min(axis=1), v.max(axis=1), color=COLORS[name], lw=2)
        ax.set_title(scen, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("trajectory speed (x of base figure-8)")
        ax.set_ylabel("end-effector L2 RMSE [mm]")
        ax.set_xticks(SPEEDS)
        ax.set_xlim(0.15, 1.1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    axes[1].text(0.98, 0.95, "PID+FF and PID (no feedforward) overlap:\nboth are unstable at the wrist with this payload",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    fig.suptitle("Tracking error vs speed (torque interface, 500 Hz; markers = median of 3 "
                 "tuning seeds, bars = min-max)", fontsize=10, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "rmse_vs_speed.png", dpi=150, facecolor=SURFACE)

    # Figure 2: error time series at 1.0x, in-distribution.
    fig, ax = plt.subplots(figsize=(10, 3.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for name, (t, e) in ts_example.items():
        ax.plot(t, e, color=COLORS[name], lw=2, label=name)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("end-effector L2 error [mm]")
    ax.set_title("Error over one 1.0x figure-8 run (in-distribution; first second is the "
                 "speed ramp)", loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "error_timeseries.png", dpi=150, facecolor=SURFACE)
    print("saved results/metrics.csv and plots")


if __name__ == "__main__":
    main()
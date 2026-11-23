"""Plot tuning convergence (best-so-far cost vs trial) for every controller and seed.

Shows whether each controller was tuned to a plateau, the evidence that every
controller was optimised independently under the same rule (tune.py --plateau).

Usage:  python scripts/plot_convergence.py results/tuned_gains_velocity_dr.json
Output: the same path with _convergence.png
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gains", type=pathlib.Path)
    args = ap.parse_args()
    tuned = json.loads(args.gains.read_text())
    names = list(tuned["controllers"])
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        for run in tuned["controllers"][name]:
            curve = run.get("best_so_far", [])
            ax.plot(range(1, len(curve) + 1), curve, label=f"seed {run['seed']} ({len(curve)} trials)")
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("trial")
        ax.set_ylabel("best cost so far")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{args.gains.name}: budget rule {tuned.get('trials_per_seed')}", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    out = args.gains.with_name(args.gains.stem + "_convergence.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()

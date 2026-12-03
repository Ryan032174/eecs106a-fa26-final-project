"""Plot tuning convergence: best cost so far vs trial, per controller and tuning seed.

Reads every results/tuned_gains*.json and writes results/convergence_<name>.png next to
it. A curve that is still falling at its last trial means that controller was not
tuned to convergence, which would make the comparison unfair to it.

    python scripts/plot_convergence.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COLORS = {"MPC": "#2a78d6", "VelPID+FF": "#eb6834", "NMPC": "#1baf7a",
          "CTC": "#eda100", "PID+g": "#c2338a", "PID+ModelFF": "#0f9fb0", "PID+FF": "#eb6834"}
INK2, GRID, SURFACE = "#52514e", "#e1e0d9", "#fcfcfb"


def plot(path: pathlib.Path) -> pathlib.Path | None:
    data = json.loads(path.read_text())
    ctrls = data.get("controllers", {})
    if not ctrls or not all("best_so_far" in r for runs in ctrls.values() for r in runs):
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for name, runs in ctrls.items():
        base = name.replace(" (feasible ref)", "")
        feas = name != base
        for i, r in enumerate(runs):
            y = np.asarray(r["best_so_far"], dtype=float)
            ax.plot(np.arange(1, len(y) + 1), y, "--" if feas else "-", color=COLORS.get(base, "#555"),
                    lw=1.6, alpha=0.9, label=name if i == 0 else None)
    ax.set_yscale("log")
    ax.set_xlabel("trial")
    ax.set_ylabel("best episode cost so far")
    ax.grid(color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"{path.stem}: {data.get('protocol', 'fixed budget')}; one line per tuning seed",
                 fontsize=9, color=INK2, loc="left")
    fig.tight_layout()
    out = path.with_name("convergence_" + path.stem.replace("tuned_gains", "").strip("_") + ".png")
    if out.name == "convergence_.png":
        out = path.with_name("convergence_torque.png")
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return out


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0],
                            epilog="Takes no options; see the module docstring.").parse_args()
    made = [plot(p) for p in sorted((ROOT / "results").glob("tuned_gains*.json")) if ".partial" not in p.name]
    for m in made:
        if m:
            print("saved", m.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Heatmap summaries for slides: controllers x conditions in one picture.

Reads the same files as make_figures.py and robustness_sweep.py (frozen metrics plus the later
evaluations they merge, and results/robustness/sweep_velocity_figure8.csv) and writes to
results/figures/:

* heatmap_results_<mode>.png  L2 position RMSE (mm) at 1.0x per controller and task, held-out
                              plants and the unmodeled +2 kg payload; colour = error (log scale)
* heatmap_robustness.png      the robustness sweep at the end of each factor's range: cell text =
                              L2 position RMSE (mm), colour = error relative to the controller's
                              own nominal run (log scale), so "who degrades where" reads at a glance

    python scripts/make_heatmaps.py

Aggregation is make_figures.py's: mean over plants per seed, median over seeds, FAIL if any
episode of any seed failed. Nothing is re-run; only result files are read.
"""
from __future__ import annotations

import csv
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mf = _load("make_figures")

# sequential blue ramp (dataviz reference palette, steps 100 -> 700); FAIL is a dark neutral
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
FAIL_FILL, EMPTY_FILL = "#3a3936", mf.SURFACE

ROWS = {
    "velocity": ["MPC (feasible ref)", "MPC at 50 Hz (feasible ref)", "NMPC", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)",
                 "PID+ModelFF refined (feasible ref)", "VelPID+FF (feasible ref)", "PPO residual",
                 "PPO (tracking reward)", "PPO", "SAC (tracking reward)"],
    "torque": ["MPC (feasible ref)", "NMPC", "PID+FF (feasible ref)", "PID+g (feasible ref)",
               "CTC (feasible ref)", "PPO on torques t2 (PD-target actions)", "PPO on torques t1 (tracking reward)"],
}
# row labels where the table name hides what a row is
LABELS = {
    ("velocity", "PPO"): "PPO (shaped reward)",
    ("velocity", "PPO residual"): "PPO residual (on PID+ModelFF)",
    ("torque", "PPO on torques t1 (tracking reward)"): "PPO, torque actions (t1)",
    ("torque", "PPO on torques t2 (PD-target actions)"): "PPO, PD-target actions (t2)",
}
TASKS = [("figure8", ""), ("wrist, pose cost", "_wrist_pose")]
SWEEP_ROWS = ["MPC (feasible ref)", "NMPC", "PID+ModelFF refined (feasible ref)", "PID+ModelFF (feasible ref)",
              "PID+g (feasible ref)", "VelPID+FF (feasible ref)", "PPO residual", "PPO (tracking reward)",
              "SAC (tracking reward)"]
# (factor, level, column label); the first column is the nominal run
SWEEP_COLS = [("servo_tau", 1.0, "nominal"), ("servo_tau", 2.0, "servo time\nconstant x2"),
              ("servo_tau", 0.5, "servo time\nconstant x0.5"), ("servo_delay", 12, "servo delay\n12 ms (nom. 4)"),
              ("link_mass", 1.2, "link mass and\ninertia x1.2"), ("payload", 3.0, "unmodeled\npayload 3 kg"),
              ("noise", 100, "sensor noise\nx100"), ("rate", 0.25, "control rate\nx0.25")]


def violations(path, extras, rates=None):
    """{(scenario, controller, speed): mean joint speed + acceleration limit violations per episode}
    (velocity interface only; the torque files have no constraint columns). Fills rates[controller]
    with its decision rate (Hz) when a dict is given."""
    acc = {}
    for src, only, rename in [(path, None, None)] + [(p, c, n) for p, c, n in extras if p.exists()]:
        with open(src, newline="") as f:
            for row in csv.DictReader(f):
                ctrl = row["controller"]
                if rename is not None:
                    if ctrl != only:
                        continue
                    ctrl = rename
                if rates is not None and row.get("rate_hz"):
                    rates.setdefault(ctrl, set()).add(float(row["rate_hz"]))
                if "speed_constraint_count" not in row:
                    continue
                n = float(row["speed_constraint_count"] or 0) + float(row["acceleration_constraint_count"] or 0)
                acc.setdefault((row["scenario"], ctrl, float(row["speed"])), []).append(n)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_blue", RAMP)


def _ink(rgba):
    r, g, b = rgba[:3]
    lum = 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2
    return mf.INK if lum > 0.28 else "#fcfcfb"


def draw(values, texts, rows, cols, norm, title, cbar_label, path, col_w=2.3):
    """values: rows x cols array (nan = FAIL, None/inf = not run)."""
    import matplotlib.pyplot as plt
    cmap = _cmap()
    n, m = len(rows), len(cols)
    fig, ax = plt.subplots(figsize=(3.9 + col_w * m, 0.62 * n + 2.3))
    fig.patch.set_facecolor(mf.SURFACE)
    ax.set_facecolor(mf.SURFACE)
    for i in range(n):
        for j in range(m):
            v, t = values[i][j], texts[i][j]
            if t is None or t == "":
                fill, ink, t = EMPTY_FILL, mf.INK2, ("not run" if t is None else "trained\nrate only")
            elif t == "FAIL":
                fill, ink = FAIL_FILL, "#fcfcfb"
            else:
                fill = cmap(norm(v))
                ink = _ink(fill)
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=fill, edgecolor=mf.SURFACE, linewidth=3))
            ax.text(j + 0.5, i + 0.5, t, ha="center", va="center", fontsize=12 if t != "not run" else 10,
                    color=ink, fontweight="bold" if t == "FAIL" else "normal")
    ax.set_xlim(0, m)
    ax.set_ylim(n, 0)
    ax.set_xticks(np.arange(m) + 0.5, cols, fontsize=10.5, color=mf.INK)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n) + 0.5, rows, fontsize=11.5, color=mf.INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, colors=mf.INK2)
    mf.log_axis(cb.ax.yaxis)
    cb.set_label(cbar_label, fontsize=10, color=mf.INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=mf.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=mf.SURFACE)
    plt.close(fig)
    return path


def results_heatmap(mode, out):
    from matplotlib.colors import LogNorm
    tables, viol, rates = {}, {}, {}
    for task, sfx in TASKS:
        path = RESULTS / f"metrics_{mode}{sfx}.csv"
        if path.exists():
            extras = mf.extra_files(mode, sfx)
            tables[task] = mf.load_metrics(path, extras)[0]
            viol[task] = violations(path, extras, rates)
    if not tables:
        return None
    cols, keys = [], []
    for task, _ in TASKS:
        if task not in tables:
            continue
        ood = next((k[0] for k in tables[task] if k[0] != mf.HELDOUT), None)
        for scen, lab in ((mf.HELDOUT, "held-out plants"), (ood, "+2 kg payload")):
            cols.append(f"{task}\n{lab}")
            keys.append((task, scen))
    rows = [r for r in ROWS[mode] if any((s, r, 1.0) in tables[t] for t, s in keys)]
    vals, texts = [], []
    for r in rows:
        vrow, trow = [], []
        for task, scen in keys:
            a = tables[task].get((scen, r, 1.0))
            if a is None:
                vrow.append(np.inf); trow.append(None)
                continue
            v = mf.median_or_fail(a)
            nv = viol.get(task, {}).get((scen, r, 1.0), 0.0)
            mark = f"\n({nv:.0f} violation{'s' if round(nv) != 1 else ''}/run)" if nv >= 1 else ""
            vrow.append(v); trow.append("FAIL" if not np.isfinite(v) else f"{v:.2f}{mark}")
        vals.append(vrow); texts.append(trow)
    finite = [v for row in vals for v in row if np.isfinite(v)] or [0.1, 10.0]
    norm = LogNorm(vmin=min(finite), vmax=max(finite))
    def rate_text(r):
        if r == "PPO residual":
            return "  ·  50 Hz on a 500 Hz base"        # the policy decides at 50 Hz on PID+ModelFF
        hz = sorted(rates.get(r, ()))
        if not hz or " Hz" in r:                       # the name already says it
            return ""
        return f"  ·  {hz[0]:g} Hz" if len(hz) == 1 else f"  ·  {hz[0]:g}-{hz[-1]:g} Hz"
    labels = [LABELS.get((mode, r), r) + rate_text(r) for r in rows]
    return draw(vals, texts, labels, cols, norm,
                f"{mode} interface, speed 1.0x: L2 position RMSE (mm), median over 3 seeds; joint speed/acceleration limit violations per run in brackets",
                "position RMSE, L2 (mm, log)", out / f"heatmap_results_{mode}.png")


def robustness_heatmap(out):
    from matplotlib.colors import LogNorm
    path = RESULTS / "robustness/sweep_velocity_figure8.csv"
    if not path.exists():
        return None
    acc = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["controller"], r["factor"], float(r["level"]))
            v = np.nan if str(r["failed"]) in ("True", "true", "1") else float(r["ee_rmse_mm"])
            acc.setdefault(key, {}).setdefault(r["seed"], []).append(v)
    med = {k: mf.median_or_fail(np.array([np.mean(v) for v in seeds.values()])) for k, seeds in acc.items()}
    rows = [r for r in SWEEP_ROWS if (r, "servo_tau", 1.0) in med]
    vals, texts = [], []
    for r in rows:
        nominal = med[(r, "servo_tau", 1.0)]
        vrow, trow = [], []
        for f, lv, _ in SWEEP_COLS:
            v = med.get((r, f, float(lv)))
            if v is None and f == "rate" and mf.family(r) == "RL":
                vrow.append(np.inf); trow.append("")      # policies run at their trained rate only
            elif v is None:
                vrow.append(np.inf); trow.append(None)
            elif not np.isfinite(v):
                vrow.append(np.nan); trow.append("FAIL")
            else:
                vrow.append(max(v / nominal, 1.0)); trow.append(f"{v:.2f}")
        vals.append(vrow); texts.append(trow)
    norm = LogNorm(vmin=1.0, vmax=20.0, clip=True)
    labels = [LABELS.get(("velocity", r), r) for r in rows]
    return draw(vals, texts, labels, [c for _, _, c in SWEEP_COLS], norm,
                "Robustness sweep, figure-8 at 1.0x (no retuning or retraining): cell = L2 position RMSE (mm)",
                "error / own nominal error (log; 1 = unchanged or better)", out / "heatmap_robustness.png", col_w=1.75)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0],
                            epilog="Takes no options; see the module docstring.").parse_args()
    import matplotlib
    matplotlib.use("Agg")
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for p in (results_heatmap("velocity", out), results_heatmap("torque", out), robustness_heatmap(out)):
        if p is not None:
            print("saved", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

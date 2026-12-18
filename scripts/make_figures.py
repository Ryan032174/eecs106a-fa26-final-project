"""Presentation figures and summary tables from the evaluation results.

Reads results/metrics_<mode>[_<task>][_pose].csv (written by evaluate_velocity.py) and
every results/**/ppo_seed<N>_validation.csv (written by train_ppo.py), and writes to
results/figures/:

* headline_<mode>.png        L2 position RMSE per controller at one speed, one panel per task
* speed_<mode><sfx>.png      error vs speed for the properly applied controllers
* robustness_<mode><sfx>.png held-out plants vs the unmodeled +2 kg payload
* ppo_learning.png           PPO validation error during training (median over seeds per setup),
                             with the classical level
Later PPO evaluations saved as results/metrics_<mode><sfx>_tracking.csv add a
"PPO (tracking reward)" row (EXTRA_PPO); later classical evaluations in their own folder
(EXTRA_FILES, e.g. results/v2/ for the refined PID+ModelFF) add a row next to their controller.
The frozen metrics files are only read.
* summary_<mode>.md          the numbers behind the figures (median over tuning seeds)

    python scripts/make_figures.py                 # speed 1.0 headline, 0.75 robustness
    python scripts/make_figures.py --speed 0.75 --robust-speed 0.5

Aggregation is the same as evaluate_velocity.py's printout: mean over plants per tuning
seed (a seed counts as FAIL if any of its episodes failed), then the median over seeds;
a controller is FAIL at a speed if any seed failed. All errors are L2 norms of the
tool position error (mm), RMS over the run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

HELDOUT = "held-out randomized plants"
TASK_FILES = [("figure8", ""), ("wrist", "_wrist"), ("wrist, pose cost", "_wrist_pose")]
# Later PPO evaluations kept next to the frozen file (results/metrics_<mode><sfx><extra>.csv): only
# their PPO rows are merged in, under this name. The frozen files themselves are never modified.
# (file suffix, controller name in that file, name shown in the figures)
EXTRA_PPO = [("_tracking", "PPO", "PPO (tracking reward)"),
             ("_pdtarget", "PPO", "PPO (PD-target actions)"),
             ("_sac_tracking", "SAC", "SAC (tracking reward)")]
# Later classical evaluations in their own folder (path relative to results/, {mode}/{sfx} filled in):
# only the named controller's rows are merged in, under the shown name, right after that controller.
# (path template, controller name in that file, name shown in the figures)
EXTRA_FILES = [("v2/metrics_{mode}{sfx}.csv", "PID+ModelFF (feasible ref)", "PID+ModelFF refined (feasible ref)"),
               # matched-rate check: MPC re-tuned at PPO's 50 Hz (results/tuned_gains_velocity_dr_matched50hz.json)
               ("metrics_{mode}{sfx}_matched50hz.csv", "MPC (feasible ref)", "MPC at 50 Hz (feasible ref)")]

# torque-interface PPO is t1 (pure torques) / t2 (PD-target): named so they are never read as the
# velocity-interface PPO with the same reward
TORQUE_NAMES = {"PPO (tracking reward)": "PPO on torques t1 (tracking reward)",
                "PPO (PD-target actions)": "PPO on torques t2 (PD-target actions)"}


def extra_files(mode, sfx):
    """(file, controller in that file, name shown) for every later evaluation merged into a table."""
    out = [(RESULTS / f"metrics_{mode}{sfx}{x}.csv", c, TORQUE_NAMES.get(n, n) if mode == "torque" else n)
           for x, c, n in EXTRA_PPO]
    return out + [(RESULTS / t.format(mode=mode, sfx=sfx), c, n) for t, c, n in EXTRA_FILES]


# colours: validated categorical palette (dataviz reference instance), fixed order
FAMILY = {"PID-type": "#2a78d6", "model-based": "#1baf7a", "RL": "#eb6834"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PID_TYPE = ("VelPID+FF", "PID+g", "PID+FF")
# colour follows the controller (same colour in every figure); raw-reference variants are dashed.
# Velocity-only and torque-only controllers that never share a figure share a colour.
COLOR = {"VelPID+FF": "#2a78d6", "PID+FF": "#2a78d6", "PID+g": "#eb6834", "PID+ModelFF": "#eda100",
         "CTC": "#eda100", "MPC": "#1baf7a", "NMPC": "#6250d6", "PPO": "#e34948",
         "PPO residual": "#e87ba4", "PPO (tracking reward)": "#008300",
         # Mihir's refined PID+ModelFF: same colour as PID+ModelFF, dotted line / square markers
         "PID+ModelFF refined": "#eda100",
         "MPC at 50 Hz": "#1baf7a",
         # torque-only (no residual there) and velocity-only rows reuse colours free in their figures
         "PPO (PD-target actions)": "#e87ba4", "SAC (tracking reward)": "#5b5b5b",
         "PPO on torques t1 (tracking reward)": "#008300", "PPO on torques t2 (PD-target actions)": "#e87ba4"}


def base_of(name: str) -> str:
    return name.replace(" (feasible ref)", "")


def color_of(name: str) -> str:
    return COLOR.get(base_of(name), INK2)


def log_axis(axis):
    """Log axis with plain-number labels at 1-2-5 steps (no overlapping 3x10^-1 style labels)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def family(name: str) -> str:
    base = name.replace(" (feasible ref)", "")
    if base.startswith(("PPO", "SAC")):
        return "RL"
    return "PID-type" if base in PID_TYPE else "model-based"


def is_failed(row) -> bool:
    if str(row.get("failed", "")).strip().lower() in ("true", "1"):
        return True
    try:
        return not math.isfinite(float(row.get("episode_cost", "0")))
    except ValueError:
        return False


def load_metrics(path: pathlib.Path, extras=()):
    """{(scenario, controller, speed): array over tuning seeds of mean-over-plants RMSE (NaN = failed)}

    extras: (path, controller, name) triples of later evaluations whose `controller` rows are
    added under `name`."""
    acc = defaultdict(lambda: defaultdict(list))
    order = []
    sources = [(path, None, None)] + [(p, c, n) for p, c, n in extras if p.exists()]
    for src, only, rename in sources:
        with open(src, newline="") as f:
            for row in csv.DictReader(f):
                ctrl = row["controller"]
                if rename is not None:
                    if ctrl != only:
                        continue
                    ctrl = rename
                key = (row["scenario"], ctrl, float(row["speed"]))
                if ctrl not in order:
                    if rename is not None and only in order:   # show it next to its source controller
                        order.insert(order.index(only) + 1, ctrl)
                    else:
                        order.append(ctrl)
                acc[key][row["tuning_seed"]].append(np.nan if is_failed(row) else float(row["ee_rmse_mm"]))
    out = {k: np.array([np.mean(v) for v in seeds.values()]) for k, seeds in acc.items()}
    return out, order


def median_or_fail(a):
    return np.nan if a is None or np.isnan(a).any() else float(np.median(a))


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def proper(order, task):
    """Controllers shown in line plots: drop raw-reference variants that have a feasible twin on the
    wrist task (their reference is infeasible), keep everything on the figure-8."""
    if task == "figure8":
        return list(order)
    return [c for c in order if c + " (feasible ref)" not in order]


def headline(mode, tables, speed, out):
    import matplotlib.pyplot as plt
    panels = [(t, *tables[t]) for t, _ in TASK_FILES if t in tables]
    if not panels:
        return None
    n = max(len(o) for _, _, o in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 0.42 * n + 1.6), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (task, data, order) in zip(axes[0], panels):
        style(ax)
        vals = [median_or_fail(data.get((HELDOUT, c, speed))) for c in order]
        finite = [v for v in vals if np.isfinite(v)]
        lo, hi = (min(finite) / 2, max(finite) * 3) if finite else (0.1, 10)
        y = np.arange(len(order))[::-1]
        for yi, c, v in zip(y, order, vals):
            if np.isfinite(v):
                ax.barh(yi, v - lo, height=0.62, color=FAMILY[family(c)], left=lo)
                ax.text(v * 1.08, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
            else:
                ax.text(lo * 1.1, yi, "FAIL", va="center", fontsize=8.5, color=INK2, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(lo, hi * 3)
        log_axis(ax.xaxis)
        ax.set_yticks(y, order, fontsize=9, color=INK)
        ax.set_title(task, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("position RMSE, L2 (mm, log scale)", fontsize=9, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in FAMILY.values()]
    fig.legend(handles, list(FAMILY), loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"{mode} interface, held-out plants, speed {speed:g}x (median over tuning seeds)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / f"headline_{mode}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def speed_plot(mode, task, sfx, data, order, out):
    import matplotlib.pyplot as plt
    ctrls = proper(order, task)
    speeds = sorted({k[2] for k in data if k[0] == HELDOUT})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    top = max([median_or_fail(data.get((HELDOUT, c, s))) for c in ctrls for s in speeds
               if np.isfinite(median_or_fail(data.get((HELDOUT, c, s))))] or [1.0]) * 2.5
    for c in ctrls:
        v = np.array([median_or_fail(data.get((HELDOUT, c, s))) for s in speeds])
        col = color_of(c)
        raw = c + " (feasible ref)" in order    # raw-reference twin of a feasible-ref controller
        fmt = "--o" if raw else (":s" if ("refined" in c or "50 Hz" in c) else "-o")
        ax.plot(speeds, v, fmt, color=col, lw=2, ms=4.5, label=c)
        fails = [s for s, x in zip(speeds, v) if not np.isfinite(x)]
        if fails:
            ax.plot(fails, [top] * len(fails), "x", color=col, ms=8, mew=2)
    ax.set_yscale("log")
    log_axis(ax.yaxis)
    ax.set_xticks(speeds)
    ax.set_xlabel("reference speed (x nominal)", fontsize=9, color=INK2)
    ax.set_ylabel("position RMSE, L2 (mm, log)", fontsize=9, color=INK2)
    ax.set_title(f"{task}, {mode} interface, held-out plants  (x at top = failed)", fontsize=10.5,
                 color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    path = out / f"speed_{mode}{sfx}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def robustness_plot(mode, task, sfx, data, order, speed, out):
    import matplotlib.pyplot as plt
    ood = next((k[0] for k in data if k[0] != HELDOUT), None)
    if ood is None:
        return None
    ctrls = proper(order, task)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(ctrls) + 1.4))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    y = np.arange(len(ctrls))[::-1]
    for yi, c in zip(y, ctrls):
        a = median_or_fail(data.get((HELDOUT, c, speed)))
        b = median_or_fail(data.get((ood, c, speed)))
        col = FAMILY[family(c)]
        if np.isfinite(a) and np.isfinite(b):
            ax.plot([a, b], [yi, yi], color=GRID, lw=3, zorder=1)
        if np.isfinite(a):
            ax.plot(a, yi, "o", color=col, ms=8, zorder=2, mec=SURFACE, mew=2)
        if np.isfinite(b):
            ax.plot(b, yi, "D", color=col, ms=7, zorder=2, mec=SURFACE, mew=2)
            ax.text(b * 1.15, yi, f"{b:.2f}", va="center", fontsize=8, color=INK)
        else:
            ax.text(a * 1.15 if np.isfinite(a) else 0.1, yi, "FAIL with +2 kg", va="center",
                    fontsize=8, color=INK2, fontweight="bold")
    ax.set_xscale("log")
    log_axis(ax.xaxis)
    ax.set_yticks(y, ctrls, fontsize=9, color=INK)
    ax.set_xlabel("position RMSE, L2 (mm, log)", fontsize=9, color=INK2)
    ax.plot([], [], "o", color=INK2, label="held-out plants")
    ax.plot([], [], "D", color=INK2, label="unmodeled +2 kg payload")
    ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(f"{task}, {mode} interface, speed {speed:g}x: robustness", fontsize=10.5, color=INK, loc="left",
                 pad=22)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.6)   # room for the value labels
    fig.tight_layout()
    path = out / f"robustness_{mode}{sfx}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def _setup_label(cfg: dict, folder: str) -> str:
    """One line per training setup: algorithm variant, reward, interface, budget."""
    kind = "PPO residual" if cfg.get("residual_base") else "PPO"
    label = f"{kind}, {cfg.get('reward_mode', 'shaped')} reward"
    if cfg.get("policy_interface", "v1") == "t1":
        label += ", torque interface"
    elif cfg.get("policy_interface", "v1") == "t2":
        label += ", torque, PD-target actions"
    elif cfg.get("policy_interface", "v1") != "v1":
        label += f", {cfg['policy_interface']}"
    steps = cfg.get("requested_transitions")
    if steps:
        label += f", {steps / 1e6:g}M"
    return label


def ppo_learning(tables_velocity, out):
    """Median over the complete seeds of each training setup (runs stopped before half their budget,
    e.g. by a crash, are left out) of the validation error, per task."""
    import matplotlib.pyplot as plt
    groups = defaultdict(list)
    for path in sorted(RESULTS.rglob("ppo_seed*_validation.csv")):
        if "_checkpoints" in path.parts or not path.stat().st_size:
            continue
        seed = path.name.split("_")[1].replace("seed", "")
        cfg_path = path.with_name(f"ppo_seed{seed}_checkpoint.json")
        cfg = json.loads(cfg_path.read_text()).get("config", {}) if cfg_path.exists() else {}
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        x = np.array([float(r["transitions"]) for r in rows]) / 1e6
        if cfg.get("requested_transitions") and x[-1] * 1e6 < 0.5 * float(cfg["requested_transitions"]):
            continue
        yv = np.array([float(r["ee_rmse_mm"]) for r in rows])
        fails = np.array([int(float(r["failures"])) for r in rows])
        viol = np.array([int(float(r.get("speed_constraint_count") or 0)) + int(float(r.get("acceleration_constraint_count") or 0))
                         for r in rows])
        task = cfg.get("task", "figure8") + (", pose cost" if cfg.get("cost") == "pose" else "")
        groups[(task, _setup_label(cfg, path.parent.name))].append((x, yv, fails, viol))
    if not groups:
        return None
    runs = defaultdict(list)
    for (task, label), seeds in sorted(groups.items()):
        n = min(len(s[0]) for s in seeds)
        x = seeds[0][0][:n]
        yv = np.median(np.array([s[1][:n] for s in seeds]), axis=0)
        fails = np.max(np.array([s[2][:n] for s in seeds]), axis=0)
        viol = np.median(np.array([s[3][:n] for s in seeds]), axis=0)
        runs[task].append((f"{label} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})", x, yv, fails, viol))
    tasks = list(runs)
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.0 * len(tasks), 4.0), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, task in zip(axes[0], tasks):
        style(ax)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        if len(runs[task]) > len(SERIES):  # noqa: SIM102
            print(f"warning: {task}: {len(runs[task])} PPO setups, only the first {len(SERIES)} are drawn")
        used = []
        for label, x, yv, fails, viol in runs[task][:len(SERIES)]:
            # same colour as the controller's row in the other figures; a second setup of the same
            # kind (e.g. 10M steps next to 3M) takes the next free palette colour
            want = color_of("PPO residual" if label.startswith("PPO residual") else
                            "PPO (tracking reward)" if "tracking reward" in label else "PPO")
            col = want if want not in used else next(c for c in SERIES if c not in used)
            used.append(col)
            ax.plot(x, yv, color=col, lw=1.8, label=label)
            if (fails > 0).any():
                ax.plot(x[fails > 0], yv[fails > 0], "x", color=col, ms=5)
            if (viol > 0).any():
                ax.plot(x[viol > 0], yv[viol > 0], "o", color=col, ms=4.5, mfc="none")
        key = {"figure8": "figure8", "wrist": "wrist", "wrist, pose cost": "wrist, pose cost"}.get(task)
        if key in tables_velocity:
            data, order = tables_velocity[key]
            speeds_h = sorted({k[2] for k in data if k[0] == HELDOUT})
            best = []
            for c in order:
                if family(c) == "RL":
                    continue
                vals = [median_or_fail(data.get((HELDOUT, c, s))) for s in speeds_h]
                if all(np.isfinite(v) for v in vals):    # a controller that FAILs at any speed is not "best"
                    best.append(float(np.mean(vals)))
            if best:
                ax.axhline(min(best), color=INK2, lw=1.2, ls="--")
                ax.text(0.02, min(best) * 1.12, "best classical (held-out, mean over speeds)",
                        transform=ax.get_yaxis_transform(), fontsize=8, color=INK2)
        ax.set_yscale("log")
        log_axis(ax.yaxis)
        ax.set_xlabel("training transitions (millions)", fontsize=9, color=INK2)
        ax.set_ylabel("validation position RMSE, L2 (mm, log)", fontsize=9, color=INK2)
        ax.set_title(f"PPO training: {task}\nmedian over seeds; x = failures, o = limit violations",
                     fontsize=10, color=INK, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    path = out / "ppo_learning.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def summary(mode, tables, out):
    lines = [f"# {mode} interface: position RMSE, L2 (mm), median over tuning seeds", ""]
    for task, (data, order) in tables.items():
        for scen in sorted({k[0] for k in data}, key=lambda s: s != HELDOUT):
            speeds = sorted({k[2] for k in data if k[0] == scen})
            lines += [f"## {task}: {scen}", "", "| controller | " + " | ".join(f"{s:g}x" for s in speeds) + " |",
                      "|---|" + "---:|" * len(speeds)]
            for c in order:
                vals = [median_or_fail(data.get((scen, c, s))) for s in speeds]
                lines.append(f"| {c} | " + " | ".join("FAIL" if not np.isfinite(v) else f"{v:.2f}" for v in vals) + " |")
            lines.append("")
    path = out / f"summary_{mode}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--speed", type=float, default=1.0, help="speed for the headline figure")
    ap.add_argument("--robust-speed", type=float, default=0.75, help="speed for the robustness figure")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    made = []
    velocity_tables = {}
    for mode in ("velocity", "torque"):
        tables = {}
        for task, sfx in TASK_FILES:
            path = RESULTS / f"metrics_{mode}{sfx}.csv"
            if path.exists():
                extras = extra_files(mode, sfx)
                tables[task] = load_metrics(path, extras)
        if not tables:
            continue
        if mode == "velocity":
            velocity_tables = tables
        made.append(headline(mode, tables, args.speed, out))
        for task, sfx in TASK_FILES:
            if task in tables:
                data, order = tables[task]
                made.append(speed_plot(mode, task, sfx, data, order, out))
                made.append(robustness_plot(mode, task, sfx, data, order, args.robust_speed, out))
        made.append(summary(mode, tables, out))
    made.append(ppo_learning(velocity_tables, out))
    for p in made:
        if p is not None:
            print("saved", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

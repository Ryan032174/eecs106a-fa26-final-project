"""One rollout per controller, drawn: the tool path against the reference, and the L2 error over time.

For slides: shows WHAT the numbers in the tables mean. Same simulation as view.py / record.py
(frozen gains, measured sensor noise, nominal plant, one noise seed). The path panel magnifies
each controller's deviation from the reference (--magnify, default 10x, as in the clips) so sub-millimetre
errors are visible; the error panel shows the true L2 position error.

    python scripts/make_rollout_figure.py                                     # classical only
    python scripts/make_rollout_figure.py --ppo-dir results/ppo_tracking_figure8 --sac-dir sac/models/tracking
    python scripts/make_rollout_figure.py --task wrist --cost pose --ppo-dir results/ppo_tracking_wrist_pose

Output: results/figures/rollout_<task>[_pose]_<speed>x.png
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from view import make_controller, simulate  # noqa: E402


def _mf():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plane_coords(ref):
    """2-D coordinates of points in the reference path's best-fit plane (PCA), metres."""
    c = ref.mean(axis=0)
    _, _, vt = np.linalg.svd(ref - c, full_matrices=False)
    return c, vt[:2]


def pick_seed(name, args):
    """Tuning seed for a classical controller: as given, or the one with the median held-out 1.0x RMSE."""
    if args.tuning_seed != "median":
        return int(args.tuning_seed)
    import csv
    sfx = ("" if args.task == "figure8" else "_" + args.task) + ("" if args.cost == "position" else "_" + args.cost)
    path = ROOT / "results" / f"metrics_velocity{sfx}.csv"
    per = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if (row["controller"] == name and float(row["speed"]) == args.speed
                        and row["scenario"].startswith("held-out")
                        and str(row.get("failed")) not in ("True", "true", "1")):
                    per.setdefault(int(row["tuning_seed"]), []).append(float(row["ee_rmse_mm"]))
    if not per:
        return 0
    ranked = sorted(per, key=lambda s: np.mean(per[s]))
    seed = ranked[len(ranked) // 2]
    print(f"{name}: tuning seed {seed} (median held-out RMSE at {args.speed:g}x)")
    return seed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="figure8")
    ap.add_argument("--cost", default="position", choices=("position", "pose"))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--controllers", nargs="+", default=["MPC (feasible ref)", "PID+g (feasible ref)"])
    ap.add_argument("--ppo-dir", default=None, help="add 'PPO (tracking reward)' from this folder (seed 0)")
    ap.add_argument("--sac-dir", default=None, help="add 'SAC (tracking reward)' from this folder (seed 0)")
    ap.add_argument("--magnify", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0, help="noise seed of the rollout")
    ap.add_argument("--tuning-seed", default="median",
                    help="classical gains seed: 0, 1, 2 or 'median' (the seed whose held-out 1.0x RMSE is the "
                         "median, so the picture matches the tables)")
    ap.add_argument("--ppo-label", default="PPO (tracking reward)")
    ap.add_argument("--sac-label", default="SAC (tracking reward)")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mf = _mf()

    runs = []
    for name in args.controllers:
        runs.append((name, make_controller(name, args.task, args.cost, pick_seed(name, args), 0)))
    if args.ppo_dir:
        runs.append((args.ppo_label, make_controller("PPO", args.task, args.cost, 0, 0, ppo_dir=args.ppo_dir)))
    if args.sac_dir:
        from sac.controller import load_sac
        runs.append((args.sac_label, load_sac(args.sac_dir, 0, task=args.task, cost=args.cost)))

    results = []
    for name, ctrl in runs:
        _, r = simulate(ctrl, args.task, args.speed, 0.0, seed=args.seed)
        err_mm = 1000 * np.linalg.norm(r.tcp - r.tcp_ref, axis=1)
        failed = bool(getattr(r, "failed", False))
        results.append((name, r, err_mm, failed))
        print(f"{name}: L2 RMSE {np.sqrt(np.mean(err_mm ** 2)):.2f} mm over {r.t[-1]:.1f} s")

    ref = results[0][1].tcp_ref
    c, axes = plane_coords(ref)
    to2 = lambda p: (p - c) @ axes.T * 1000.0   # mm in the path's plane

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor(mf.SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(mf.SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    r2 = to2(ref)
    ax1.plot(r2[:, 0], r2[:, 1], color=mf.INK2, lw=3.5, alpha=0.35, label="reference")
    for name, r, err, failed in results:
        shown = r.tcp_ref + args.magnify * (r.tcp - r.tcp_ref)
        p2 = to2(shown)
        ax1.plot(p2[:, 0], p2[:, 1], color=mf.color_of(name), lw=1.6,
                 ls="--" if mf.family(name) == "RL" else "-", label=name)
    ax1.set_aspect("equal")
    ax1.set_xlabel("mm, in the path's plane", color=mf.INK2)
    ax1.set_title(f"tool path vs reference (deviation x{args.magnify:g})", fontsize=13, color=mf.INK, loc="left")
    ax1.legend(frameon=False, fontsize=10, loc="best")

    for name, r, err, failed in results:
        rmse = np.sqrt(np.mean(err ** 2))
        ax2.plot(r.t, err, color=mf.color_of(name), lw=1.4, ls="--" if mf.family(name) == "RL" else "-",
                 label=f"{name}: RMSE {rmse:.2f} mm" + (" (stopped early)" if failed else ""))
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=0.02)                     # the first samples start at zero error
    mf.log_axis(ax2.yaxis)
    ax2.set_xlabel("time (s)", color=mf.INK2)
    ax2.set_ylabel("tool position error, L2 (mm, log)", color=mf.INK2)
    ax2.set_title("error over time (true scale)", fontsize=13, color=mf.INK, loc="left")
    ax2.grid(True, which="major", color="#e6e4df", lw=0.8)
    ax2.legend(frameon=False, fontsize=10, loc="lower center", ncol=2)
    label = args.task + (", pose cost" if args.cost == "pose" else "")
    fig.suptitle(f"{label}, velocity interface, speed {args.speed:g}x, nominal plant, one rollout",
                 x=0.01, ha="left", fontsize=14, color=mf.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    sfx = "_pose" if args.cost == "pose" else ""
    out = ROOT / "results" / "figures" / f"rollout_{args.task}{sfx}_{args.speed:g}x.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=mf.SURFACE)
    print("saved", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

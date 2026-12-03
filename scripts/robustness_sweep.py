"""Evaluation-only robustness sweep: how every frozen controller reacts when ONE property of the robot or the loop
moves away from what it was tuned / trained for. Evaluation only: no retuning, no retraining.

Factors (velocity interface, the one used on hardware), each varied alone around nominal:
  servo time constant  x {0.5, 0.75, 1, 1.5, 2}  (plant's velocity-servo bandwidth / x)
  servo delay          {0, 4, 8, 12} ms           (nominal 4 ms)
  link mass & inertia  x {0.8, 0.9, 1, 1.1, 1.2}  (model error on every link)
  unmodeled payload    {0, 1, 2, 3} kg            (training range 0-1.5 kg)
  joint-sensor noise   x {1, 10, 30, 100}         (x the noise measured on the lab arm)
  control rate         x {0.25, 0.5, 1}           (x each classical controller's tuned rate;
                                                   RL policies run at their trained rate only)
Controllers see only their nominal model, exactly as in the benchmark; the plants are the first
--plants held-out plants of evaluate_velocity.py (seed 9999) with the factor applied.

    python scripts/robustness_sweep.py --workers 2
writes results/robustness/sweep_velocity_figure8.csv (appended row by row: an interrupted sweep
resumes where it stopped), results/figures/robustness_sweep.png and
results/figures/robustness_sweep.md. L2 position RMSE in mm; FAIL = benchmark failure rule.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import inspect
import json
import multiprocessing as mp
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ur7e_bench.env import MEASURED_JOINT_NOISE_STD, UREnv  # noqa: E402
from ur7e_bench.metrics import ppo_episode_cost, tracking_metrics  # noqa: E402
from ur7e_bench.randomization import sample_plant  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

HELDOUT_SEED = 9999           # evaluate_velocity.HELDOUT_SEED
FACTORS = [
    ("servo_tau", "servo time constant (x nominal)", [0.5, 0.75, 1.0, 1.5, 2.0], 1.0),
    ("servo_delay", "servo delay (ms)", [0, 4, 8, 12], 4),
    ("link_mass", "link mass and inertia (x nominal)", [0.8, 0.9, 1.0, 1.1, 1.2], 1.0),
    ("payload", "unmodeled payload (kg)", [0.0, 1.0, 2.0, 3.0], None),
    ("noise", "joint-sensor noise (x measured)", [1, 10, 30, 100], 1),
    ("rate", "control rate (x tuned rate)", [0.25, 0.5, 1.0], 1.0),
]
CLASSICAL = ["VelPID+FF (feasible ref)", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)",
             "MPC (feasible ref)", "NMPC"]
# Later classical tunings kept in their own gains file: (gains file, controller in it, name shown).
# Same tuner, protocol and held-out plants as the frozen file (results/v2 = Mihir's refined PID+ModelFF).
EXTRA_CLASSICAL = [("results/v2/tuned_gains_velocity_dr.json", "PID+ModelFF (feasible ref)",
                    "PID+ModelFF refined (feasible ref)")]
FIELDS = ["factor", "level", "controller", "seed", "plant_index", "failed", "failure_reason",
          "ee_rmse_mm", "ori_rms_deg", "ppo_episode_cost", "rate_hz"]


def find_residual_dir(task, cost):
    """Folder with the most residual-RL seeds trained for task/cost (PPO residual)."""
    best = (0, None)
    for d in {p.parent for p in (ROOT / "results").rglob("ppo_seed*_checkpoint.json")}:
        if "_checkpoints" in d.parts:
            continue
        seeds = []
        for f in d.glob("ppo_seed*_checkpoint.json"):
            cfg = json.loads(f.read_text()).get("config", {})
            if (cfg.get("residual_base") and cfg.get("task") == task and cfg.get("cost", "position") == cost
                    and (d / f.name.replace("_checkpoint.json", ".zip")).exists()):
                seeds.append(int(f.name.split("_")[1].replace("seed", "")))
        if len(seeds) > best[0]:
            best = (len(seeds), (d, sorted(seeds)))
    return best[1]


def plant_for(factor, level, base):
    if factor == "servo_tau":
        return dataclasses.replace(base, servo_bandwidth_scale=1.0 / level)
    if factor == "servo_delay":
        return dataclasses.replace(base, servo_delay_steps=int(round(level / 2)))
    if factor == "link_mass":
        return dataclasses.replace(base, link_mass_scale=level)
    if factor == "payload":
        return dataclasses.replace(base, extra_payload_kg=level)
    return base


_CACHE = {}


def factory_name(name):
    """Controller name the factory knows (shown names of EXTRA_CLASSICAL rows carry a tag)."""
    for _, src, shown in EXTRA_CLASSICAL:
        if name == shown:
            return src
    return name


def _controller(spec, factor, level):
    """Fresh controller for one episode; learned policies are loaded once per worker."""
    kind, name, seed, extra = spec
    if kind == "classical":
        from ur7e_bench.controllers.factory import CLASSES, FEASIBLE, make_controller
        params = dict(extra)
        name = factory_name(name)
        if factor == "rate":
            base = name.replace(FEASIBLE, "")
            sig = inspect.signature(CLASSES[base]).parameters.get("rate_hz")
            tuned = float(params.get("rate_hz", sig.default if sig is not None else 50.0))
            params["rate_hz"] = tuned * level
        return make_controller(name, params, mode="velocity")
    key = (kind, seed, extra)
    if key not in _CACHE:
        if kind == "sac":
            from sac.controller import load_sac
            _CACHE[key] = load_sac(extra, seed, task="figure8", cost="position")
        else:
            from ur7e_bench.controllers.learned import load_ppo
            _CACHE[key] = load_ppo(seed, extra, name=name, expected_task="figure8", expected_cost="position")
    ctrl = _CACHE[key]
    if getattr(ctrl, "output", "velocity") != "velocity":
        raise SystemExit(f"{name} seed {seed} is a {ctrl.output}-interface policy; the sweep is velocity-only")
    return ctrl


def run_job(job):
    spec, factor, level, plant_index, plant, speed, weight = job
    kind, name, seed, _ = spec
    ctrl = _controller(spec, factor, level)
    noise = MEASURED_JOINT_NOISE_STD * (level if factor == "noise" else 1.0)
    env = UREnv(plant=plant_for(factor, level, plant), mode="velocity", sensor_noise_std=noise, seed=plant_index)
    r = env.run(ctrl, TASKS["figure8"](speed=speed))
    m = tracking_metrics(r)
    return dict(factor=factor, level=level, controller=name, seed=seed, plant_index=plant_index,
                failed=bool(r.failed), failure_reason=r.failure_reason or "",
                ee_rmse_mm=m["ee_rmse_mm"], ori_rms_deg=m["ori_rms_deg"],
                ppo_episode_cost=ppo_episode_cost(r, weight), rate_hz=r.rate_hz)


def plot(rows, out_png, out_md, speed=1.0):
    seen, uniq = set(), []
    for r in rows:                     # identical repeated rows (an earlier double-counted residual) count once
        key = (r["controller"], r["factor"], r["level"], r["seed"], r["plant_index"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    rows = uniq
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ctrls = list(dict.fromkeys(r["controller"] for r in rows))
    for _, src, shown in EXTRA_CLASSICAL:      # show each extra row next to its source controller
        if shown in ctrls and src in ctrls:
            ctrls.remove(shown)
            ctrls.insert(ctrls.index(src) + 1, shown)
    table = {}
    for c in ctrls:
        for f, _, levels, _ in FACTORS:
            for lv in levels:
                per_seed = {}
                for r in rows:
                    if r["controller"] == c and r["factor"] == f and float(r["level"]) == float(lv):
                        v = np.nan if str(r["failed"]) in ("True", "true", "1") else float(r["ee_rmse_mm"])
                        per_seed.setdefault(r["seed"], []).append(v)
                if per_seed:   # mean over plants (NaN if any failed), median over seeds (FAIL if any failed)
                    seeds = np.array([np.mean(v) for v in per_seed.values()])
                    table[(c, f, lv)] = np.nan if np.isnan(seeds).any() else float(np.median(seeds))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.patch.set_facecolor(mf.SURFACE)
    for ax, (f, label, levels, nominal) in zip(axes.flat, FACTORS):
        mf.style(ax)
        ax.grid(True, axis="y", color=mf.GRID, linewidth=0.8)
        top = max([v for v in table.values() if np.isfinite(v)] + [1.0]) * 1.6
        for c in ctrls:
            xs = [lv for lv in levels if (c, f, lv) in table]
            if not xs:
                continue
            ys = [table[(c, f, lv)] for lv in xs]
            col = mf.color_of(c)
            ls = "--" if mf.family(c) == "RL" else (":" if "refined" in c else "-")
            ax.plot(xs, ys, ls, color=col, lw=1.8, marker="s" if "refined" in c else "o", ms=4, label=c)
            fails = [x for x, y in zip(xs, ys) if not np.isfinite(y)]
            if fails:
                ax.plot(fails, [top] * len(fails), "x", color=col, ms=8, mew=2)
        if nominal is not None:
            ax.axvline(nominal, color=mf.INK2, lw=0.8, ls=":")
        ax.set_yscale("log")
        mf.log_axis(ax.yaxis)
        if f == "noise":
            ax.set_xscale("log")
            ax.set_xticks(levels)
            ax.set_xticklabels([f"{lv:g}" for lv in levels])
        ax.set_xlabel(label, fontsize=9, color=mf.INK2)
        ax.set_ylabel("position RMSE, L2 (mm, log)", fontsize=9, color=mf.INK2)
    h, lab = [], []
    for ax in axes.flat:               # every panel: a --factors subset may leave the first one empty
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=min(4, len(lab)),
               frameon=False, fontsize=9)
    fig.suptitle(f"Robustness sweep, figure-8 at {speed:g}x, velocity interface (no retuning / retraining; "
                 "x at top = FAIL; dotted = nominal; dashed lines = RL)", y=0.995, fontsize=11, color=mf.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_png, dpi=200, facecolor=mf.SURFACE)
    plt.close(fig)
    lines = ["# Robustness sweep (figure-8, 1x, velocity interface)", "",
             "L2 position RMSE in mm: median over seeds of the mean over plants; FAIL if any episode failed.", ""]
    for f, label, levels, _ in FACTORS:
        lines += [f"## {label}", "", "| Controller | " + " | ".join(f"{lv:g}" for lv in levels) + " |",
                  "|---|" + "---|" * len(levels)]
        for c in ctrls:
            cells = []
            for lv in levels:
                v = table.get((c, f, lv))
                cells.append("" if v is None else ("FAIL" if not np.isfinite(v) else f"{v:.2f}"))
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--plants", type=int, default=3, help="first N held-out plants")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ppo-dir", type=pathlib.Path, default=ROOT / "results/ppo_tracking_figure8")
    ap.add_argument("--sac-dir", type=pathlib.Path, default=ROOT / "sac/models/tracking")
    ap.add_argument("--residual-dir", type=pathlib.Path, help="default: the results folder with the most residual seeds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--factors", nargs="+", default=[f[0] for f in FACTORS])
    ap.add_argument("--controllers", nargs="+", help="subset of controller names (default: all available)")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results/robustness/sweep_velocity_figure8.csv")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    default_out = ROOT / "results/robustness/sweep_velocity_figure8.csv"
    if args.speed != 1.0 and args.out.resolve() == default_out.resolve():
        raise SystemExit("--speed other than 1.0: pass --out too (the CSV has no speed column, so rows at "
                         "different speeds must not share a file)")

    tuned = json.loads((ROOT / "results/tuned_gains_velocity_dr.json").read_text())
    weight = tuned["constraint_penalty_weight"]
    specs = []
    for name in CLASSICAL:
        for run in tuned["controllers"].get(name, []):
            if run["seed"] in args.seeds:
                specs.append(("classical", name, run["seed"], tuple(sorted(run["best_params"].items()))))
    for path, src, shown in EXTRA_CLASSICAL:
        if (ROOT / path).exists():
            for run in json.loads((ROOT / path).read_text())["controllers"].get(src, []):
                if run["seed"] in args.seeds:
                    specs.append(("classical", shown, run["seed"], tuple(sorted(run["best_params"].items()))))
    for sd in args.seeds:
        if (args.ppo_dir / f"ppo_seed{sd}.zip").exists():
            specs.append(("ppo", "PPO (tracking reward)", sd, str(args.ppo_dir)))
        if (args.sac_dir / f"figure8_position_seed{sd}").exists():
            specs.append(("sac", "SAC (tracking reward)", sd, str(args.sac_dir)))
    res = (args.residual_dir, args.seeds) if args.residual_dir else find_residual_dir("figure8", "position")
    if res:
        for sd in res[1]:
            if sd in args.seeds and (pathlib.Path(res[0]) / f"ppo_seed{sd}.zip").exists():
                specs.append(("residual", "PPO residual", sd, str(res[0])))
    if args.controllers:
        specs = [s for s in specs if s[1] in args.controllers]
    specs = list(dict.fromkeys(specs))   # the residual folder can be found twice
    print("controllers:", sorted({(s[1], s[2]) for s in specs}), flush=True)

    rng = np.random.default_rng(HELDOUT_SEED)
    plants = [sample_plant(rng) for _ in range(args.plants)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        with open(args.out, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["factor"], float(r["level"]), r["controller"], int(r["seed"]), int(r["plant_index"])))
    jobs = []
    for f, _, levels, _ in FACTORS:
        if f not in args.factors:
            continue
        for lv in levels:
            for spec in specs:
                if f == "rate" and spec[0] != "classical" and lv != 1.0:
                    continue        # learned policies run at their trained decision rate only
                for i, p in enumerate(plants):
                    if (f, float(lv), spec[1], spec[2], i) not in done:
                        jobs.append(((spec[0], spec[1], spec[2], dict(spec[3]) if spec[0] == "classical" else spec[3]),
                                     f, lv, i, p, args.speed, weight))
    print(f"{len(done)} episodes already done, {len(jobs)} to run with {args.workers} workers", flush=True)
    if jobs and not args.plot_only:
        new = not args.out.exists()
        with open(args.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers, maxtasksperchild=50) as pool:
                for k, row in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
                    w.writerow(row)
                    fh.flush()
                    if k % 25 == 0 or k == len(jobs):
                        print(f"  {k}/{len(jobs)}", flush=True)
    with open(args.out, newline="") as f:
        rows = list(csv.DictReader(f))
    # Committed figures only from the committed CSV; any other --out keeps its figures next to it.
    fig_dir = ROOT / "results/figures" if args.out.resolve() == default_out.resolve() else args.out.parent
    plot(rows, fig_dir / "robustness_sweep.png", fig_dir / "robustness_sweep.md", speed=args.speed)
    print("saved", fig_dir / "robustness_sweep.png", "and", fig_dir / "robustness_sweep.md", flush=True)


if __name__ == "__main__":
    main()

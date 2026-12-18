"""Evaluate controllers tuned on randomized plants (velocity interface, or torque with --mode torque).

Reads results/tuned_gains_<mode>_dr[_<task>][_pose].json (from
`python scripts/tune.py --mode <mode> --dr 6 [--task wrist] [--cost pose]`) and evaluates every tuning seed:

* held-out randomized plants: HELDOUT_PLANTS plants drawn from the training
  distribution with a seed never used for tuning, at every sweep speed;
* out-of-distribution: unmodeled +2 kg payload (outside the training range).

Rows are labelled with interface and decision rate. A trained RL policy can be
added later through controllers.learned.PolicyController.

Usage:   python scripts/evaluate_velocity.py [--mode velocity|torque] [--task figure8|wrist]
                                             [--cost position|pose] [--ppo SEED ...]
         --ppo adds trained PPO policies (results/ppo_seed{SEED}.zip + _vecnorm.pkl), one per
         training seed, evaluated exactly like the tuned controllers. The RL env currently
         trains on figure8 with the position cost only, so --ppo is limited to that pair.
Outputs: results/metrics_<mode>[_<task>][_pose].csv, results/rmse_vs_speed_<mode>[_<task>][_pose].png
         (no task suffix for figure8). Torque mode: an episode the robot would protective-stop
         (joint over its speed limit) is not given an RMSE; the plot marks it with an x at the
         top of the axis and the CSV records failure_reason. Top row: position L2 RMSE; bottom row: orientation
         RMS angle error. Shaded speeds: the joint reference exceeds the speed limit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ur7e_bench.controllers.factory import make_controller  # noqa: E402
from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD  # noqa: E402
from ur7e_bench.metrics import COST_PROTOCOL, episode_cost, ppo_episode_cost, tracking_metrics  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.randomization import OOD_PAYLOAD_KG, sample_plant  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

SPEEDS = (0.25, 0.5, 0.75, 1.0)
HELDOUT_PLANTS = 4
HELDOUT_SEED = 9999          # never used by tune.py (it uses 1000 + tuning seed)
SENSOR_NOISE = MEASURED_JOINT_NOISE_STD   # measured on the lab arm (env.py)

BASE_COLORS = {"MPC": "#2a78d6", "VelPID+FF": "#eb6834", "PID+FF": "#eb6834", "NMPC": "#1baf7a",
               "CTC": "#eda100", "PPO": "#8a4fd6", "PID+g": "#c2338a", "PID+ModelFF": "#0f9fb0",
               "PPO residual": "#e87ba4", "SAC": "#a35c27", "SAC experimental": "#a35c27"}


def color(name):
    return BASE_COLORS[name.replace(" (feasible ref)", "")]


INTERFACE = {"velocity": "velocity interface (PolyScope 5.22)",
             "torque": "torque interface (direct_torque, PolyScope >= 5.23; simulation only)"}
# feasible-reference variants share their base controller's colour, drawn dashed with hollow markers
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("velocity", "torque"), default="velocity")
    ap.add_argument("--task", choices=sorted(TASKS), default="figure8")
    ap.add_argument("--cost", choices=("position", "pose"), default="position",
                    help="which tuning to evaluate (see tune.py --cost)")
    ap.add_argument("--gains", type=pathlib.Path,
                    help="evaluate this gains file instead of the default; outputs get its name suffix")
    ap.add_argument("--ppo", type=int, nargs="+", default=[], metavar="SEED",
                    help="also evaluate results/ppo_seed{SEED}.zip (one entry per training seed)")
    ap.add_argument("--residual", type=int, nargs="+", metavar="SEED",
                    help="also evaluate residual-RL policies (train_ppo --residual-base) as 'PPO residual'")
    ap.add_argument("--residual-dir", type=pathlib.Path, help="folder with the residual policies' ppo_seed<N>.zip")
    ap.add_argument("--ppo-dir", type=pathlib.Path, default=ROOT / "results",
                    help="folder holding ppo_seed{SEED}.zip, _vecnorm.pkl and _checkpoint.json")
    ap.add_argument("--sac", type=int, nargs="+", default=[], metavar="SEED",
                    help="also score SAC checkpoints on the same plants and objective")
    ap.add_argument("--sac-dir", type=pathlib.Path, default=ROOT / "sac/models/frozen")
    ap.add_argument("--sac-experimental", action="store_true",
                    help="diagnostic scoring only: allow pre-integration tracking-v3 checkpoints")
    ap.add_argument("--only", nargs="*", metavar="NAME",
                    help="classical controllers to evaluate (default: all in the gains file); --only with no "
                         "names evaluates only the --ppo/--residual/--sac policies (needs --out-dir)")
    ap.add_argument("--plants", type=int, default=HELDOUT_PLANTS,
                    help=f"held-out plants (default {HELDOUT_PLANTS}, the frozen tables; the first {HELDOUT_PLANTS} "
                         "of a larger draw are the same plants). More plants need --out-dir")
    ap.add_argument("--noise-seed-offset", type=int, default=0,
                    help="sensor-noise seed of plant i = offset + i. 0 (frozen results) reuses the noise draws "
                         "of tuning conditions 0-3; a large offset (e.g. 100000) gives independent noise")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None,
                    help="output folder (default results/, the frozen benchmark filenames; required with --gains)")
    args = ap.parse_args()
    args.out_dir = args.out_dir or ROOT / "results"
    if args.out_dir.resolve() == (ROOT / "results").resolve():
        # results/ holds the frozen tables: whether --out-dir results was given or defaulted, a run
        # that changes what is evaluated or how must write somewhere else
        changed = [flag for flag, on in (
            ("--only (a partial table must not replace the frozen one)", args.only is not None),
            ("--gains (only this file's controllers would be written)", args.gains is not None),
            (f"--plants {args.plants} (the frozen tables use {HELDOUT_PLANTS} plants)", args.plants != HELDOUT_PLANTS),
            (f"--noise-seed-offset {args.noise_seed_offset} (the frozen tables use offset 0)",
             args.noise_seed_offset != 0)) if on]
        if changed:
            raise SystemExit("refusing to write into results/ (the frozen benchmark tables) with "
                             + "; ".join(changed) + ": pass --out-dir <another folder>")

    def rel(p):
        """Paths in the evaluation record, relative to the repo (no usernames in committed files)."""
        p = pathlib.Path(p).resolve()
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            return p.name

    if args.sac and args.mode != "velocity":
        raise SystemExit("--sac: SAC acts on the velocity interface")
    if args.sac_experimental and not args.sac:
        raise SystemExit("--sac-experimental requires --sac")
    sfx = ("" if args.task == "figure8" else "_" + args.task) + ("" if args.cost == "position" else "_" + args.cost)
    gains_path = ROOT / "results" / f"tuned_gains_{args.mode}_dr{sfx}.json"
    if args.gains:
        gains_path = args.gains
        sfx = gains_path.stem.replace(f"tuned_gains_{args.mode}_dr", "") or sfx
    tuned = json.loads(gains_path.read_text())
    if (tuned.get("task", "figure8"), tuned.get("cost", "position")) != (args.task, args.cost):
        raise SystemExit(f"gains file was tuned on {tuned.get('task', 'figure8')}/{tuned.get('cost', 'position')}, "
                         f"not {args.task}/{args.cost}")
    if tuned.get("cost_protocol") != COST_PROTOCOL:
        raise SystemExit(f"{gains_path.name} was tuned before the shared cost protocol {COST_PROTOCOL}: re-tune")
    weight = tuned["constraint_penalty_weight"]
    lever = 0.1 if args.cost == "pose" else 0.0
    if args.only is not None:
        unknown = set(args.only) - set(tuned["controllers"])
        if unknown:
            raise SystemExit(f"--only: {sorted(unknown)} not in {gains_path.name}")
        tuned["controllers"] = {k: v for k, v in tuned["controllers"].items() if k in args.only}
    policies = {}
    if args.ppo:
        from ur7e_bench.controllers.learned import load_ppo
        policies = {sd: load_ppo(sd, args.ppo_dir, expected_task=args.task, expected_cost=args.cost)
                    for sd in args.ppo}
        for sd, pol in policies.items():
            if pol.output != args.mode:
                raise SystemExit(f"PPO seed {sd} outputs {pol.output} commands; evaluate it with --mode {pol.output}")
            if pol.benchmark_config.get("constraint_penalty_weight", 0.0) != weight:
                raise SystemExit(f"PPO seed {sd} was trained with a different constraint penalty than the "
                                 f"classical tuning ({weight})")
        tuned["controllers"]["PPO"] = [{"seed": sd, "best_params": {}} for sd in args.ppo]
    residuals = {}
    if args.residual:
        if args.mode != "velocity":
            raise SystemExit("--residual: residual RL acts on the velocity interface")
        from ur7e_bench.controllers.learned import load_ppo
        residuals = {sd: load_ppo(sd, args.residual_dir, name="PPO residual", expected_task=args.task,
                                  expected_cost=args.cost) for sd in args.residual}
        for sd, pol in residuals.items():
            if not pol.benchmark_config.get("residual_base"):
                raise SystemExit(f"residual seed {sd} is a plain PPO checkpoint (use --ppo)")
            if pol.benchmark_config.get("constraint_penalty_weight", 0.0) != weight:
                raise SystemExit(f"residual seed {sd} was trained with a different constraint penalty")
        tuned["controllers"]["PPO residual"] = [{"seed": sd, "best_params": {}} for sd in args.residual]

    sacs = {}
    sac_name = "SAC experimental" if args.sac_experimental else "SAC"
    if args.sac:
        from sac.controller import load_sac
        sacs = {sd: load_sac(args.sac_dir, sd, task=args.task, cost=args.cost,
                              allow_experimental=args.sac_experimental) for sd in args.sac}
        for sd, policy in sacs.items():
            if policy.benchmark_config.get("constraint_penalty_weight") != weight:
                raise SystemExit(f"SAC seed {sd} was trained with a different constraint penalty")
        tuned["controllers"][sac_name] = [{"seed": sd, "best_params": {}} for sd in args.sac]

    def make(name, run):
        if name == "PPO":
            return policies[run["seed"]]
        if name == "PPO residual":
            return residuals[run["seed"]]
        if name == sac_name and args.sac:
            return sacs[run["seed"]]
        return make_controller(name, run["best_params"], mode=args.mode)

    rng = np.random.default_rng(HELDOUT_SEED)
    scenarios = {
        "held-out randomized plants": [sample_plant(rng) for _ in range(args.plants)],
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
                        env = UREnv(plant=plant, mode=args.mode, sensor_noise_std=SENSOR_NOISE,
                                    seed=args.noise_seed_offset + i)
                        ctrl = make(name, run)
                        r = env.run(ctrl, refs[s], ori_lever_m=lever)
                        m = tracking_metrics(r)
                        vals.append((np.nan, np.nan) if r.failed else (m["ee_rmse_mm"], m["ori_rms_deg"]))
                        rows.append({"scenario": scen, "controller": name, "tuning_seed": run["seed"],
                                     "plant_index": i, "mode": r.mode, "rate_hz": r.rate_hz, "speed": s,
                                     "episode_cost": episode_cost(r, ori_lever_m=lever),
                                     "ppo_episode_cost": ppo_episode_cost(r, weight, ori_lever_m=lever), **m,
                                     # plant side: % of stream steps with the servo at its acceleration limit
                                     "servo_acc_limit_pct": (100.0 * float(np.mean(r.servo_acc_limited))
                                                             if r.servo_acc_limited is not None and len(r.servo_acc_limited)
                                                             else ""),
                                     # MPC/NMPC: decisions where OSQP failed and the feedforward was sent
                                     "solver_failures": getattr(ctrl, "fail_count", "")})
                    per_seed.append(np.mean(vals, axis=0))   # mean over plants; NaN if any episode failed
                series[(scen, name, s)] = np.array(per_seed)   # (seeds, 2): [mm, deg]
            fmt = lambda a: "FAIL" if np.isnan(a).any() else f"{np.median(a):.2f}"  # noqa: E731
            print(scen, name, "pos mm", [fmt(series[(scen, name, s)][:, 0]) for s in SPEEDS],
                  "ori deg", [fmt(series[(scen, name, s)][:, 1]) for s in SPEEDS], flush=True)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"metrics_{args.mode}{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    failures = {}
    for row in rows:
        if row["failed"]:
            key = (row["controller"], row["failure_reason"])
            failures[key] = failures.get(key, 0) + 1
    print("failed episodes (controller, reason): count =", failures or "none", flush=True)
    meta = dict(mode=args.mode, task=args.task, cost=args.cost, cost_protocol=COST_PROTOCOL,
                constraint_penalty_weight=weight, gains_file=gains_path.name, ppo_dir=rel(args.ppo_dir) if args.ppo else None,
                residual_dir=rel(args.residual_dir) if args.residual and args.residual_dir else None,
                gains_sha256=hashlib.sha256(gains_path.read_bytes()).hexdigest(), ppo_seeds=args.ppo, residual_seeds=args.residual,
                sac_seeds=args.sac, sac_dir=rel(args.sac_dir), sac_experimental=args.sac_experimental,
                sac_checkpoints={str(sd): dict(timesteps=pol.checkpoint_info["timesteps"],
                                               policy_sha256=pol.checkpoint_info["policy_sha256"],
                                               training_git_commit=pol.benchmark_config.get("git_commit"),
                                               benchmark_profile=pol.benchmark_config.get("benchmark_profile"),
                                               experimental_reward=pol.benchmark_config.get("reward_profile"))
                                 for sd, pol in sacs.items()},
                heldout_seed=HELDOUT_SEED, heldout_plants=args.plants, speeds=SPEEDS,
                noise_seed_offset=args.noise_seed_offset,
                sensor_noise_std=SENSOR_NOISE, ood_payload_kg=OOD_PAYLOAD_KG, episodes=len(rows),
                failed_episodes=sum(r["failed"] for r in rows))
    (out / f"evaluation_{args.mode}{sfx}.json").write_text(json.dumps(meta, indent=2))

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
            has_data = False
            for name in tuned["controllers"]:
                v = np.array([series[(scen, name, s)][:, row] for s in SPEEDS])
                stop = np.isnan(v).any(axis=1)             # a seed/plant was protective-stopped
                med = np.where(stop, np.nan, np.median(v, axis=1))
                has_data = has_data or bool(np.any(np.isfinite(med) & (med > 0)))
                c = color(name)
                feas = name.endswith("(feasible ref)")
                ax.plot(SPEEDS, med, "--o" if feas else "-o", color=c, lw=2, ms=8,
                        markerfacecolor=SURFACE if feas else c,
                        markeredgecolor=c if feas else SURFACE, markeredgewidth=2, label=name)
                ok = ~stop
                ax.vlines(np.array(SPEEDS)[ok], v[ok].min(axis=1), v[ok].max(axis=1), color=c, lw=2)
                if stop.any():
                    ax.plot(np.array(SPEEDS)[stop], np.full(stop.sum(), 0.97), "x", color=c, ms=9, mew=2,
                            transform=ax.get_xaxis_transform(), clip_on=False)
            if row == 0:
                ax.set_title(scen, color=INK, fontsize=10.5, loc="left")
            else:
                ax.set_xlabel(f"trajectory speed (x of base {args.task} path)")
            ax.set_ylabel(ylabels[row])
            ax.set_xticks(SPEEDS)
            ax.set_xlim(0.15, 1.1)
            if args.task == "wrist" and has_data:      # log axis needs at least one completed run
                ax.set_yscale("log")
            else:
                ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID, lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=9, handlelength=3.5)
    note = "; shaded = joint reference exceeds the joint speed limit" if over else ""
    if any(r["failed"] for r in rows):
        note += "; x at top = an episode failed (protective stop or shared failure guard)"
    training_label = ("experimental SAC transfer; different training protocol" if args.sac_experimental else
                      "all tuned on the same randomized plants")
    fig.suptitle(f"Task {args.task}, {args.cost} cost, {INTERFACE[args.mode]}, {training_label}"
                 f"\nmarkers = median of {max(len(r) for r in tuned['controllers'].values())} seeds, bars = min-max{note}", fontsize=9,
                 color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"rmse_vs_speed_{args.mode}{sfx}.png", dpi=150, facecolor=SURFACE)
    print(f"saved {out / f'metrics_{args.mode}{sfx}.csv'} and {out / f'rmse_vs_speed_{args.mode}{sfx}.png'}")


if __name__ == "__main__":
    main()

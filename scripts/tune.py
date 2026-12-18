"""Tune controllers with Optuna on the shared episode cost.

Objective: exactly the PPO objective, metrics.ppo_episode_cost - the shared benchmark
cost (stream-cost-v1, times metrics.PPO_REWARD_SCALE), failures charged through the
same finite surrogate, plus the MPC speed/acceleration constraint penalty
(--constraint-penalty, default constraints.DEFAULT_CONSTRAINT_PENALTY, the value PPO
trains with; the team decided Nov 24 that every controller pays it). On the torque
interface there are no velocity-command constraints, so only the failure terms apply.
With --dr N, every
trial is scored on N (plant, speed) conditions drawn from the SAME training
distribution the RL policy trains on (ur7e_bench/randomization.py), seeded per
tuning seed. Several independent tuning seeds give the classical side a
"seed" spread like RL. The budget (trials, environment steps, wall time) is
recorded so it can be reported next to RL training budgets.

Tuning protocol ("as good as possible", the TA's rule): each tuning seed runs until
the best cost stops improving - at least --min-trials, then stop once the best has
improved by less than --tol (relative) over the last --patience trials, capped at
--max-trials. Pass --trials N to use a fixed budget instead. The best-so-far curve of
every seed is saved, so convergence can be checked (scripts/plot_convergence.py).

Velocity-mode search spaces are each method's best practice: per-joint PID gains,
MPC rate (horizon = the shared 0.2 s preview window), and joint-space controllers
also run on a feasible re-planned reference ("... (feasible ref)", see
controllers/factory.py). Ranges are wide; the tuner warns when a best value lands at a
range edge.

Usage:
  python scripts/tune.py                              # torque mode, fixed plant (original baselines)
  python scripts/tune.py --mode velocity --dr 6       # velocity mode, randomized plants (fair protocol)
  python scripts/tune.py --mode velocity --dr 6 --only MPC --seeds 3

Output: results/tuned_gains.json (torque, no DR) or
        results/tuned_gains_<mode>[_dr].json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import optuna

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ur7e_bench.controllers.factory import FEASIBLE, make_controller  # noqa: E402
from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD, VELOCITY_CMD_LIMIT  # noqa: E402
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL, DEFAULT_CONSTRAINT_PENALTY  # noqa: E402
from ur7e_bench.env import MAX_STREAM_COST, UNSAFE_JOINT_ERR  # noqa: E402
from ur7e_bench.metrics import COST_PROTOCOL, episode_cost, ppo_episode_cost  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.randomization import training_conditions  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

FIXED_PLANT_SPEEDS = (0.5, 1.0)   # used without --dr (original torque baselines)
# Joint-angle noise std [rad] (velocity noise is 10x). PLACEHOLDER until measured.
SENSOR_NOISE = MEASURED_JOINT_NOISE_STD   # measured on the lab arm (env.py)

SPACES = {
    "torque": {
        # each returns the parameter dict that factory.make_controller(..., mode="torque") understands
        "PID+FF": lambda tr: _tpid_params(tr),
        "CTC": lambda tr: _ctc_params(tr),
        "MPC": lambda tr: _tmpc_params(tr),
        "NMPC": lambda tr: dict(_tmpc_params(tr), w_r=tr.suggest_float("w_r", 1e-6, 10.0, log=True)),
        "PID+FF" + FEASIBLE: lambda tr: _tpid_params(tr),
        "CTC" + FEASIBLE: lambda tr: _ctc_params(tr),
        "PID+g": lambda tr: _tpidg_params(tr),
        "PID+g" + FEASIBLE: lambda tr: _tpidg_params(tr),
        "MPC" + FEASIBLE: lambda tr: _tmpc_params(tr),
    },
    "velocity": {
        # each returns the parameter dict that factory.make_controller understands
        "VelPID+FF": lambda tr: _pid_params(tr),
        "VelPID+FF" + FEASIBLE: lambda tr: _pid_params(tr),
        "MPC": lambda tr: _mpc_params(tr),
        "MPC" + FEASIBLE: lambda tr: _mpc_params(tr),
        "PID+g": lambda tr: _pidg_params(tr),
        "PID+g" + FEASIBLE: lambda tr: _pidg_params(tr),
        "PID+ModelFF": lambda tr: _modelff_params(tr),
        "PID+ModelFF" + FEASIBLE: lambda tr: _modelff_params(tr),
        "NMPC": lambda tr: dict(
            # rates whose solve fits the step budget (measured: ~3 ms per 10 ms step at 100 Hz)
            rate_hz=tr.suggest_categorical("rate_hz", [50, 100]),
            w_r=tr.suggest_float("w_r", 1e-6, 10.0, log=True),
            w_v=tr.suggest_float("w_v", 1e-9, 10.0, log=True),
            w_du=tr.suggest_float("w_du", 1e-8, 100.0, log=True),
            dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0)),
    },
}


# Torque PID/CTC: wn and zeta ranges widened Nov 23 (optima hit wn = 5, zeta = 0.3 on the
# wrist task, where the raw IK reference is infeasible and softer tracking avoids protective stops).
def _tpid_params(tr):
    return dict(wn=tr.suggest_float("wn", 0.5, 300, log=True), zeta=tr.suggest_float("zeta", 0.05, 3.0),
                ki_frac=tr.suggest_float("ki_frac", 0.0, 2.0))


def _ctc_params(tr):
    # integral term added Nov 25 (PD-only CTC left a steady offset under model error)
    return dict(wn=tr.suggest_float("wn", 0.5, 300, log=True), zeta=tr.suggest_float("zeta", 0.05, 3.0),
                # error dynamics s^3 + 2 zeta wn s^2 + wn^2 s + ki_frac wn^3: stable iff ki_frac < 2 zeta,
                # so with zeta <= 3 the useful range ends at 6 (widened Nov 25: 2 was hit)
                ki_frac=tr.suggest_float("ki_frac", 0.0, 8.0),
                i_limit=tr.suggest_float("i_limit", 1e-3, 10.0, log=True))



def _modelff_v2_shared(tr):
    """Stage 1 of ModelFF v2 tuning: shared gains + anti-windup + observer feedforward."""
    kp = tr.suggest_float("kp", 15.0, 250.0, log=True)
    ki = tr.suggest_float("ki", 1.0, 5e3, log=True)
    kd = tr.suggest_float("kd", 0.0, 3.5)
    return {
        **{f"kp{j + 1}": kp for j in range(6)},
        **{f"ki{j + 1}": ki for j in range(6)},
        **{f"kd{j + 1}": kd for j in range(6)},
        "i_limit": tr.suggest_float("i_limit", 0.05, 2.0, log=True),
        "kd_alpha": tr.suggest_float("kd_alpha", 0.15, 1.0),
        "dist_ff": tr.suggest_float("dist_ff", 0.0, 1.15),
        "anti_windup": True,
        "ki_in_vel_units": True,
    }


def _modelff_v2_params(tr):
    """Stage 2 of ModelFF v2 tuning: base (1..3) vs wrist (4..6) gains (9-D search)."""
    kp_base = tr.suggest_float("kp_base", 15.0, 250.0, log=True)
    kp_wrist = tr.suggest_float("kp_wrist", 15.0, 250.0, log=True)
    ki_base = tr.suggest_float("ki_base", 1.0, 5e3, log=True)
    ki_wrist = tr.suggest_float("ki_wrist", 1.0, 5e3, log=True)
    kd_base = tr.suggest_float("kd_base", 0.0, 3.5)
    kd_wrist = tr.suggest_float("kd_wrist", 0.0, 3.5)
    return {
        **{f"kp{j + 1}": kp_base for j in range(3)},
        **{f"kp{j + 4}": kp_wrist for j in range(3)},
        **{f"ki{j + 1}": ki_base for j in range(3)},
        **{f"ki{j + 4}": ki_wrist for j in range(3)},
        **{f"kd{j + 1}": kd_base for j in range(3)},
        **{f"kd{j + 4}": kd_wrist for j in range(3)},
        "i_limit": tr.suggest_float("i_limit", 0.05, 2.0, log=True),
        "kd_alpha": tr.suggest_float("kd_alpha", 0.15, 1.0),
        "dist_ff": tr.suggest_float("dist_ff", 0.0, 1.15),
        "anti_windup": True,
        "ki_in_vel_units": True,
    }


def _modelff_params(tr):
    """Velocity PID+ModelFF (model_ff.py): VelPID+FF's ranges plus derivative gain and
    integral clamp; the servo model in the feedforward is the nominal one (not tuned)."""
    return dict(kp=tr.suggest_float("kp", 0.5, 300.0, log=True), ki=tr.suggest_float("ki", 0.01, 1e4, log=True),
                kd=tr.suggest_float("kd", 0.0, 3.0), i_limit=tr.suggest_float("i_limit", 1e-3, 1.0, log=True))


def _tmpc_params(tr):
    """Torque MPC/NMPC (controllers.torque_mpc). 250 Hz is excluded: its solve (6N = 300
    coupled variables) does not fit the 4 ms step."""
    return dict(
        rate_hz=tr.suggest_categorical("rate_hz", [50, 100]),
        w_v=tr.suggest_float("w_v", 1e-9, 10.0, log=True),
        w_a=tr.suggest_float("w_a", 1e-12, 1e-2, log=True),
        dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0))


def _tpidg_params(tr):
    """Torque PID+g (pid_gravity.py): PID+FF's ranges plus the integral clamp."""
    return dict(_tpid_params(tr), i_limit_frac=tr.suggest_float("i_limit_frac", 0.01, 1.0, log=True))


def _pidg_params(tr):
    """Velocity PID+g (Lab 7 PID, 125 Hz hardware rate): VelPID+FF's ranges, a derivative
    gain and the integral clamp (rad/s)."""
    return dict(kp=tr.suggest_float("kp", 0.5, 300.0, log=True), ki=tr.suggest_float("ki", 0.01, 1e4, log=True),
                kd=tr.suggest_float("kd", 0.0, 3.0), i_limit=tr.suggest_float("i_limit", 0.003, 3.0, log=True))


def _pidg_params_wide(tr):
    """PID+g with the derivative gain and integral clamp ranges widened (check that the frozen
    optima at the old range edges, kd ~3 and i_limit ~3, were not range-limited)."""
    return dict(kp=tr.suggest_float("kp", 0.5, 300.0, log=True), ki=tr.suggest_float("ki", 0.01, 1e4, log=True),
                kd=tr.suggest_float("kd", 0.0, 10.0), i_limit=tr.suggest_float("i_limit", 1e-4, 10.0, log=True))


def _modelff_params_wide(tr):
    """PID+ModelFF with widened derivative gain and integral clamp ranges (see _pidg_params_wide)."""
    return dict(kp=tr.suggest_float("kp", 0.5, 300.0, log=True), ki=tr.suggest_float("ki", 0.01, 1e4, log=True),
                kd=tr.suggest_float("kd", 0.0, 10.0), i_limit=tr.suggest_float("i_limit", 1e-4, 10.0, log=True))


def _pid_params(tr):
    """Per-joint gains, as the course's Lab 7 controller uses."""
    p = {}
    for j in range(6):
        p[f"kp{j + 1}"] = tr.suggest_float(f"kp{j + 1}", 0.5, 300.0, log=True)
        p[f"ki{j + 1}"] = tr.suggest_float(f"ki{j + 1}", 0.01, 1e4, log=True)
    return p


def _pid_shared(tr):
    """Stage 1 of PID tuning: one kp and one ki for all joints (a 2-D search)."""
    kp = tr.suggest_float("kp", 0.5, 300.0, log=True)
    ki = tr.suggest_float("ki", 0.01, 1e4, log=True)
    return {**{f"kp{j + 1}": kp for j in range(6)}, **{f"ki{j + 1}": ki for j in range(6)}}


# Controllers tuned in two stages: a low-dimensional search first, then the full space
# warm-started at the stage-1 optimum (so the full search can only improve on it).
WARM_START = {"VelPID+FF": _pid_shared, "VelPID+FF" + FEASIBLE: _pid_shared}


def _mpc_params(tr):
    return dict(
        # 500 Hz is excluded: its solve (~3.7 ms) exceeds the 2 ms step
        rate_hz=tr.suggest_categorical("rate_hz", [50, 100, 250]),
        w_v=tr.suggest_float("w_v", 1e-9, 10.0, log=True),
        w_du=tr.suggest_float("w_du", 1e-8, 100.0, log=True),
        # > 1 would over-correct the disturbance estimate every step: a real limit
        dist_gain=tr.suggest_float("dist_gain", 0.02, 1.0))


class Converged:
    """Optuna callback: stop once the best value has stopped improving."""

    def __init__(self, min_trials, patience, tol):
        self.min_trials, self.patience, self.tol = min_trials, patience, tol

    def __call__(self, study, trial):
        vals = [t.value for t in study.trials if t.value is not None]
        n = len(vals)
        if n < max(self.min_trials, self.patience + 1):
            return
        best_now = min(vals)
        best_before = min(vals[: n - self.patience])
        if best_before - best_now <= self.tol * abs(best_before):
            study.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(SPACES), default="torque")
    ap.add_argument("--dr", type=int, default=0, help="number of randomized training conditions (0 = fixed plant)")
    ap.add_argument("--trials", type=int, help="fixed budget per seed (default: tune until converged)")
    ap.add_argument("--min-trials", type=int, default=40)
    ap.add_argument("--max-trials", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--tol", type=float, default=0.01, help="relative improvement that still counts")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="+", help="tune only these controllers")
    ap.add_argument("--task", choices=sorted(TASKS), default="figure8",
                    help="figure8 (default) or wrist (hard: sweep near the wrist singularity)")
    ap.add_argument("--cost", choices=("position", "pose"), default="position",
                    help="position (default) or pose (adds orientation error, 0.1 m lever)")
    ap.add_argument("--constraint-penalty", type=float, default=DEFAULT_CONSTRAINT_PENALTY,
                    help="MPC-constraint penalty weight; must match PPO training (default: the shared value)")
    ap.add_argument("--modelff-v2", action="store_true", help="tune per-joint anti-windup + observer-FF ModelFF")
    ap.add_argument("--rate-hz", type=float, default=None, help="override controller decision rate (Hz) during tuning")
    ap.add_argument("--wide-ranges", action="store_true",
                    help="velocity PID+g / PID+ModelFF: kd in [0, 10], i_limit in [1e-4, 10] (range-edge check)")
    ap.add_argument("--vel-limit-scale", type=float, default=None,
                    help="velocity MPC/NMPC: speed bound = this x pi in the QP (0.95 = the shared limiter's)")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.wide_ranges and args.modelff_v2:
        raise SystemExit("--wide-ranges and --modelff-v2 both replace the PID+ModelFF search space: use one")
    if args.vel_limit_scale is not None and not 0.0 < args.vel_limit_scale <= 1.0:
        raise SystemExit(f"--vel-limit-scale must be in (0, 1], got {args.vel_limit_scale}")

    spaces = dict(SPACES[args.mode])
    if args.mode == "velocity" and args.wide_ranges:
        for base, fn in (("PID+g", _pidg_params_wide), ("PID+ModelFF", _modelff_params_wide)):
            spaces[base] = fn
            spaces[base + FEASIBLE] = fn
    if args.mode == "velocity" and args.modelff_v2:
        spaces["PID+ModelFF"] = _modelff_v2_params
        spaces["PID+ModelFF" + FEASIBLE] = _modelff_v2_params
        WARM_START["PID+ModelFF"] = _modelff_v2_shared
        WARM_START["PID+ModelFF" + FEASIBLE] = _modelff_v2_shared
    if args.only:
        unknown = set(args.only) - set(spaces)
        if unknown:
            ap.error(f"unknown controller(s) {sorted(unknown)} for mode {args.mode}: {sorted(spaces)}")
        spaces = {k: v for k, v in spaces.items() if k in args.only}
    rate_tag = ("" if args.rate_hz is None else f"_{args.rate_hz:g}hz") + ("_wide" if args.wide_ranges else "") \
        + ("" if args.vel_limit_scale is None else f"_vlim{args.vel_limit_scale:g}")
    out = pathlib.Path(args.out or ("results/tuned_gains.json" if args.mode == "torque" and not args.dr and not rate_tag
                                    else f"results/tuned_gains_{args.mode}{'_dr' if args.dr else ''}"
                                         f"{'' if args.task == 'figure8' else '_' + args.task}"
                                         f"{'' if args.cost == 'position' else '_' + args.cost}{rate_tag}.json"))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    refs = {}

    def ref(speed):
        if speed not in refs:
            refs[speed] = TASKS[args.task](speed=speed)
        return refs[speed]

    lever = 0.1 if args.cost == "pose" else 0.0
    protocol = (f"fixed {args.trials} trials" if args.trials else
                f"converged: min {args.min_trials}, max {args.max_trials}, patience {args.patience}, tol {args.tol}")
    results = {"task": args.task, "cost": args.cost, "mode": args.mode, "dr_conditions": args.dr, "protocol": protocol,
               "sensor_noise_std": SENSOR_NOISE, "objective": "ppo_episode_cost",
               "cost_protocol": COST_PROTOCOL, "constraint_protocol": CONSTRAINT_PROTOCOL,
               "constraint_penalty_weight": args.constraint_penalty,
               "rate_hz_override": args.rate_hz, "modelff_v2": bool(args.modelff_v2),
               "wide_ranges": bool(args.wide_ranges), "vel_limit_scale": args.vel_limit_scale,
               "failure_policy": {"joint_error_rad": UNSAFE_JOINT_ERR, "max_stream_cost": MAX_STREAM_COST},
               "controllers": {}}
    if not args.dr:
        results["train_speeds"] = FIXED_PLANT_SPEEDS
    # Progress is saved after every controller to <out>.partial.json, and a rerun with the
    # same settings resumes from it (long runs survive interruptions).
    partial = out.with_name(out.stem + ".partial.json")
    keys = ("task", "cost", "mode", "dr_conditions", "protocol", "sensor_noise_std", "cost_protocol",
            "constraint_penalty_weight", "rate_hz_override", "modelff_v2", "wide_ranges", "vel_limit_scale")
    if partial.exists():
        prev = json.loads(partial.read_text())
        if all(prev.get(k) == results[k] for k in keys):
            done = {k: v for k, v in prev["controllers"].items() if k in spaces}
            results["controllers"].update(done)
            if done:
                print(f"resuming: {sorted(done)} already tuned ({partial.name})", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, make in spaces.items():
        if name in results["controllers"]:
            continue
        runs = []
        for seed in range(args.seeds):
            if args.dr:
                conds = training_conditions(args.dr, seed=1000 + seed)
            else:
                conds = [(PlantParams(), s) for s in FIXED_PLANT_SPEEDS]
            envs = [UREnv(plant=p, mode=args.mode, sensor_noise_std=SENSOR_NOISE, seed=i)
                    for i, (p, _) in enumerate(conds)]
            t0, steps = time.time(), 0

            extra = {"plan_w_ori": max(lever ** 2, 1e-4)} if name.endswith(FEASIBLE) else {}
            if args.modelff_v2 and name.startswith("PID+ModelFF"):
                extra.update({"anti_windup": True, "ki_in_vel_units": True})
            if args.rate_hz is not None:
                extra["rate_hz"] = float(args.rate_hz)
            if args.vel_limit_scale is not None and name.replace(FEASIBLE, "") in ("MPC", "NMPC"):
                extra["vel_limit"] = float(args.vel_limit_scale) * VELOCITY_CMD_LIMIT

            def build(trial):
                return make_controller(name, {**make(trial), **extra}, mode=args.mode)

            def objective(trial):
                nonlocal steps
                costs, base, failures = [], [], 0
                for i, (env, (_, speed)) in enumerate(zip(envs, conds)):
                    env.rng = np.random.default_rng(i)   # same sensor-noise draw for every trial
                    r = env.run(build(trial), ref(speed), ori_lever_m=lever)
                    steps += len(r.t)
                    failures += int(r.failed)
                    base.append(episode_cost(r, ori_lever_m=lever))
                    costs.append(ppo_episode_cost(r, args.constraint_penalty, ori_lever_m=lever))
                trial.set_user_attr("failed_episodes", failures)
                trial.set_user_attr("base_cost", float(np.mean(base)) if not failures else None)
                return float(np.mean(costs))

            def run_study(space, enqueue=None):
                nonlocal make
                make_saved, make = make, space
                st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
                if enqueue:
                    st.enqueue_trial(enqueue)
                if args.trials:
                    st.optimize(objective, n_trials=args.trials)
                else:
                    st.optimize(objective, n_trials=args.max_trials,
                                callbacks=[Converged(args.min_trials, args.patience, args.tol)])
                make = make_saved
                return st

            curve = []
            stage1 = None
            if args.mode == "velocity" and name in WARM_START:
                stage1 = run_study(WARM_START[name])
                curve += [t.value for t in stage1.trials]
                b = stage1.best_params
                if args.modelff_v2 and name.startswith("PID+ModelFF"):
                    start = {
                        "kp_base": b["kp"], "kp_wrist": b["kp"],
                        "ki_base": b["ki"], "ki_wrist": b["ki"],
                        "kd_base": b["kd"], "kd_wrist": b["kd"],
                        "i_limit": b["i_limit"], "kd_alpha": b["kd_alpha"], "dist_ff": b["dist_ff"],
                    }
                else:
                    start = {**{f"kp{j + 1}": b["kp"] for j in range(6)}, **{f"ki{j + 1}": b["ki"] for j in range(6)}}
                study = run_study(make, enqueue=start)
            else:
                study = run_study(make)
            curve += [t.value for t in study.trials]
            runs.append({
                "seed": seed, "best_params": {**study.best_params, **extra}, "best_cost": study.best_value,
                "best_failed_episodes": study.best_trial.user_attrs["failed_episodes"],
                "best_base_cost": study.best_trial.user_attrs["base_cost"],
                "trials": len(curve),
                "stage1_trials": len(stage1.trials) if stage1 else 0,
                "best_so_far": np.minimum.accumulate(curve).tolist(),
                "env_steps": steps, "wall_s": time.time() - t0,
                "conditions": [{"speed": s, "payload_kg": p.extra_payload_kg,
                                "gripper_kg": p.gripper_mass_kg} for p, s in conds],
            })
            for pname, dist in study.best_trial.distributions.items():
                if not hasattr(dist, "low"):
                    continue                      # categorical
                lo, hi = dist.low, dist.high
                v = study.best_params[pname]
                edge = (v - lo) / (hi - lo) if not getattr(dist, "log", False) else \
                    (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
                if edge > 0.97 or edge < 0.03:
                    print(f"  WARNING {name} seed {seed}: {pname}={v:.4g} is at the edge of "
                          f"[{lo:g}, {hi:g}]; widen the range unless the bound is physical", flush=True)
            print(f"{name} seed {seed}: cost {study.best_value:.3e} after {len(curve)} trials"
                  f"{f' ({len(stage1.trials)} shared-gain + {len(study.trials)} per-joint)' if stage1 else ''}, "
                  f"params {study.best_params} "
                  f"({time.time() - t0:.0f} s; best trial failed {study.best_trial.user_attrs['failed_episodes']}/{len(conds)} episodes)", flush=True)
        results["controllers"][name] = runs
        partial.write_text(json.dumps(results, indent=2))


    if args.only and out.exists():
        # Re-tuning a subset: keep the other controllers' results in the file.
        old = json.loads(out.read_text())
        defaults = {"task": "figure8", "cost": "position", "rate_hz_override": None, "modelff_v2": False,
                    "wide_ranges": False, "vel_limit_scale": None}
        for k in ("task", "cost", "mode", "dr_conditions", "protocol", "cost_protocol", "constraint_penalty_weight",
                  "rate_hz_override", "modelff_v2", "wide_ranges", "vel_limit_scale"):
            if old.get(k, defaults.get(k)) != results[k]:
                raise SystemExit(f"{out} was made with {k}={old.get(k)}, not {results[k]}; use --out")
        old["controllers"].update(results["controllers"])
        results = old
    out.write_text(json.dumps(results, indent=2))
    partial.unlink(missing_ok=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()

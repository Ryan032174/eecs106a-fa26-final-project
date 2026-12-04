"""One table of the robustness checks of the protocol against the frozen results.

Each check re-tunes or re-evaluates something the audit flagged, next to (not over) the frozen
results, so the question "does it change a conclusion?" has a measured answer:

  hardware rate     PID+g, PID+ModelFF, MPC re-tuned at the arm's 100 Hz loop
  matched 50 Hz     every classical controller re-tuned at PPO's 50 Hz (MPC: earlier matched50hz file)
  PPO rates         PPO (tracking reward) trained at 100 Hz and 250 Hz decisions (same simulated time)
  MPC speed bound   MPC/NMPC re-tuned with the shared limiter's 0.95 pi speed bound instead of pi
  wider ranges      PID+g / PID+ModelFF re-tuned with kd in [0, 10], i_limit in [1e-4, 10]
  fresh noise       every frozen controller and policy re-evaluated with independent sensor noise
  RL on feasible ref PPO (tracking reward) trained on the same feasible re-planned reference the
                    "(feasible ref)" classical controllers track (figure-8 and wrist pose)
  RL budget         PPO (tracking reward) trained 5x longer (5M steps) on the figure-8
  20 plants         frozen controllers and policies on 20 held-out plants instead of 4

    python scripts/summarize_checks.py      # -> results/checks/CHECKS.md (and printed)

Cells: L2 position RMSE in mm at 1.0x (held-out plants; +2 kg payload in brackets), median over
tuning seeds of the mean over plants, FAIL if any run failed, "-" if that check was not run.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = ROOT / "results"
C = R / "checks"
HELD, OOD = "held-out", "unmodeled"   # scenario prefixes


def _mf():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MF = _mf()


def cell(path, controller, speed=1.0):
    path = pathlib.Path(path)
    if not path.exists():
        return "-"
    data, _ = MF.load_metrics(path)
    out = []
    for scen in (HELD, OOD):
        key = next((k for k in data if k[0].startswith(scen) and k[1] == controller
                    and abs(k[2] - speed) < 1e-9), None)
        if key is None:
            out.append(None)
            continue
        v = MF.median_or_fail(data[key])
        out.append("FAIL" if v != v else f"{v:.2f}")
    if out[0] is None:
        return "-"
    return out[0] + ("" if out[1] is None else f" ({out[1]})")


ROWS = [  # (check, task label, controller, frozen file, check file, check controller name)
    ("hardware rate 100 Hz", "figure-8", "PID+g", R / "metrics_velocity.csv", C / "metrics_velocity_hw100hz.csv", None),
    ("hardware rate 100 Hz", "figure-8", "PID+ModelFF (feasible ref)", R / "metrics_velocity.csv",
     C / "metrics_velocity_hw100hz.csv", None),
    ("hardware rate 100 Hz", "figure-8", "MPC (feasible ref)", R / "metrics_velocity.csv",
     C / "metrics_velocity_hw100hz.csv", None),
    ("matched 50 Hz", "figure-8", "MPC (feasible ref)", R / "metrics_velocity.csv",
     R / "metrics_velocity_matched50hz.csv", None),
] + [
    ("matched 50 Hz", "figure-8", c, R / "metrics_velocity.csv", C / "metrics_velocity_matched50hz_classical.csv", None)
    for c in ("NMPC", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)", "VelPID+FF (feasible ref)")
] + [
    ("PPO at 100 Hz", "figure-8", "PPO (tracking reward)", R / "metrics_velocity_tracking.csv",
     C / "ppo_100hz/metrics_velocity.csv", "PPO"),
    ("PPO at 250 Hz", "figure-8", "PPO (tracking reward)", R / "metrics_velocity_tracking.csv",
     C / "ppo_250hz/metrics_velocity.csv", "PPO"),
] + [
    ("PPO on feasible ref", "figure-8", "PPO (tracking reward)", R / "metrics_velocity_tracking.csv",
     C / "ppo_feasible_figure8/metrics_velocity.csv", "PPO"),
    ("PPO on feasible ref", "wrist (pose)", "PPO (tracking reward)", R / "metrics_velocity_wrist_pose_tracking.csv",
     C / "ppo_feasible_wrist_pose/metrics_velocity_wrist_pose.csv", "PPO"),
    ("PPO 5M steps (5x)", "figure-8", "PPO (tracking reward)", R / "metrics_velocity_tracking.csv",
     C / "ppo_5M/metrics_velocity.csv", "PPO"),
] + [
    ("20 held-out plants", "figure-8", c, R / "metrics_velocity.csv", C / "plants20/figure8/metrics_velocity.csv", None)
    for c in ("MPC (feasible ref)", "NMPC", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)", "PPO residual")
] + [
    ("20 held-out plants", "figure-8", "PPO (tracking reward)", R / "metrics_velocity_tracking.csv",
     C / "plants20/figure8/metrics_velocity.csv", "PPO"),
    ("20 held-out plants", "figure-8", "SAC (tracking reward)", R / "metrics_velocity_sac_tracking.csv",
     C / "plants20/figure8/metrics_velocity.csv", "SAC"),
] + [
    ("20 held-out plants", "wrist (pose)", c, R / "metrics_velocity_wrist_pose.csv",
     C / "plants20/wrist_pose/metrics_velocity_wrist_pose.csv", None)
    for c in ("MPC (feasible ref)", "NMPC", "PID+ModelFF (feasible ref)", "PPO residual")
] + [
    ("MPC speed bound 0.95 pi", task, c, R / f"metrics_velocity{sfx}.csv", C / f"metrics_velocity{sfx}_vlim095.csv", None)
    for task, sfx in (("figure-8", ""), ("wrist (pose)", "_wrist_pose"))
    for c in ("MPC (feasible ref)", "NMPC", "MPC")
] + [
    ("wider ranges", task, c, R / f"metrics_velocity{sfx}.csv", C / f"metrics_velocity{sfx}_wide.csv", None)
    for task, sfx in (("figure-8", ""), ("wrist (pose)", "_wrist_pose"))
    for c in ("PID+g", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)")
] + [
    ("fresh noise", "figure-8", c, R / "metrics_velocity.csv", C / "noise/figure8/metrics_velocity.csv", None)
    for c in ("MPC (feasible ref)", "NMPC", "PID+g (feasible ref)", "PID+ModelFF (feasible ref)", "PPO residual")
] + [
    ("fresh noise", "figure-8", "PPO (tracking reward)", R / "metrics_velocity_tracking.csv",
     C / "noise/figure8/metrics_velocity.csv", "PPO"),
    ("fresh noise", "figure-8", "SAC (tracking reward)", R / "metrics_velocity_sac_tracking.csv",
     C / "noise/figure8/metrics_velocity.csv", "SAC"),
] + [
    ("fresh noise", "wrist (pose)", c, R / "metrics_velocity_wrist_pose.csv",
     C / "noise/wrist_pose/metrics_velocity_wrist_pose.csv", None)
    for c in ("MPC (feasible ref)", "NMPC", "PID+ModelFF (feasible ref)", "PPO residual")
] + [
    ("fresh noise", "torque figure-8", c, R / "metrics_torque.csv", C / "noise/torque/metrics_torque.csv", None)
    for c in ("MPC (feasible ref)", "CTC (feasible ref)")
] + [
    ("fresh noise", "torque figure-8", "PPO on torques t1", R / "metrics_torque_tracking.csv",
     C / "noise/torque_t1/metrics_torque.csv", "PPO"),
    ("fresh noise", "torque figure-8", "PPO on torques t2", R / "metrics_torque_pdtarget.csv",
     C / "noise/torque_t2/metrics_torque.csv", "PPO"),
]


# Reproduction: the trained policies re-run on the frozen held-out set with the SAME noise
# (--noise-seed-offset 0). Matching the frozen numbers proves the queue found the right policy
# folders (so the fresh-noise rows compare like with like) and that the frozen results reproduce.
REPRO = [  # (label, frozen file, frozen controller, repro file, repro controller)
    ("PPO (tracking reward), figure-8", R / "metrics_velocity_tracking.csv", "PPO", C / "repro/figure8/metrics_velocity.csv", "PPO"),
    ("PPO residual, figure-8", R / "metrics_velocity.csv", "PPO residual", C / "repro/figure8/metrics_velocity.csv", "PPO residual"),
    ("SAC (tracking reward), figure-8", R / "metrics_velocity_sac_tracking.csv", "SAC", C / "repro/figure8/metrics_velocity.csv", "SAC"),
    ("PPO (tracking reward), wrist", R / "metrics_velocity_wrist_pose_tracking.csv", "PPO",
     C / "repro/wrist_pose/metrics_velocity_wrist_pose.csv", "PPO"),
    ("PPO residual, wrist", R / "metrics_velocity_wrist_pose.csv", "PPO residual",
     C / "repro/wrist_pose/metrics_velocity_wrist_pose.csv", "PPO residual"),
    ("SAC (tracking reward), wrist", R / "metrics_velocity_wrist_pose_sac_tracking.csv", "SAC",
     C / "repro/wrist_pose/metrics_velocity_wrist_pose.csv", "SAC"),
    ("PPO on torques t1, figure-8", R / "metrics_torque_tracking.csv", "PPO", C / "repro/torque_t1/metrics_torque.csv", "PPO"),
    ("PPO on torques t2, figure-8", R / "metrics_torque_pdtarget.csv", "PPO", C / "repro/torque_t2/metrics_torque.csv", "PPO"),
]


def max_abs_diff(frozen, frozen_ctrl, repro, repro_ctrl):
    """Largest |difference| of L2 position RMSE (mm) over matching episodes, or None if either file is missing."""
    import csv
    if not (pathlib.Path(frozen).exists() and pathlib.Path(repro).exists()):
        return None

    def rows(p, c):
        with open(p, newline="") as f:
            return {(r["scenario"], r["tuning_seed"], r["plant_index"], r["speed"]): r for r in csv.DictReader(f)
                    if r["controller"] == c}
    a, b = rows(frozen, frozen_ctrl), rows(repro, repro_ctrl)
    common = set(a) & set(b)
    if not common:
        return None
    diffs = []
    for k in common:
        fa, fb = MF.is_failed(a[k]), MF.is_failed(b[k])
        if fa or fb:
            diffs.append(0.0 if fa == fb else float("inf"))
        else:
            diffs.append(abs(float(a[k]["ee_rmse_mm"]) - float(b[k]["ee_rmse_mm"])))
    return max(diffs), len(common), len(a)


def frozen_name(controller, path):
    """Rows merged from *_tracking / *_sac_tracking files are stored as PPO / SAC."""
    if controller in ("PPO (tracking reward)", "PPO on torques t1", "PPO on torques t2"):
        return "PPO"
    if controller == "SAC (tracking reward)":
        import csv
        if path.exists():
            with open(path, newline="") as f:
                names = {r["controller"] for r in csv.DictReader(f)}
            return next((n for n in names if n.startswith("SAC")), "SAC")
    return controller


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    lines = ["# Checks of the protocol against the frozen results\n",
             "L2 position RMSE in mm at 1.0x, held-out plants (+2 kg payload in brackets); median over tuning "
             "seeds of the mean over plants; FAIL if any run failed; '-' = not run. "
             "See scripts/summarize_checks.py for what each check changes.\n",
             "| check | task | controller | frozen | check |", "|---|---|---|---|---|"]
    for check, task, ctrl, frozen, new, new_name in ROWS:
        a = cell(frozen, frozen_name(ctrl, frozen))
        b = cell(new, frozen_name(new_name or ctrl, new) if new_name else ctrl)
        lines.append(f"| {check} | {task} | {ctrl} | {a} | {b} |")
    lines += ["", "## Reproduction of the frozen RL results (same noise as the frozen evaluation)\n",
              "| policy | episodes compared | max abs difference of L2 position RMSE (mm) | reproduces |", "|---|---|---|---|"]
    for label, frozen, fc, repro, rc in REPRO:
        res = max_abs_diff(frozen, fc, repro, rc)
        if res is None:
            lines.append(f"| {label} | - | - | not run |")
            continue
        d, n, total = res
        ok = "yes" if d < 1e-6 and n == total else ("PARTIAL" if d < 1e-6 else "NO: wrong policy folder?")
        lines.append(f"| {label} | {n} of {total} | {d:.2e} | {ok} |")
    text = "\n".join(lines) + "\n"
    C.mkdir(parents=True, exist_ok=True)
    (C / "CHECKS.md").write_text(text)
    print(text)
    print("saved", C / "CHECKS.md")


if __name__ == "__main__":
    main()

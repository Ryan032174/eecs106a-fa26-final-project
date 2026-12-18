"""Rehearse a hardware run in simulation: the hardware node's exact code path, no ROS, no arm.

Builds the controller with the node's own make_controller (pid_gravity_control/build.py),
wraps it in the node's HardwareSession safety layer (Lab 7 speed cap, command rate limit,
abort rules) and runs the node's loop at its rate (default 100 Hz) against the simulator,
then scores it with the node's hardware_metrics. Use it

* on a laptop, before a lab session: the predicted error to compare the real run against,
  and a check that the controller survives the hardware loop rate and safety layer;
* in the lab container (no motion): checks imports, the exported policy, and the
  controller's compute time against the loop period on the lab PC.

    python scripts/hw_rehearse.py --controller PID+g --gains-file results/tuned_gains_velocity_dr.json
    python scripts/hw_rehearse.py --controller PPO --policy-file hardware/ppo_tracking_figure8_position_seed0.npz
    python scripts/hw_rehearse.py --controller "PPO residual" --policy-file hardware/residual_figure8_position_seed0.npz
    python scripts/hw_rehearse.py --all --speed 0.25        # the hardware shortlist, one line each
    python scripts/hw_rehearse.py --all --task figure8_tuck # the same, figure-8 around the lab tuck pose
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2" / "pid_gravity_control"))

from pid_gravity_control.build import hardware_metrics, make_controller  # noqa: E402
from pid_gravity_control.session import AbortRun, HardwareSession  # noqa: E402

STREAM_HZ = 500.0


class Log:
    def __init__(self, quiet=False):
        self.quiet = quiet

    def info(self, msg):
        if not self.quiet:
            print("  [info]", msg)

    def warn(self, msg):
        print("  [warn]", msg)

    warning = warn


def rehearse(name, *, gains_file="", policy_file="", seed=0, task="figure8", speed=0.25, rate_hz=100.0,
             payload=0.0, v_max=1.0, a_max=3.0, error_abort=0.15, sim_seed=0, quiet=False, slider=1.0):
    """slider: the pendant speed slider, which multiplies every velocity command the arm gets
    (step tests on r2d2, Dec 4: measured speed / command = 0.20, 0.40, 0.60 at 20/40/60 %)."""
    from ur7e_bench.env import MEASURED_JOINT_NOISE_STD, UREnv
    from ur7e_bench.model import PlantParams
    from ur7e_bench.references import TASKS

    log = Log(quiet)
    if abs(STREAM_HZ / rate_hz - round(STREAM_HZ / rate_hz)) > 1e-9:
        raise SystemExit(f"loop rate {rate_hz} Hz must divide the {STREAM_HZ:.0f} Hz simulation stream")
    ref = TASKS[task](speed=speed)
    peak = float(np.max(np.abs(ref.qd)))
    if peak > v_max:
        raise SystemExit(f"{task} at {speed}x needs {peak:.2f} rad/s > v_max {v_max}: the node would refuse it")
    pid_params = dict(kp=10.0, ki=5.0, kd=0.0, i_limit=0.3, alpha=1.0)   # the node's ROS-parameter defaults
    ctrl = make_controller(name, gains_file, seed, pid_params, rate_hz, log, policy_file)
    session = HardwareSession(ctrl, ref, rate_hz=rate_hz, v_max=v_max, a_max=a_max, error_abort=error_abort)
    env = UREnv(plant=PlantParams(extra_payload_kg=payload), mode="velocity",
                sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=sim_seed)
    obs = env.reset(ref.q[0])
    per = int(round(STREAM_HZ / rate_hz))
    n = int(np.ceil(session.total_time * rate_hz))
    aborted = ""
    wall = time.perf_counter()
    try:
        for k in range(n):
            u = session.step(k / rate_hz, obs.q, obs.qd, 1.0 / rate_hz)
            for _ in range(per):
                env._stream_step(slider * u)
            obs = env._obs()
    except AbortRun as exc:
        aborted = str(exc)
    wall = time.perf_counter() - wall
    data = session.arrays()
    m = hardware_metrics(data, ref, ctrl.name, rate_hz)
    comp = data["compute_s"][data["compute_s"] > 0]
    return dict(controller=name, aborted=aborted, ee_rmse_mm=m["ee_rmse_mm"], ee_peak_mm=m["ee_peak_mm"],
                ori_rms_deg=m["ori_rms_deg"], max_cmd=float(np.max(np.abs(data["cmd"]))),
                compute_ms_p99=1e3 * float(np.percentile(comp, 99)) if comp.size else 0.0,
                period_ms=1e3 / rate_hz, wall_s=wall, data=data, ref=ref)


SHORTLIST = [("PID+g", "gains"), ("PID+ModelFF (feasible ref)", "gains"), ("MPC (feasible ref)", "gains"),
             ("PPO", "hardware/ppo_tracking_figure8_position_seed0.npz"),
             ("PPO residual", "hardware/residual_figure8_position_seed0.npz")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--controller", default="PID+g")
    ap.add_argument("--all", action="store_true", help="rehearse the hardware shortlist (skips missing files)")
    ap.add_argument("--gains-file", default=str(ROOT / "results" / "tuned_gains_velocity_dr.json"))
    ap.add_argument("--policy-file", default="")
    ap.add_argument("--tuning-seed", type=int, default=0)
    ap.add_argument("--task", default="figure8")
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--rate-hz", type=float, default=100.0, help="node loop rate (PPO needs a multiple of 50)")
    ap.add_argument("--payload", type=float, default=0.0)
    ap.add_argument("--v-max", type=float, default=1.0)
    ap.add_argument("--a-max", type=float, default=3.0, help="node acceleration limit (0.4x needs 6.0)")
    ap.add_argument("--slider", type=float, default=1.0, help="pendant speed slider fraction (scales every command)")
    args = ap.parse_args()

    jobs = []
    if args.all:
        for name, src in SHORTLIST:
            path = ROOT / src if src != "gains" else None
            if path is not None and not path.exists():
                print(f"{name:28s} skipped: {src} not found (run scripts/export_policy.py)")
                continue
            jobs.append((name, str(path) if path else ""))
    else:
        jobs.append((args.controller, args.policy_file))
    print(f"rehearsal: {args.task} at {args.speed}x, node loop {args.rate_hz:.0f} Hz, v_max {args.v_max} rad/s, "
          f"payload +{args.payload:g} kg, slider {args.slider:g} (L2 position error)")
    for name, policy in jobs:
        try:
            r = rehearse(name, gains_file=args.gains_file, policy_file=policy, seed=args.tuning_seed,
                         task=args.task, speed=args.speed, rate_hz=args.rate_hz, payload=args.payload,
                         v_max=args.v_max, a_max=args.a_max, quiet=args.all, slider=args.slider)
        except (ValueError, KeyError) as exc:
            print(f"{name:28s} ERROR: {exc}")
            continue
        status = f"ABORTED ({r['aborted']})" if r["aborted"] else "ok"
        late = " TOO SLOW for the loop" if r["compute_ms_p99"] > 0.5 * r["period_ms"] else ""
        print(f"{name:28s} {status}: RMSE {r['ee_rmse_mm']:.2f} mm, peak {r['ee_peak_mm']:.2f} mm, "
              f"tilt {r['ori_rms_deg']:.2f} deg, max |cmd| {r['max_cmd']:.2f} rad/s, "
              f"compute p99 {r['compute_ms_p99']:.2f} ms of {r['period_ms']:.0f} ms{late}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

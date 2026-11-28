"""Identify UR's joint velocity servo from step tests (for env "velocity" mode).

Model fitted per joint (same structure as env.UREnv velocity mode):

    v_dot = clip( wv * (K * u(t - tau) - v), -a_max, a_max )

u = commanded joint velocity, v = measured joint velocity.
Parameters: bandwidth wv [rad/s], delay tau [s, multiple of the 2 ms stream
period], acceleration limit a_max [rad/s^2], static gain K (should be ~1).
Reported values use env.py's conventions, so they can be copied into
SERVO_BANDWIDTH, SERVO_DELAY_STEPS (= env_delay_steps) and SERVO_ACC_LIMIT.

Two subcommands:

  python scripts/servo_id.py plan --joint 0 --out results/servo_plan_j0.csv
      Writes a safe step-command timeline (columns t, cmd1..cmd6) for one joint:
      small velocity steps up and back down, so the net displacement is zero
      (net angle printed). scripts/hw_step_test.py plays it on the robot and
      writes the log that `fit` reads.

  python scripts/servo_id.py fit results/servo_log.csv [--out results/servo_params.json]
      Fits each joint that was excited. Log columns are read by name (500 Hz rows):
      t, cmd1..cmd6, qd1..qd6 [, q1..q6]   (rad/s; qd = measured joint velocity)
      Prints the parameters and the fit quality per joint, writes JSON.

Fit quality: NRMSE = ||v_model - v_meas||_2 / ||v_meas||_2 over the excited
segment. Below ~0.1 the model structure is adequate; above ~0.2, investigate
before using the numbers.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

DT = 0.002          # 500 Hz stream period
MAX_DELAY_STEPS = 15


def simulate(u: np.ndarray, v0: float, wv: float, delay_steps: int, a_max: float, K: float):
    """Forward-Euler at the stream period (matches the env's held commands)."""
    v = np.empty_like(u)
    v[0] = v0
    for k in range(1, len(u)):
        ud = u[k - 1 - delay_steps] if k - 1 - delay_steps >= 0 else 0.0
        a = np.clip(wv * (K * ud - v[k - 1]), -a_max, a_max)
        v[k] = v[k - 1] + DT * a
    return v


def fit_joint(u: np.ndarray, v: np.ndarray) -> dict:
    from scipy.optimize import least_squares   # imported here so `plan` runs without SciPy (lab PC)
    best = None
    for d in range(MAX_DELAY_STEPS + 1):
        def res(p):
            wv, a_max, K = p
            return simulate(u, v[0], wv, d, a_max, K) - v

        sol = least_squares(res, x0=[30.0, 20.0, 1.0],
                            bounds=([1.0, 0.5, 0.5], [500.0, 500.0, 1.5]))
        cost = float(np.sum(sol.fun**2))
        if best is None or cost < best[0]:
            best = (cost, d, sol.x)
    cost, d, (wv, a_max, K) = best
    nrmse = float(np.sqrt(cost) / max(np.linalg.norm(v), 1e-12))
    # Was the acceleration limit ever active? If the largest acceleration the
    # (unclipped) model demands stays below it, the data cannot identify it:
    # report only a lower bound instead of a meaningless number.
    v_fit = simulate(u, v[0], wv, d, np.inf, K)
    u_d = np.concatenate([np.zeros(d + 1), u[:len(u) - d - 1]])
    demand = float(np.max(np.abs(wv * (K * u_d - v_fit))))
    identified = demand > 1.05 * a_max
    # Delay convention: d counts log rows between a command and its first effect
    # in the logged velocity, which already includes one stream step of lag. The
    # simulator's SERVO_DELAY_STEPS counts from when the command is sent, so the
    # value to put in env.py is d + 1 (pinned by a test). Recheck this mapping
    # once the real recorder exists, since it depends on how rows are timestamped.
    env_steps = d + 1
    return {"wv": float(wv), "delay_s": env_steps * DT, "env_delay_steps": env_steps,
            "acc_limit": float(a_max) if identified else None,
            "acc_limit_lower_bound": None if identified else demand,
            "gain": float(K), "nrmse": nrmse}


def plan(joint: int, amps=(0.1, 0.25, 0.4), hold: float = 0.6, rest: float = 0.6):
    """Up-step, rest, down-step of equal size and duration -> zero net motion."""
    seq = [(0.0, rest)]
    for a in amps:
        seq += [(a, hold), (0.0, rest), (-a, hold), (0.0, rest)]
    t, cmd = [], []
    tk = 0.0
    for val, dur in seq:
        for _ in range(int(round(dur / DT))):
            t.append(tk)
            row = np.zeros(6)
            row[joint] = val
            cmd.append(row)
            tk += DT
    return np.array(t), np.array(cmd)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("plan")
    p1.add_argument("--joint", type=int, required=True, choices=range(6))
    p1.add_argument("--out", required=True)
    p1.add_argument("--amps", type=float, nargs="+", default=[0.1, 0.25, 0.4],
                    help="step sizes in rad/s (largest step / wv must exceed a_max to identify it)")
    p2 = sub.add_parser("fit")
    p2.add_argument("log")
    p2.add_argument("--out", default="results/servo_params.json")
    args = ap.parse_args()

    if args.cmd == "plan":
        t, cmd = plan(args.joint, amps=tuple(args.amps))
        net = float(np.sum(cmd[:, args.joint]) * DT)
        hdr = "t," + ",".join(f"cmd{i+1}" for i in range(6))
        np.savetxt(args.out, np.column_stack([t, cmd]), delimiter=",", header=hdr, comments="", fmt="%.6f")
        print(f"wrote {args.out}: {len(t)} rows ({t[-1]:.1f} s), joint {args.joint}, "
              f"peak speed {np.abs(cmd).max():.2f} rad/s, net displacement {net:.4f} rad")
        return 0

    header = pathlib.Path(args.log).read_text().splitlines()[0].strip().split(",")
    need = [f"cmd{i + 1}" for i in range(6)] + [f"qd{i + 1}" for i in range(6)]
    if not all(c in header for c in need):
        print("log needs columns cmd1..cmd6 and qd1..qd6 (extra columns, e.g. q1..q6, are fine)")
        return 2
    data = np.loadtxt(args.log, delimiter=",", skiprows=1, ndmin=2)
    cmd = data[:, [header.index(f"cmd{i + 1}") for i in range(6)]]
    qd = data[:, [header.index(f"qd{i + 1}") for i in range(6)]]
    out = {}
    for j in range(6):
        if np.abs(cmd[:, j]).max() < 1e-6:
            continue
        r = fit_joint(cmd[:, j], qd[:, j])
        out[f"joint{j}"] = r
        flag = "OK" if r["nrmse"] < 0.1 else ("CHECK" if r["nrmse"] < 0.2 else "POOR FIT")
        acc = (f"a_max={r['acc_limit']:.1f} rad/s^2" if r["acc_limit"] is not None else
               f"a_max NOT IDENTIFIED (>= {r['acc_limit_lower_bound']:.1f} rad/s^2; use bigger steps)")
        print(f"joint {j}: wv={r['wv']:.1f} rad/s  delay={1e3*r['delay_s']:.0f} ms  "
              f"{acc}  K={r['gain']:.3f}  NRMSE={r['nrmse']:.3f}  {flag}")
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2))
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
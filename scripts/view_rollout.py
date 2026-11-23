"""View one simulated run in the MuJoCo 3D viewer.

Default (live): the simulation runs inside the viewer, step by step, at real
time, with the same physics, servo, controller timing and sensor noise as
UREnv.run. You can push the arm while it tracks: double-click a link to select
it, then Ctrl + right-drag to apply a force, and watch the controller respond.
--replay: run the whole episode first, then play it back (loops until closed).

Green dots: reference TCP path. Red dots: actual TCP path. When the window is
closed, the metrics are printed and a plot shows the TCP error over time.

Examples (from the repo root, with .venv active):
  python scripts/view_rollout.py                                   # VelPID+FF, seed 0, figure8, speed 0.5
  python scripts/view_rollout.py --payload 2.0                     # with the unmodeled +2 kg payload
  python scripts/view_rollout.py --controller MPC --payload 2.0
  python scripts/view_rollout.py --task wrist --speed 0.5 --slow 2  # replay at half speed
Any controller in the gains file can be viewed; PID+g needs controllers/pid_gravity.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ur7e_bench.controllers.classical import VelocityPIDFeedforward  # noqa: E402
from ur7e_bench.env import STREAM_HZ, UREnv  # noqa: E402
from ur7e_bench.metrics import tracking_metrics  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402


def make(name: str, params: dict):
    if name == "MPC":
        from ur7e_bench.controllers.mpc import VelocityMPC
        return VelocityMPC(**params)
    if name == "NMPC":
        from ur7e_bench.controllers.nmpc import TaskSpaceNMPC
        return TaskSpaceNMPC(**params)
    if name == "PID+g":
        from ur7e_bench.controllers.pid_gravity import VelocityPIDGravity
        return VelocityPIDGravity(**params)
    return VelocityPIDFeedforward(**params)


def add_dots(scn, points, rgba, radius=0.004):
    for p in points:
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([radius, 0, 0]), np.asarray(p, float), np.eye(3).ravel(),
                            np.asarray(rgba, np.float32))
        scn.ngeom += 1


def report(r, args):
    m = tracking_metrics(r)
    print(f"EE RMSE {m['ee_rmse_mm']:.2f} mm, peak {m['ee_peak_mm']:.2f} mm, "
          f"ori RMS {m['ori_rms_deg']:.2f} deg  (payload +{args.payload:g} kg, speed {args.speed}x)")


def live(env, ctrl, ref, slow):
    """Same loop as UREnv.run (decide at ctrl.rate_hz, hold, 500 Hz stream), rendered as it runs."""
    obs = env.reset(ref.q[0])
    ctrl.reset(ref)
    n = int(round(ref.duration * STREAM_HZ))
    every = max(1, int(round(STREAM_HZ / ctrl.rate_hz)))
    dot_every = max(1, n // 250)
    site = env.model.site("tcp").id
    log = {k: [] for k in ("t", "q", "tau", "tcp", "q_ref", "tcp_ref", "tcp_R", "compute")}
    command = np.zeros(6)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        add_dots(viewer.user_scn, ref.p[:: max(1, len(ref.p) // 250)], (0.1, 0.8, 0.2, 1.0))
        t_wall0 = time.perf_counter()
        for k in range(n):
            if not viewer.is_running():
                break
            if k % every == 0:
                t0 = time.perf_counter()
                command = np.asarray(ctrl.act(obs, ref), dtype=float)
                log["compute"].append(time.perf_counter() - t0)
            tau, _ = env._stream_step(command)   # same 2 ms update UREnv.run uses
            obs = env._obs()
            d = env.data
            i = ref.index(d.time)
            for key, val in (("t", d.time), ("q", d.qpos.copy()), ("tau", tau), ("tcp", d.site_xpos[site].copy()),
                             ("q_ref", ref.q[i]), ("tcp_ref", ref.p[i]),
                             ("tcp_R", d.site_xmat[site].reshape(3, 3).copy())):
                log[key].append(val)
            if k % dot_every == 0:
                add_dots(viewer.user_scn, [d.site_xpos[site]], (0.9, 0.15, 0.15, 1.0), 0.003)
            viewer.sync()   # also applies your mouse pushes to the simulation
            wait = t_wall0 + slow * (k + 1) / STREAM_HZ - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            if not np.all(np.isfinite(d.qpos)):
                print("simulation diverged")
                break
        while viewer.is_running():   # keep the window open at the end
            viewer.sync()
            time.sleep(0.05)
    a = {k: np.array(v) for k, v in log.items()}
    return SimpleNamespace(t=a["t"], q=a["q"], q_ref=a["q_ref"], tau=a["tau"], tcp=a["tcp"],
                           tcp_ref=a["tcp_ref"], tcp_R=a["tcp_R"], tcp_R_ref=getattr(ref, "R", None),
                           saturated=np.zeros(len(a["t"]), dtype=bool), compute_s=a["compute"])


def replay(env, r, ref, slow):
    model, data = env.model, env.data
    step = max(1, len(r.t) // 250)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        add_dots(viewer.user_scn, ref.p[:: max(1, len(ref.p) // 250)], (0.1, 0.8, 0.2, 1.0))
        base = viewer.user_scn.ngeom
        while viewer.is_running():
            viewer.user_scn.ngeom = base
            t0 = time.perf_counter()
            for k in range(len(r.t)):
                if not viewer.is_running():
                    break
                data.qpos[:] = r.q[k]
                mujoco.mj_forward(model, data)
                if k % step == 0:
                    add_dots(viewer.user_scn, [r.tcp[k]], (0.9, 0.15, 0.15, 1.0), 0.003)
                viewer.sync()
                wait = t0 + slow * k / STREAM_HZ - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            time.sleep(1.0)  # pause, then loop the replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="VelPID+FF", choices=["VelPID+FF", "MPC", "NMPC", "PID+g"])
    ap.add_argument("--seed", type=int, default=0, help="tuning seed whose gains to load")
    ap.add_argument("--task", default="figure8", choices=sorted(TASKS))
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--payload", type=float, default=0.0, help="unmodeled extra payload [kg]")
    ap.add_argument("--slow", type=float, default=1.0, help="slow-down factor (2 = half speed)")
    ap.add_argument("--replay", action="store_true", help="simulate first, then replay (no live pushing)")
    args = ap.parse_args()

    sfx = "" if args.task == "figure8" else f"_{args.task}"
    gains = json.loads((ROOT / "results" / f"tuned_gains_velocity_dr{sfx}.json").read_text())
    run = next(r for r in gains["controllers"][args.controller] if r["seed"] == args.seed)
    ctrl = make(args.controller, run["best_params"])
    print(f"{args.controller} seed {args.seed}: {run['best_params']}")

    ref = TASKS[args.task](speed=args.speed)
    env = UREnv(plant=PlantParams(extra_payload_kg=args.payload), mode="velocity", sensor_noise_std=1e-4)
    if args.replay:
        r = env.run(ctrl, ref)
        report(r, args)
        replay(env, r, ref, args.slow)
    else:
        r = live(env, ctrl, ref, args.slow)
        report(r, args)
    err = np.linalg.norm(r.tcp - r.tcp_ref, axis=1) * 1e3
    plt.figure(figsize=(9, 3.5))
    plt.plot(r.t, err)
    plt.xlabel("t [s]")
    plt.ylabel("TCP error [mm]")
    plt.title(f"{args.controller} seed {args.seed}, {ref.name}, payload +{args.payload:g} kg")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

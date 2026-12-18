"""Watch a tuned controller track a task in the MuJoCo 3D viewer.

Simulates one run with the same environment, gains and noise as
evaluate_velocity.py, then replays it in a MuJoCo window with the reference path
(green) and the tool's actual path (red) drawn in. Prints the run's metrics.

    python scripts/view.py                                   # MPC, figure-8, speed 1.0
    python scripts/view.py --controller NMPC --task wrist --cost pose --speed 1.0
    python scripts/view.py --controller VelPID+FF --payload 2.0  # unmodeled +2 kg
    python scripts/view.py --controller "MPC (feasible ref)" --task wrist --cost pose
    python scripts/view.py --controller PPO --ppo-seed 0         # trained PPO policy
    python scripts/view.py --controller PPO --task wrist --cost pose --ppo-dir results/ppo_wrist_pose
    python scripts/view.py --slowmo 4 --loop                     # 4x slower, repeat
    python scripts/view.py --mode torque --controller CTC        # torque interface (simulation only)

Errors are millimetres, so they are invisible at true scale: --magnify 50 draws the
actual path 50x further from the reference than it really is (default 1 = true scale).
In the window: drag to rotate, right-drag to pan, scroll to zoom, close it to exit.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ur7e_bench.controllers.factory import NAMES, TORQUE_NAMES, make_controller as build_controller  # noqa: E402
from ur7e_bench.env import MEASURED_JOINT_NOISE_STD, UREnv  # noqa: E402
from ur7e_bench.metrics import tracking_metrics  # noqa: E402
from ur7e_bench.model import PlantParams  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

REF_RGBA = np.array([0.1, 0.7, 0.3, 1.0], dtype=np.float32)
ACT_RGBA = np.array([0.9, 0.2, 0.15, 1.0], dtype=np.float32)


def gains_file(task: str, cost: str, mode: str = "velocity") -> pathlib.Path:
    sfx = ("" if task == "figure8" else "_" + task) + ("" if cost == "position" else "_" + cost)
    return ROOT / "results" / f"tuned_gains_{mode}_dr{sfx}.json"


def make_controller(name: str, task: str, cost: str, seed_index: int, ppo_seed: int, mode: str = "velocity",
                    ppo_dir=None):
    if name in ("PPO", "PPO residual"):
        from ur7e_bench.controllers.learned import load_ppo
        return load_ppo(ppo_seed, ppo_dir, name=name, expected_task=task, expected_cost=cost)
    path = gains_file(task, cost, mode)
    if not path.exists():
        raise SystemExit(f"{path.name} not found: run scripts/tune.py --mode {mode} --dr 6 "
                         f"--task {task} --cost {cost} first")
    runs = json.loads(path.read_text())["controllers"][name]
    run = runs[min(seed_index, len(runs) - 1)]
    return build_controller(name, run["best_params"], mode=mode)


def simulate(controller, task: str, speed: float, payload: float, seed: int = 0, mode: str = "velocity"):
    ref = TASKS[task](speed=speed)
    env = UREnv(plant=PlantParams(extra_payload_kg=payload), mode=mode,
                sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=seed)
    return env, env.run(controller, ref)


def path_segments(points: np.ndarray, max_segments: int = 400) -> list[tuple[np.ndarray, np.ndarray]]:
    """Down-sample a polyline to at most max_segments (start, end) pairs for drawing."""
    idx = np.unique(np.linspace(0, len(points) - 1, max_segments + 1).round().astype(int))
    return [(points[a], points[b]) for a, b in zip(idx[:-1], idx[1:])]


def add_path(scn, segments, rgba, width=0.003):
    import mujoco
    for a, b in segments:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
        scn.ngeom += 1


def add_floor(scn, size=1.2):
    """A grey floor at z = 0 (the generated model has none)."""
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_PLANE, np.array([size, size, 0.01]),
                        np.zeros(3), np.eye(3).ravel(), np.array([0.55, 0.55, 0.55, 1.0], dtype=np.float32))
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="velocity", choices=("velocity", "torque"),
                    help="interface (torque = direct_torque, simulation only)")
    ap.add_argument("--controller", default="MPC", choices=sorted(set(NAMES + TORQUE_NAMES)) + ["PPO", "PPO residual"])
    ap.add_argument("--task", default="figure8", choices=sorted(TASKS))
    ap.add_argument("--cost", default="position", choices=("position", "pose"),
                    help="which tuning's gains to use")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--payload", type=float, default=0.0, help="unmodeled extra payload, kg")
    ap.add_argument("--tuning-seed", type=int, default=0, help="which tuning seed's gains (0, 1, 2)")
    ap.add_argument("--ppo-seed", type=int, default=0)
    ap.add_argument("--ppo-dir", type=pathlib.Path, default=None,
                    help="folder with ppo_seed<N>.zip (default results/; e.g. results/ppo_wrist_pose)")
    ap.add_argument("--slowmo", type=float, default=1.0, help="replay this many times slower")
    ap.add_argument("--magnify", type=float, default=1.0, help="exaggerate the drawn tracking error")
    ap.add_argument("--loop", action="store_true", help="replay until the window is closed")
    args = ap.parse_args()

    ctrl = make_controller(args.controller, args.task, args.cost, args.tuning_seed, args.ppo_seed, args.mode,
                           args.ppo_dir)
    if getattr(ctrl, "output", args.mode) != args.mode:   # a policy runs only on the interface it was trained on
        raise SystemExit(f"{args.controller} was trained on the {ctrl.output} interface; use --mode {ctrl.output}")
    env, r = simulate(ctrl, args.task, args.speed, args.payload, mode=args.mode)
    if r.failed:
        print(f"episode ended early at t = {r.t[-1]:.2f} s: {r.failure_reason} (shared failure rule; "
              f"joint_speed_limit = the robot's protective stop)")
    m = tracking_metrics(r)
    print(f"{args.controller} on {args.task} at {args.speed}x, payload +{args.payload} kg: "
          f"position RMSE (L2) {m['ee_rmse_mm']:.2f} mm, peak {m['ee_peak_mm']:.2f} mm, "
          f"orientation RMS {m.get('ori_rms_deg', float('nan')):.2f} deg")

    import mujoco
    import mujoco.viewer
    actual = r.tcp_ref + args.magnify * (r.tcp - r.tcp_ref)
    ref_segs, act_segs = path_segments(r.tcp_ref), path_segments(actual)
    dt = float(np.median(np.diff(r.t)))
    stride = max(1, int(round((1 / 60) / (dt * args.slowmo))))    # draw about 60 frames per second
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = r.tcp_ref.mean(axis=0)
        viewer.cam.distance = 1.6
        while viewer.is_running():
            for k in range(0, len(r.t), stride):
                if not viewer.is_running():
                    break
                t_wall = time.perf_counter()
                env.data.qpos[:] = r.q[k]
                mujoco.mj_forward(env.model, env.data)
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    add_floor(viewer.user_scn)
                    add_path(viewer.user_scn, ref_segs, REF_RGBA)
                    add_path(viewer.user_scn, act_segs[: max(1, int(len(act_segs) * k / len(r.t)))], ACT_RGBA)
                viewer.sync()
                time.sleep(max(0.0, dt * stride * args.slowmo - (time.perf_counter() - t_wall)))
            if not args.loop:
                while viewer.is_running():      # keep the final frame until the window closes
                    time.sleep(0.05)
    return 0


if __name__ == "__main__":
    sys.exit(main())

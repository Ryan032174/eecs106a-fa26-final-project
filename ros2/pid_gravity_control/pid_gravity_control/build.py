"""ROS-free pieces of the hardware node: building controllers and scoring a logged run.

Kept out of hardware_node.py (which needs rclpy) so scripts/hw_rehearse.py can run the
exact same code path against the simulator on a laptop or in the lab container.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

POLICY_NAMES = ("PPO", "PPO residual")
TWO_PI = 2.0 * np.pi


NO_WRAP_JOINTS = [2]        # elbow: limited to +-pi on the UR, never on another branch
WRAP_SNAP = np.pi / 2       # only shift a joint by whole turns if it then lies within this of the start


def branch_offsets(q_meas, q_start):
    """Whole turns (2*pi*k per joint) between the measured joint angles and the reference start.

    The lab tuck pose has the base at HOME_Q + 2*pi: the same physical angle on another branch.
    The node subtracts these offsets from every joint reading (and adds them back to the
    move-to-start target), so every controller, including PPO and PPO residual (which observe
    absolute joint angles), sees exactly the numbers it saw in simulation, and the base never
    unwinds. Returns (offsets, max |remaining distance| to the start after removing them).
    A joint gets a whole-turn offset only when that leaves it within WRAP_SNAP rad of the start:
    near pi away (e.g. the elbow and wrist 2 at the lab tuck pose) the rounding is ambiguous and
    the reading is left as it is. The elbow never gets one: on the UR it cannot turn past +-pi,
    so it is never on another branch. The node refuses live runs unless the arm is already near
    the start, so the remaining distance there is small either way.
    """
    q_meas, q_start = np.asarray(q_meas, float), np.asarray(q_start, float)
    k = np.round((q_meas - q_start) / TWO_PI)
    k[NO_WRAP_JOINTS] = 0.0
    k[np.abs(q_meas - TWO_PI * k - q_start) > WRAP_SNAP] = 0.0
    offsets = TWO_PI * k
    return offsets, float(np.max(np.abs(q_meas - offsets - q_start)))


def _has_tuned_entry(gains_file: str, name: str, seed: int) -> bool:
    if not gains_file or not Path(gains_file).expanduser().is_file():
        return False
    runs = json.loads(Path(gains_file).expanduser().read_text()).get("controllers", {}).get(name, [])
    return any(r.get("seed") == seed for r in runs)


def make_controller(name: str, gains_file: str, seed: int, pid_params: dict, rate_hz: float, log,
                    policy_file: str = ""):
    """PPO / PPO residual from an exported .npz (policy_file, NumPy only), any velocity controller
    of the benchmark factory from gains_file (incl. "(feasible ref)" and PID+ModelFF), or the
    original PID+g / VelPID+FF / MPC / NMPC path."""
    if name in POLICY_NAMES:
        from ur7e_bench.controllers.numpy_policy import load_policy_npz
        from ur7e_bench.policy_interface import CONTROL_HZ
        if not policy_file or not Path(policy_file).expanduser().is_file():
            raise ValueError(f"{name} needs -p policy_file:=<exported .npz> (scripts/export_policy.py)")
        ctrl = load_policy_npz(Path(policy_file).expanduser(), name=name, base_rate_hz=rate_hz)
        if getattr(ctrl, "output", "velocity") != "velocity":
            raise ValueError(f"{policy_file} is a {ctrl.output}-interface policy; the node sends velocity commands")
        cfg = ctrl.benchmark_config
        if name in POLICY_NAMES and abs(rate_hz / CONTROL_HZ - round(rate_hz / CONTROL_HZ)) > 1e-9:
            raise ValueError(f"PPO decides at {CONTROL_HZ:.0f} Hz: use a loop rate that is a multiple "
                             f"(e.g. -p rate_hz:=100.0), not {rate_hz:.0f} Hz")
        log.info(f"{name}: {policy_file} (task {cfg['task']}/{cfg['cost']}, seed {cfg['seed']}"
                 + (f", base {cfg['residual_base']} re-rated to {rate_hz:.0f} Hz" if cfg.get("residual_base") else "")
                 + ")")
        return ctrl

    from ur7e_bench.controllers.factory import LIMITED, NAMES as FACTORY_NAMES
    if name in ("MPC", "NMPC"):
        raise ValueError(f"plain {name} is not supported on the node (its original path keeps the "
                         f"simulation dt/horizon); use \"MPC (feasible ref)\", which is the benchmarked one")
    # PID+g / VelPID+FF with tuned gains go through the factory too, so they get the shared
    # ServoLimiter exactly as in the simulation benchmark. Without a tuned entry, PID+g falls
    # back to the original path with gains from ROS parameters. Plain MPC / NMPC keep the
    # original path (same classes; their rate is only checked, not overridden).
    if name in FACTORY_NAMES and (name not in ("PID+g", "VelPID+FF", "MPC", "NMPC")
                                  or (name in LIMITED and _has_tuned_entry(gains_file, name, seed))):
        import inspect
        from ur7e_bench.controllers.factory import CLASSES, make_controller as factory_make
        if not gains_file or not Path(gains_file).expanduser().is_file():
            raise ValueError(f"{name} needs -p gains_file:=<results/tuned_gains_velocity_dr*.json>")
        runs = json.loads(Path(gains_file).expanduser().read_text()).get("controllers", {}).get(name, [])
        match = [r for r in runs if r.get("seed") == seed]
        if not match:
            raise ValueError(f"{name} seed {seed} not in {gains_file}")
        params = dict(match[0]["best_params"])
        base = name.replace(" (feasible ref)", "")
        if "rate_hz" in inspect.signature(CLASSES[base]).parameters:
            default = inspect.signature(CLASSES[base]).parameters["rate_hz"].default
            tuned = float(params.get("rate_hz", default))
            if abs(tuned - rate_hz) > 1e-6:
                log.warn(f"{name} was tuned at {tuned:.0f} Hz; running it at the loop rate {rate_hz:.0f} Hz")
            params["rate_hz"] = rate_hz
        log.info(f"{name}: tuned gains from {gains_file} (seed {seed}): {params}")
        return factory_make(name, params)

    from ur7e_bench.controllers.classical import VelocityPIDFeedforward
    from ur7e_bench.controllers.pid_gravity import VelocityPIDGravity

    makers = {"PID+g": VelocityPIDGravity, "VelPID+FF": VelocityPIDFeedforward}
    if name == "MPC":
        from ur7e_bench.controllers.mpc import VelocityMPC
        makers["MPC"] = VelocityMPC
    elif name == "NMPC":
        from ur7e_bench.controllers.nmpc import TaskSpaceNMPC
        makers["NMPC"] = TaskSpaceNMPC
    if name not in makers:
        raise ValueError(f"unknown controller {name!r}")

    if gains_file and not Path(gains_file).expanduser().is_file():
        # a mistyped path (or an unset UR7E_BENCH_ROOT) must not quietly run untuned gains
        raise ValueError(f"gains_file {gains_file} not found (is UR7E_BENCH_ROOT set?)")
    params = {}
    if gains_file and Path(gains_file).expanduser().is_file():
        tuned = json.loads(Path(gains_file).expanduser().read_text())
        runs = tuned.get("controllers", {}).get(name, [])
        match = [r for r in runs if r.get("seed") == seed]
        if match:
            params = dict(match[0]["best_params"])
            log.info(f"{name}: tuned gains from {gains_file} (seed {seed}): {params}")
    if name == "PID+g" and not params:
        params = dict(pid_params)
        log.warn(f"PID+g: gains from ROS parameters {params}, without the shared servo limiter: this is "
                 "NOT the benchmarked PID+g (pass -p gains_file:=<results/tuned_gains_velocity_dr.json>)")
    if name == "PID+g":
        params["rate_hz"] = rate_hz
    ctrl = makers[name](**params)
    if ctrl.rate_hz > rate_hz + 1e-6:
        log.warn(f"{name} decides at {ctrl.rate_hz:.0f} Hz in sim but the node runs at {rate_hz:.0f} Hz: "
                 "the tuned gains were not tuned for this rate. Re-tune at the hardware rate first.")
    return ctrl


def hardware_metrics(data: dict, ref, controller: str, rate_hz: float) -> dict:
    """The benchmark's own tracking_metrics, on the logged hardware run.
    TCP poses come from the nominal model's forward kinematics of the measured q.
    Only samples up to ref.duration are scored (the simulation stops there; the node's
    1 s hold at the end is logged but not scored)."""
    import mujoco

    from ur7e_bench.metrics import tracking_metrics
    from ur7e_bench.model import NOMINAL, build_model

    keep = np.asarray(data["t"]) <= ref.duration + 1e-9
    data = {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == len(keep) else v) for k, v in data.items()}
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    sid = m.site("tcp").id
    tcp, tcp_R = [], []
    for q in data["q"]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        tcp.append(d.site_xpos[sid].copy())
        tcp_R.append(d.site_xmat[sid].reshape(3, 3).copy())
    r = SimpleNamespace(
        t=data["t"], q=data["q"], q_ref=data["q_ref"], tcp=np.array(tcp),
        tcp_ref=np.array([ref.p[ref.index(t)] for t in data["t"]]),
        tcp_R=np.array(tcp_R), tcp_R_ref=getattr(ref, "R", None),
        tau=data["cmd"],  # velocity commands: "effort" columns are in rad/s here
        saturated=np.zeros(len(data["t"]), dtype=bool),
        compute_s=data["compute_s"][data["compute_s"] > 0] if np.any(data["compute_s"] > 0) else np.zeros(1),
        controller=controller, mode="velocity", rate_hz=rate_hz,
    )
    return tracking_metrics(r)



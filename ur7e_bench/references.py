"""Reference trajectories shared by every controller.

Task-space paths (end-effector position, fixed tool orientation) are converted
offline to joint references q_ref, qd_ref, qdd_ref with damped-least-squares IK,
so all controllers - classical or learned - receive identical joint references
and an identical preview of the future.

Tasks (TASKS below):
* circle  - 5 cm radius in world y-z, two full turns with smooth speed ramps.
* figure8 - figure-8 in the x-z plane; joint reference always within the speed limits.
* figure8_tuck - the same figure-8 (same size, timing and fixed tool-down orientation) around
            the TCP at the lab tuck pose (model.TUCK_Q) instead of HOME_Q: on the arm it
            starts where the arm already rests, so no staged move from tuck is needed.
* wrist   - the HARD task: a straight 10 cm sweep near the wrist singularity
            (wrist_2 close to 0). The tool moves at a modest speed (~0.3 m/s peak at
            speed 1.0), but the IK joint reference for wrist_1/wrist_3 exceeds the
            180 deg/s limit, so no controller can follow it exactly: each must trade
            position error, orientation error and joint limits. This is where a
            task-space controller (NMPC) can differ from joint-space ones.

Every reference starts AND ends at rest (quintic speed ramps at both ends), so
tracking error reflects control, not an impossible initial condition or a
reference that freezes while the arm is still moving.
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from .model import HOME_Q, NOMINAL, TUCK_Q, VELOCITY_LIMITS, build_model

REF_DT = 0.001  # reference sampled at the physics rate
CIRCLE_CONFIG = dict(radius_m=0.05, base_period_s=2.0, plane="yz", n_periods=2.0, ramp_s=1.0)


@dataclasses.dataclass
class Reference:
    t: np.ndarray        # (N,)
    q: np.ndarray        # (N, 6) joint positions
    qd: np.ndarray       # (N, 6)
    qdd: np.ndarray      # (N, 6)
    p: np.ndarray        # (N, 3) TCP position (task-space target)
    name: str = ""
    R: np.ndarray | None = None  # (3, 3) target TCP orientation (held fixed along the path)

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def index(self, t: float) -> int:
        return int(np.clip(round(t / REF_DT), 0, len(self.t) - 1))

    def at(self, t: float):
        i = self.index(t)
        return self.q[i], self.qd[i], self.qdd[i]

    def preview(self, t: float, horizon: int, step: float):
        """Next `horizon` reference points spaced by `step` seconds:
        returns (H, 6) q and qd. Same preview for every controller."""
        idx = [self.index(t + (k + 1) * step) for k in range(horizon)]
        return self.q[idx], self.qd[idx]


def _ramp(t: np.ndarray, t_ramp: float) -> np.ndarray:
    """Quintic 0 -> 1 speed ramp with zero slope at both ends."""
    s = np.clip(t / t_ramp, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _phase(t: np.ndarray, period: float, t_ramp: float) -> np.ndarray:
    t_end = t[-1]
    rate = 2 * np.pi / period * _ramp(t, t_ramp) * _ramp(t_end - t, t_ramp)
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])


def solve_ik(model, data, site_id, p_targets, R_target, q0, iters=50, tol=1e-10):
    """Sequential DLS IK, warm-started from the previous sample."""
    n = len(p_targets)
    Q = np.zeros((n, model.nq))
    q = q0.copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    lam = 1e-4
    for k in range(n):
        for _ in range(iters):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            ep = p_targets[k] - data.site_xpos[site_id]
            R = data.site_xmat[site_id].reshape(3, 3)
            # orientation error (axis-angle of R_target R^T)
            Re = R_target @ R.T
            er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            err = np.concatenate([ep, er])
            if err @ err < tol**2:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
            J = np.vstack([jacp, jacr])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
            q = q + dq
        else:
            raise RuntimeError(f"IK did not converge at sample {k}: |err|={np.linalg.norm(err):.2e}")
        Q[k] = q
    return Q


def figure_eight(
    speed: float = 1.0,
    base_period: float = 1.6,
    amp_x: float = 0.15,
    amp_z: float = 0.08,
    n_periods: float = 2.0,
    t_ramp: float = 1.0,
    q_start: np.ndarray = HOME_Q,
    name: str = "figure8",
) -> Reference:
    """Figure-8 (1:2 Lissajous) in the world x-z plane around the TCP position
    at q_start, with the tool orientation held fixed.

    speed scales the path rate: period = base_period / speed. speed = 1.0 is
    chosen so the peak joint speed stays below the 180 deg/s limit (checked).
    """
    period = base_period / speed
    duration = 2 * t_ramp + n_periods * period  # ramp up, n periods, ramp down
    t = np.arange(0.0, duration + REF_DT / 2, REF_DT)
    th = _phase(t, period, t_ramp)

    model = build_model(NOMINAL)
    data = mujoco.MjData(model)
    sid = model.site("tcp").id
    data.qpos[:] = q_start
    mujoco.mj_forward(model, data)
    c = data.site_xpos[sid].copy()
    R0 = data.site_xmat[sid].reshape(3, 3).copy()

    p = np.stack(
        [c[0] + amp_x * np.sin(th), np.full_like(th, c[1]), c[2] + amp_z * np.sin(2 * th)],
        axis=1,
    )
    Q = solve_ik(model, data, sid, p, R0, q_start)
    qd = np.gradient(Q, REF_DT, axis=0)
    qdd = np.gradient(qd, REF_DT, axis=0)
    qd[0] = qd[-1] = 0.0
    qdd[0] = qdd[-1] = 0.0
    ref = Reference(t=t, q=Q, qd=qd, qdd=qdd, p=p, name=f"{name}_x{speed:g}", R=R0)
    peak = np.abs(qd).max(axis=0)
    if np.any(peak > VELOCITY_LIMITS):
        raise ValueError(f"speed {speed}: joint speed limit exceeded {peak}")
    return ref


def figure_eight_tuck(speed: float = 1.0) -> Reference:
    """The benchmark figure-8 (same amplitudes, period, ramps) around the TCP at the lab tuck
    pose TUCK_Q. The tool points down there as at HOME_Q; the TCP is on the other side of the
    base (y = -0.62 m instead of +0.49 m) with the elbow on the other branch. Starts at rest at
    TUCK_Q and, like figure8, ends at rest 14.5 cm along x from its start (the speed ramps shorten
    the total phase), about 0.21 rad from TUCK_Q in joint space. Name: figure8_tuck_x<speed>."""
    return figure_eight(speed=speed, q_start=TUCK_Q, name="figure8_tuck")


def wrist_sweep(
    speed: float = 1.0,
    base_period: float = 2.0,
    amp: float = 0.10,
    wrist2: float = -0.15,
    n_periods: float = 1.0,
    t_ramp: float = 1.0,
) -> Reference:
    """HARD task: back-and-forth sweep along world x close to the wrist singularity.

    Starts from HOME_Q with wrist_2 set to `wrist2` rad (singular at 0); the tool
    orientation is held fixed. speed scales the path rate (period = base_period / speed).
    Unlike figure_eight, the joint reference is ALLOWED to exceed the speed limits
    (that is the point of the task); the excess is stored in the attribute
    `limit_ratio` = peak |qd_ref| / limit over joints.
    """
    q_start = HOME_Q.copy()
    q_start[4] = wrist2
    period = base_period / speed
    duration = 2 * t_ramp + n_periods * period
    t = np.arange(0.0, duration + REF_DT / 2, REF_DT)
    th = _phase(t, period, t_ramp)

    model = build_model(NOMINAL)
    data = mujoco.MjData(model)
    sid = model.site("tcp").id
    data.qpos[:] = q_start
    mujoco.mj_forward(model, data)
    c = data.site_xpos[sid].copy()
    R0 = data.site_xmat[sid].reshape(3, 3).copy()

    p = c + amp * np.sin(th)[:, None] * np.array([1.0, 0.0, 0.0])
    Q = solve_ik(model, data, sid, p, R0, q_start)
    qd = np.gradient(Q, REF_DT, axis=0)
    qdd = np.gradient(qd, REF_DT, axis=0)
    qd[0] = qd[-1] = 0.0
    qdd[0] = qdd[-1] = 0.0
    ref = Reference(t=t, q=Q, qd=qd, qdd=qdd, p=p, name=f"wrist_x{speed:g}", R=R0)
    ref.limit_ratio = float((np.abs(qd).max(axis=0) / VELOCITY_LIMITS).max())
    return ref


def circle(speed: float = 1.0) -> Reference:
    """Closed, fixed-orientation circle using the shared CircleTrajectory primitive.

    The documented CIRCLE_CONFIG is shared by training, validation and evaluation.
    speed scales the cruise rate. Every episode starts/ends at rest at HOME_Q.
    """
    from scripts.trajectories import CircleTrajectory

    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("circle speed must be finite and positive")
    model = build_model(NOMINAL)
    data = mujoco.MjData(model)
    sid = model.site("tcp").id
    data.qpos[:] = HOME_Q
    mujoco.mj_forward(model, data)
    T = np.eye(4)
    T[:3, :3] = data.site_xmat[sid].reshape(3, 3)
    T[:3, 3] = data.site_xpos[sid]
    path = CircleTrajectory(T, radius=CIRCLE_CONFIG["radius_m"],
                            period=CIRCLE_CONFIG["base_period_s"] / speed, plane=CIRCLE_CONFIG["plane"])
    t, p, _ = path.rest_to_rest(CIRCLE_CONFIG["n_periods"], CIRCLE_CONFIG["ramp_s"], REF_DT)
    Q = solve_ik(model, data, sid, p, T[:3, :3], HOME_Q)
    qd = np.gradient(Q, REF_DT, axis=0)
    qdd = np.gradient(qd, REF_DT, axis=0)
    qd[[0, -1]] = 0.0
    qdd[[0, -1]] = 0.0
    peak = np.abs(qd).max(axis=0)
    if np.any(peak > VELOCITY_LIMITS):
        raise ValueError(f"circle speed {speed}: joint reference exceeds speed limits {peak}")
    return Reference(t=t, q=Q, qd=qd, qdd=qdd, p=p, name=f"circle_x{speed:g}", R=T[:3, :3].copy())


TASKS = {"circle": circle, "figure8": figure_eight, "figure8_tuck": figure_eight_tuck, "wrist": wrist_sweep}


def feasible_joint_reference(ref: Reference, w_ori: float = 0.01, vel_limit: float | np.ndarray = None,
                             acc_limit: float = 40.0, k_track: float = 50.0) -> Reference:
    """Joint reference that respects joint speed and acceleration limits while staying
    as close as possible to the task-space path (the "properly applied" input for
    joint-space controllers on tasks whose IK reference is infeasible).

    Offline, step by step at the reference rate, it solves a bounded least-squares
    problem for the joint velocity qdot:

        min || Jp qdot - (pdot_ref + k (p_ref - p)) ||_2^2 + w_ori || Jr qdot - k e_R ||_2^2
            + 1e-6 || qdot ||_2^2
        s.t. |qdot_i| <= vel_limit_i,  |qdot_i - qdot_prev_i| <= acc_limit * dt

    with Jp, Jr the TCP position/rotation Jacobians of the nominal model and e_R the
    orientation error (axis-angle, world frame). w_ori trades orientation against
    position (units: m^2 per rad^2). Uses only the reference (known in advance, as the
    IK reference already is); the task, its timing and the evaluation are unchanged.
    Returns a copy of ref with q, qd, qdd replaced.
    """
    from scipy.optimize import lsq_linear

    model = build_model(NOMINAL)
    data = mujoco.MjData(model)
    sid = model.site("tcp").id
    dt = float(ref.t[1] - ref.t[0])
    vlim = np.broadcast_to(VELOCITY_LIMITS * 0.95 if vel_limit is None else vel_limit, (6,)).astype(float)
    pdot = np.gradient(ref.p, dt, axis=0)
    R_ref = ref.R
    q = ref.q[0].copy()
    qd_prev = np.zeros(6)
    Q = np.empty_like(ref.q)
    QD = np.empty_like(ref.q)
    jp, jr = np.zeros((3, 6)), np.zeros((3, 6))
    sw = np.sqrt(w_ori)
    for k in range(len(ref.t)):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        p = data.site_xpos[sid]
        target_v = pdot[k] + k_track * (ref.p[k] - p)
        A = [jp]
        b = [target_v]
        if R_ref is not None and w_ori > 0:
            R = data.site_xmat[sid].reshape(3, 3)
            E = R_ref @ R.T
            angle = np.arccos(np.clip((np.trace(E) - 1) / 2, -1.0, 1.0))
            axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            e_rot = axis * (0.5 if angle < 1e-6 else angle / (2 * np.sin(angle)))
            A.append(sw * jr)
            b.append(sw * k_track * e_rot)
        A.append(1e-3 * np.eye(6))
        b.append(np.zeros(6))
        lo = np.maximum(-vlim, qd_prev - acc_limit * dt)
        hi = np.minimum(vlim, qd_prev + acc_limit * dt)
        qd = lsq_linear(np.vstack(A), np.concatenate(b), bounds=(lo, hi), method="bvls").x
        Q[k], QD[k] = q, qd
        q = q + dt * qd
        qd_prev = qd
    QDD = np.gradient(QD, dt, axis=0)
    out = dataclasses.replace(ref, q=Q, qd=QD, qdd=QDD, name=ref.name + "_feasible")
    out.limit_ratio = float((np.abs(QD).max(axis=0) / VELOCITY_LIMITS).max())
    return out

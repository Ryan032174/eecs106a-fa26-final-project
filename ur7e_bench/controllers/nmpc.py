"""Task-space nonlinear MPC on the velocity interface (real-time iteration).

Same servo model, constraints, horizon, preview and offset-free disturbance
estimate as controllers.mpc.VelocityMPC. Only the cost changes: instead of
joint-reference errors it penalizes the END-EFFECTOR error directly, through the
arm's nonlinear forward kinematics (that is the "N"):

    min  sum_{k=1..N}  w_p ||p(q_k) - p_ref,k||_2^2 + w_r ||e_R(q_k)||_2^2
                       + w_v ||v_k - qd_ref,k||_2^2
       + sum_{k=0..N-1} w_du ||u_k - u_(k-1)||_2^2
    s.t. the same speed and servo-acceleration limits as VelocityMPC

p(q) is the TCP position and e_R(q) the orientation error (axis-angle vector of
R(q) R_ref^T, world frame); targets p_ref,k and R_ref,k are the forward
kinematics of the shared joint references q_ref,k, so both MPCs aim at the same
motion. Solved with one Gauss-Newton step per control period (real-time
iteration, RTI): the kinematics are linearized around the trajectory predicted
from the previous solution (shifted by one step), then one QP is solved with
OSQP. Kinematics come from the NOMINAL MuJoCo model only.
"""
from __future__ import annotations

import mujoco
import numpy as np
import osqp
import scipy.sparse as sp

from ..model import NOMINAL, build_model
from .mpc import N_JOINTS, VelocityMPC


def _rot_err(R: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Axis-angle-like error of R R_ref^T (small-angle vee), world frame."""
    E = R @ R_ref.T
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


class TaskSpaceNMPC(VelocityMPC):
    def __init__(self, w_p: float = 1.0, w_r: float = 1e-2, w_v: float = 1e-3,
                 w_du: float = 1e-4, dist_gain: float = 0.2, name: str = "NMPC", **kw):
        self.w_p, self.w_r = w_p, w_r
        super().__init__(w_q=0.0, w_v=w_v, w_du=w_du, dist_gain=dist_gain, name=name, **kw)
        self.m = build_model(NOMINAL)
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("tcp").id
        self._jp = np.zeros((3, self.m.nv))
        self._jr = np.zeros((3, self.m.nv))
        N = self.N
        # Map U (joint-major: j*N + m) to stacked joint positions/velocities (k-major: k*6 + j).
        self.Gq = np.zeros((6 * N, 6 * N))
        self.Gv = np.zeros((6 * N, 6 * N))
        for j in range(N_JOINTS):
            for k in range(N):
                self.Gq[k * 6 + j, j * N:(j + 1) * N] = self.Gam_q[k]
                self.Gv[k * 6 + j, j * N:(j + 1) * N] = self.Gam_v[k]
        Dj = self.D
        self.Dfull = np.kron(np.eye(N_JOINTS), Dj)
        n = 6 * N
        r, c = np.triu_indices(n)
        self._pr, self._pc = r, c

    def _fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
        return (self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy(),
                self._jp.copy(), self._jr.copy())

    def _P_csc(self, P):
        n = P.shape[0]
        return sp.csc_matrix((P[self._pr, self._pc], (self._pr, self._pc)), shape=(n, n))

    def reset(self, ref):
        super().reset(ref)                                 # offset state, fail count, base solver
        n = self.N * N_JOINTS
        P0 = np.eye(n)                                     # dense upper-triangular sparsity pattern
        self.solver = osqp.OSQP()
        m = self._A1_rows * N_JOINTS
        self.solver.setup(P=self._P_csc(P0), q=np.zeros(n), A=self.A, l=-np.ones(m), u=np.ones(m),
                          verbose=False, warm_starting=True, polishing=False,
                          eps_abs=1e-6, eps_rel=1e-6, max_iter=4000)
        self.U_prev = None

    def act(self, obs, ref):
        N = self.N
        self._update_offset(obs.q, obs.qd)
        q_ref, qd_ref = ref.preview(obs.t, N, self.dt)           # (N, 6)
        ones = np.ones(N)
        # Free response (no control) incl. disturbance offset, stacked k-major.
        q_free = np.zeros(6 * N)
        v_free_k = np.zeros(6 * N)
        lo, hi = [], []
        da = self.acc_limit / self.wv
        for j in range(N_JOINTS):
            x0 = np.array([obs.q[j], obs.qd[j]])
            dj = self.delta[j] * ones
            qf = self.Phi_q @ x0 + self.Gam_q @ dj
            vf = self.Phi_v @ x0 + self.Gam_v @ dj
            q_free[j::6] = qf
            v_free_k[j::6] = vf
            v_free = self.Phi_v0 @ x0 + self.Sv @ dj
            lo.append(np.concatenate([-self.vel_limit * ones, -da + v_free - dj]))
            hi.append(np.concatenate([self.vel_limit * ones, da + v_free - dj]))

        # Linearization trajectory: previous solution shifted by one step (RTI warm start).
        if self.U_prev is None:
            U_lin = np.concatenate([qd_ref[:, j] for j in range(N_JOINTS)])
        else:
            Up = self.U_prev.reshape(N_JOINTS, N)
            U_lin = np.concatenate([np.append(Up[j, 1:], Up[j, -1]) for j in range(N_JOINTS)])
        q_bar = q_free + self.Gq @ U_lin

        sp_, sr = np.sqrt(self.w_p), np.sqrt(self.w_r)
        M = np.zeros((6 * N, 6 * N))
        cvec = np.zeros(6 * N)
        for k in range(N):
            qk = q_bar[k * 6:(k + 1) * 6]
            p, R, Jp, Jr = self._fk(qk)
            p_ref, R_ref, _, _ = self._fk(q_ref[k])
            Ak = np.vstack([sp_ * Jp, sr * Jr])                    # (6, 6)
            bk = np.concatenate([sp_ * (p - p_ref), sr * _rot_err(R, R_ref)])
            rows = slice(k * 6, (k + 1) * 6)
            M[rows] = Ak @ self.Gq[rows]                           # d residual / dU
            cvec[rows] = bk + Ak @ (q_free[rows] - qk)             # residual at U = 0

        vr = qd_ref.reshape(-1)                                     # k-major
        d = np.zeros(6 * N)
        d[0::N] = self.u_prev                                       # u_(-1) per joint (joint-major)
        P = 2 * (M.T @ M + self.w_v * self.Gv.T @ self.Gv + self.w_du * self.Dfull.T @ self.Dfull)
        qv = 2 * (M.T @ cvec + self.w_v * self.Gv.T @ (v_free_k - vr) - self.w_du * self.Dfull.T @ d)
        P += 1e-9 * np.eye(P.shape[0])                              # keep strictly convex
        self.solver.update(Px=self._P_csc(P).data, q=qv,
                           l=np.concatenate(lo), u=np.concatenate(hi))
        res = self.solver.solve(raise_error=False)
        if res.info.status_val not in (1, 2):
            self.fail_count += 1
            u0 = np.clip(qd_ref[0], -self.vel_limit, self.vel_limit)
            self.U_prev = None
        else:
            self.U_prev = res.x.copy()
            u0 = res.x.reshape(N_JOINTS, N)[:, 0]
        self.u_prev = u0
        return u0
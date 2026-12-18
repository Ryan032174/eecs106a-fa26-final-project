"""Model predictive control on the torque interface (UR direct_torque, simulation only).

Both controllers optimize joint ACCELERATIONS a_k over the horizon and send the
gravity-free torque that produces a_0 through the nominal inverse dynamics,

    tau_cmd = M(q) a_0 + c(q, qd)        (the robot / env adds gravity g(q)),

so the prediction model is exact for the nominal arm: per joint a double integrator

    q_(k+1) = q_k + dt v_k + dt^2/2 (a_k + delta),   v_(k+1) = v_k + dt (a_k + delta)

(torque held for one controller period, so the acceleration is held too). This
is the standard way MPC is put on a torque-controlled arm (inverse-dynamics /
feedback-linearized MPC). It is the receding-horizon, constrained version of
computed torque: CTC uses the same M(q) a + c(q, qd) law with a fixed PD for a.

Constraints, per step k = 0..N-1 of the horizon:
    |v_(k+1)| <= SPEED_MARGIN * joint speed limit (the robot protective-stops above it)
    |M(q_k) a_k + c(q_k, v_k) + g(q_k)| <= TORQUE_MARGIN * torque limit
(the robot clips the TOTAL torque incl. gravity, so the bound is on that).

Cost (joint space, TorqueMPC):
    sum_k  w_q ||q_k - q_ref,k||^2 + w_v ||v_k - qd_ref,k||^2 + w_a ||a_k - qdd_ref,k||^2
TorqueNMPC replaces the joint-position term by the end-effector pose error through
the nonlinear forward kinematics, exactly like the velocity-interface NMPC.

Linearization:
* TorqueMPC freezes M, c, g at the current state for the whole horizon
  (one mj_forward per step; the QP is then linear in a).
* TorqueNMPC is a real-time iteration: one Gauss-Newton QP per period around the
  previous solution shifted by one step; kinematics, M, c and g are evaluated at
  every predicted state of that trajectory.

Offset-free (as in the velocity MPC): a per-joint acceleration offset delta is
estimated from the one-step velocity prediction error,
    delta <- delta + dist_gain * (v_meas - v_pred) / dt,
which absorbs unknown payload, friction and inertia errors (integral action).
Only the NOMINAL model is used.
"""
from __future__ import annotations

import mujoco
import numpy as np
import osqp
import scipy.sparse as sp

from ..model import TORQUE_LIMITS, VELOCITY_LIMITS, nominal_model
from .base import Controller
from .mpc import _condense
from .nmpc import _rot_err

N_JOINTS = 6
TORQUE_MARGIN = 0.95
SPEED_MARGIN = 0.95


class _Pattern:
    """Fixed-sparsity matrix whose values change every step (OSQP updates data in CSC order)."""

    def __init__(self, rows, cols, shape):
        self.rows, self.cols, self.shape = np.asarray(rows), np.asarray(cols), shape
        tag = sp.csc_matrix((np.arange(1, len(rows) + 1, dtype=float), (self.rows, self.cols)), shape=shape)
        self.order = tag.data.astype(int) - 1      # CSC position -> entry index
        self.indices, self.indptr = tag.indices, tag.indptr

    def csc(self, vals):
        return sp.csc_matrix((np.asarray(vals)[self.order], self.indices, self.indptr), shape=self.shape)

    def data(self, vals):
        return np.asarray(vals)[self.order]


class TorqueMPC(Controller):
    output = "torque"

    def __init__(self, horizon: int = 20, rate_hz: float = 100.0, w_q: float = 1.0,
                 w_v: float = 1e-3, w_a: float = 1e-6, dist_gain: float = 0.2,
                 vel_limit=None, name: str = "MPC"):
        self.N, self.rate_hz, self.name = int(horizon), float(rate_hz), name
        self.dt = 1.0 / self.rate_hz
        self.w_q, self.w_v, self.w_a, self.dist_gain = w_q, w_v, w_a, dist_gain
        # 5 % below the protective-stop speed: the constraint holds only at the decision
        # instants and on the nominal model (the same margin the feasible planner uses)
        self.vel_limit = np.asarray(SPEED_MARGIN * VELOCITY_LIMITS if vel_limit is None else vel_limit, float)
        self.tau_max = TORQUE_MARGIN * TORQUE_LIMITS
        self.m = nominal_model()                      # with gravity: g(q) bounds the torque
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("tcp").id
        self._build()

    # ---- problem structure (variables joint-major: index j*N + k) ----
    def _build(self):
        N, dt = self.N, self.dt
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([[0.5 * dt * dt], [dt]])
        self.A_d, self.B_d = A, B
        Phi, Gam = _condense(A, B, N)
        self.Phi_q, self.Gam_q = Phi[0::2], Gam[0::2]
        self.Phi_v, self.Gam_v = Phi[1::2], Gam[1::2]
        n = N_JOINTS * N
        # Same per-joint maps, stacked k-major (row k*6 + j) for the coupled terms.
        self.Gq = np.zeros((n, n))
        self.Gv = np.zeros((n, n))
        for j in range(N_JOINTS):
            for k in range(N):
                self.Gq[k * 6 + j, j * N:(j + 1) * N] = self.Gam_q[k]
                self.Gv[k * 6 + j, j * N:(j + 1) * N] = self.Gam_v[k]
        # Constraint matrix: [speed rows (k-major, = Gv) ; torque rows (k-major, M_k on a_k)].
        rows, cols = [], []
        r, c = np.nonzero(self.Gv)
        rows += list(r)
        cols += list(c)
        for k in range(N):
            for i in range(N_JOINTS):
                for j in range(N_JOINTS):
                    rows.append(n + k * 6 + i)
                    cols.append(j * N + k)
        self._Apat = _Pattern(rows, cols, (2 * n, n))
        self._Gv_vals = self.Gv[r, c]
        ru, cu = np.triu_indices(n)
        self._Ppat = _Pattern(ru, cu, (n, n))
        self._ru, self._cu = ru, cu

    def _dyn(self, q, v):
        """Nominal M(q), c(q, v) and g(q) (one mj_forward plus one gravity-only pass)."""
        d = self.d
        d.qpos[:] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, d)
        g = d.qfrc_bias.copy()
        M = np.zeros((6, 6))
        mujoco.mj_fullM(self.m, d, M)               # MuJoCo >= 4 signature
        d.qvel[:] = v
        bias = np.zeros(6)
        mujoco.mj_rne(self.m, d, 0, bias)           # c(q, v) + g(q)
        c = bias - g
        return M, c, g

    def _fk(self, q):
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        jp, jr = np.zeros((3, 6)), np.zeros((3, 6))
        mujoco.mj_jacSite(self.m, d, jp, jr, self.site)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy(), jp, jr

    def reset(self, ref):
        self.ref_qdd = ref.qdd
        self.delta = np.zeros(N_JOINTS)
        self.x_prev = None
        self.a_prev = np.zeros(N_JOINTS)
        self.A_prev = None
        self.fail_count = 0
        n = N_JOINTS * self.N
        self.solver = osqp.OSQP()
        Pv = np.zeros(len(self._ru))
        Pv[self._ru == self._cu] = 1.0
        Av = np.concatenate([self._Gv_vals, np.tile(np.eye(6).reshape(-1), self.N)])
        self.solver.setup(P=self._Ppat.csc(Pv), q=np.zeros(n), A=self._Apat.csc(Av),
                          l=-np.ones(2 * n), u=np.ones(2 * n), verbose=False, warm_starting=True,
                          polishing=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=4000)
        self._ref = ref

    def _update_offset(self, q, v):
        if self.x_prev is not None:
            v_pred = self.x_prev[1] + self.dt * (self.a_prev + self.delta)
            self.delta = self.delta + self.dist_gain * (v - v_pred) / self.dt
            self.delta = np.clip(self.delta, -50.0, 50.0)
        self.x_prev = (q.copy(), v.copy())

    def _preview(self, ref, t):
        N = self.N
        idx = [ref.index(t + (k + 1) * self.dt) for k in range(N)]
        idx0 = [ref.index(t + k * self.dt) for k in range(N)]
        return ref.q[idx], ref.qd[idx], ref.qdd[idx0]        # q,v at k+1; a at k

    def _free(self, obs):
        """Free response (a = 0, offset included), k-major."""
        N = self.N
        ones = np.ones(N)
        q_free, v_free = np.zeros(6 * N), np.zeros(6 * N)
        for j in range(N_JOINTS):
            x0 = np.array([obs.q[j], obs.qd[j]])
            dj = self.delta[j] * ones
            q_free[j::6] = self.Phi_q @ x0 + self.Gam_q @ dj
            v_free[j::6] = self.Phi_v @ x0 + self.Gam_v @ dj
        return q_free, v_free

    def _lin_traj(self, a_ref):
        """Acceleration trajectory to linearize around (joint-major)."""
        N = self.N
        if self.A_prev is None:
            return np.concatenate([a_ref[:, j] for j in range(N_JOINTS)])
        Ap = self.A_prev.reshape(N_JOINTS, N)
        return np.concatenate([np.append(Ap[j, 1:], Ap[j, -1]) for j in range(N_JOINTS)])

    def _task_terms(self, q_bar, q_free, q_ref):
        """Position-error residual r(A) ~ Mres A + cres (k-major). Joint space here."""
        s = np.sqrt(self.w_q)
        return s * self.Gq, s * (q_free - q_ref.reshape(-1))

    def act(self, obs, ref):
        N = self.N
        self._update_offset(obs.q, obs.qd)
        q_ref, v_ref, a_ref = self._preview(ref, obs.t)
        q_free, v_free = self._free(obs)
        A_lin = self._lin_traj(a_ref)
        q_bar = q_free + self.Gq @ A_lin
        v_bar = v_free + self.Gv @ A_lin

        Mres, cres = self._task_terms(q_bar, q_free, q_ref)
        Sa = np.zeros((6 * N, 6 * N))               # k-major a from joint-major A
        for j in range(N_JOINTS):
            for k in range(N):
                Sa[k * 6 + j, j * N + k] = 1.0
        P = 2 * (Mres.T @ Mres + self.w_v * self.Gv.T @ self.Gv + self.w_a * Sa.T @ Sa)
        qv = 2 * (Mres.T @ cres + self.w_v * self.Gv.T @ (v_free - v_ref.reshape(-1))
                  - self.w_a * Sa.T @ a_ref.reshape(-1))
        P += 1e-10 * np.eye(P.shape[0])

        # Constraints: speed on v_(k+1); torque on M_k (a_k + delta) + c_k + g_k ... the
        # commanded part is M_k a_k + c_k + g_k (delta is the plant's, not ours).
        lo_v = np.tile(-self.vel_limit, N) - v_free
        hi_v = np.tile(self.vel_limit, N) - v_free
        Mvals, lo_t, hi_t = [], [], []
        for k in range(N):
            if k == 0:
                Mk, ck, gk = self._dyn(obs.q, obs.qd)
            elif self.linearize_along:
                Mk, ck, gk = self._dyn(q_bar[(k - 1) * 6:k * 6], v_bar[(k - 1) * 6:k * 6])
            Mvals.append(Mk.reshape(-1))
            lo_t.append(-self.tau_max - ck - gk)
            hi_t.append(self.tau_max - ck - gk)
            if k == 0:
                M0, c0 = Mk, ck
        Av = np.concatenate([self._Gv_vals, np.concatenate(Mvals)])
        lo = np.concatenate([lo_v, np.concatenate(lo_t)])
        hi = np.concatenate([hi_v, np.concatenate(hi_t)])
        self.solver.update(Px=self._Ppat.data(P[self._ru, self._cu]), q=qv,
                           Ax=self._Apat.data(Av), l=lo, u=hi)
        res = self.solver.solve(raise_error=False)
        if res.info.status_val not in (1, 2):
            self.fail_count += 1
            a0 = a_ref[0]                                     # fallback: feedforward only
            self.A_prev = None
        else:
            self.A_prev = res.x.copy()
            a0 = res.x.reshape(N_JOINTS, N)[:, 0]
        self.a_prev = a0
        tau = M0 @ a0 + c0
        return np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)

    linearize_along = False      # TorqueMPC: M, c, g frozen at the current state


class TorqueNMPC(TorqueMPC):
    """Task-space torque NMPC (RTI): end-effector pose cost, dynamics along the prediction."""

    linearize_along = True

    def __init__(self, w_p: float = 1.0, w_r: float = 1e-2, **kw):
        kw.setdefault("name", "NMPC")
        self.w_p, self.w_r = w_p, w_r
        super().__init__(w_q=0.0, **kw)

    def _task_terms(self, q_bar, q_free, q_ref):
        N = self.N
        sp_, sr = np.sqrt(self.w_p), np.sqrt(self.w_r)
        Mres = np.zeros((6 * N, 6 * N))
        cres = np.zeros(6 * N)
        for k in range(N):
            rows = slice(k * 6, (k + 1) * 6)
            qk = q_bar[rows]
            p, R, Jp, Jr = self._fk(qk)
            p_ref, R_ref, _, _ = self._fk(q_ref[k])
            Ak = np.vstack([sp_ * Jp, sr * Jr])
            bk = np.concatenate([sp_ * (p - p_ref), sr * _rot_err(R, R_ref)])
            Mres[rows] = Ak @ self.Gq[rows]
            cres[rows] = bk + Ak @ (q_free[rows] - qk)
        return Mres, cres

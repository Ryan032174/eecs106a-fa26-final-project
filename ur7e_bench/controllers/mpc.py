"""Model predictive control on the velocity interface (PolyScope 5.22).

Joint-space linear MPC. Each joint is modelled as UR's velocity servo:

    q_dot = v,    v_dot = wv * (u - v)          (u = commanded joint velocity)

discretized exactly (zero-order hold) at the controller period dt. Every step it
solves one small convex QP (OSQP) over a horizon of N steps:

    min  sum_{k=1..N}  w_q ||q_k - q_ref,k||_2^2 + w_v ||v_k - qd_ref,k||_2^2
       + sum_{k=0..N-1} w_du ||u_k - u_(k-1)||_2^2
    s.t. |u_k| <= speed limit                         (UR: 180 deg/s)
         |wv (u_k - v_k)| <= servo acceleration limit

and applies u_0 (receding horizon). The references over the horizon come from
the shared Reference.preview, so MPC sees exactly the preview the RL policy sees
(N = PREVIEW_H at CONTROL_HZ by default).

The servo model must use the SAME parameters the team identifies on the real
arm (env.SERVO_*); they are placeholders until then. Not modelled: the few-ms
transport delay (much shorter than dt = 20 ms) and payload/friction mismatch
(no integral action yet; an offset-free disturbance estimate is a planned
extension).
"""
from __future__ import annotations

import numpy as np
import osqp
import scipy.linalg
import scipy.sparse as sp

from ..env import SERVO_ACC_LIMIT, SERVO_BANDWIDTH, VELOCITY_CMD_LIMIT
from .base import Controller

N_JOINTS = 6


def _discretize(wv: float, dt: float):
    Ac = np.array([[0.0, 1.0], [0.0, -wv]])
    Bc = np.array([[0.0], [wv]])
    M = scipy.linalg.expm(np.block([[Ac, Bc], [np.zeros((1, 3))]]) * dt)
    return M[:2, :2], M[:2, 2:]


def _condense(A, B, N):
    """X = Phi x0 + Gamma U for X = [x_1 .. x_N] (2N), U = [u_0 .. u_(N-1)] (N)."""
    Phi = np.zeros((2 * N, 2))
    Gam = np.zeros((2 * N, N))
    Ak = np.eye(2)
    for k in range(N):
        Ak = A @ Ak
        Phi[2 * k:2 * k + 2] = Ak
        for j in range(k + 1):
            Gam[2 * k:2 * k + 2, j:j + 1] = np.linalg.matrix_power(A, k - j) @ B
    return Phi, Gam


class VelocityMPC(Controller):
    output = "velocity"

    def __init__(self, horizon: int = 10, rate_hz: float = 50.0, w_q: float = 1.0,
                 w_v: float = 1e-3, w_du: float = 1e-4, wv: float = SERVO_BANDWIDTH,
                 acc_limit: float = SERVO_ACC_LIMIT, vel_limit: float = VELOCITY_CMD_LIMIT,
                 name: str = "MPC"):
        self.N, self.rate_hz, self.name = horizon, rate_hz, name
        self.dt = 1.0 / rate_hz
        self.w_q, self.w_v, self.w_du = w_q, w_v, w_du
        self.wv, self.acc_limit, self.vel_limit = wv, acc_limit, vel_limit
        self._build()

    def _build(self):
        N = self.N
        A, B = _discretize(self.wv, self.dt)
        Phi, Gam = _condense(A, B, N)
        self.Phi_q, self.Gam_q = Phi[0::2], Gam[0::2]          # positions q_1..q_N
        self.Phi_v, self.Gam_v = Phi[1::2], Gam[1::2]          # velocities v_1..v_N
        D = np.eye(N) - np.eye(N, k=-1)                        # u_k - u_(k-1)
        self.D = D
        P1 = 2 * (self.w_q * self.Gam_q.T @ self.Gam_q
                  + self.w_v * self.Gam_v.T @ self.Gam_v
                  + self.w_du * D.T @ D)
        # Acceleration constraint rows: u_k - v_k, with v_0 = measured, v_k (k>=1) predicted.
        Sv = np.zeros((N, N))
        Sv[1:] = self.Gam_v[:-1]
        self.Phi_v0 = np.zeros((N, 2))
        self.Phi_v0[0, 1] = 1.0
        self.Phi_v0[1:] = self.Phi_v[:-1]
        Cacc = np.eye(N) - Sv
        A1 = np.vstack([np.eye(N), Cacc])                      # [speed bounds; accel bounds]
        I6 = sp.identity(N_JOINTS, format="csc")
        self.P = sp.kron(I6, sp.csc_matrix(np.triu(P1)), format="csc")
        self.A = sp.kron(I6, sp.csc_matrix(A1), format="csc")
        self._A1_rows = A1.shape[0]

    def reset(self, ref):
        self.u_prev = np.zeros(N_JOINTS)
        self.solver = osqp.OSQP()
        n = self.N * N_JOINTS
        m = self._A1_rows * N_JOINTS
        self.solver.setup(P=self.P, q=np.zeros(n), A=self.A, l=-np.ones(m), u=np.ones(m),
                          verbose=False, warm_starting=True, polishing=False,
                          eps_abs=1e-6, eps_rel=1e-6, max_iter=4000)
        self.fail_count = 0

    def act(self, obs, ref):
        N = self.N
        q_ref, qd_ref = ref.preview(obs.t, N, self.dt)          # (N, 6) each
        qvec, lo, hi = [], [], []
        da = self.acc_limit / self.wv
        for j in range(N_JOINTS):
            x0 = np.array([obs.q[j], obs.qd[j]])
            eq = self.Phi_q @ x0 - q_ref[:, j]
            ev = self.Phi_v @ x0 - qd_ref[:, j]
            d = np.zeros(N)
            d[0] = self.u_prev[j]
            qj = 2 * (self.w_q * self.Gam_q.T @ eq + self.w_v * self.Gam_v.T @ ev
                      - self.w_du * self.D.T @ d)
            qvec.append(qj)
            v_free = self.Phi_v0 @ x0                         # v_k contribution from x0
            lo.append(np.concatenate([-self.vel_limit * np.ones(N), -da + v_free]))
            hi.append(np.concatenate([self.vel_limit * np.ones(N), da + v_free]))
        self.solver.update(q=np.concatenate(qvec), l=np.concatenate(lo), u=np.concatenate(hi))
        res = self.solver.solve(raise_error=False)  # failures use the fallback below
        if res.info.status_val not in (1, 2):                 # solved / solved inaccurate
            self.fail_count += 1
            u0 = np.clip(qd_ref[0], -self.vel_limit, self.vel_limit)  # safe fallback
        else:
            u0 = res.x.reshape(N_JOINTS, N)[:, 0]
        self.u_prev = u0
        return u0
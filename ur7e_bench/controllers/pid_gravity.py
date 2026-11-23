"""PID + gravity compensation baseline (Lab 7 joint-space PID), velocity and torque outputs.

Velocity interface (the comparison, PolyScope 5.22), Lab 7 eq. (13)-(14):

    qd_cmd = qd_ref + Kp e + Ki xi + Kd (qd_ref - qd),     e = q_ref - q
    xi_k   = alpha xi_(k-1) + e_k dt                        (Lab 7 leaky integrator)

Gravity: on this interface UR's own joint servo compensates gravity (the env
models that servo with nominal inverse dynamics *including* gravity), so the
controller does not add a gravity term; see docs/PID_GRAVITY.md section 3.

Torque interface (reference only, like PIDFeedforward):

    tau = Kp e + Ki xi + Kd (qd_ref - qd) + tau_ff(q_ref, qd_ref, qdd_ref)

tau_ff is the gravity-free nominal inverse dynamics; g(q) is added by the
robot (UR direct_torque) / by UREnv, never by the controller, so gravity is
counted exactly once. Gains are scaled per joint by the nominal diagonal
inertia at the start pose, like PIDFeedforward.

Difference from VelocityPIDFeedforward / PIDFeedforward: integral windup is
bounded. With the integrator unbounded, the tuned VelPID+FF goes unstable on
2 of 3 tuning seeds under the out-of-distribution +2 kg payload (README,
results/metrics_velocity.csv). Here the integral contribution is clamped,
|Ki xi| <= i_limit per joint (a tuned parameter), integration is frozen on
joints whose command is saturated in the direction of the error, and the Lab 7
leak alpha is available. With i_limit = inf, alpha = 1 and kd = 0 the velocity
law is identical to VelocityPIDFeedforward while the command is not saturated
(checked in tests/test_core.py).

Default decision rate 125 Hz: the rate the ROS node runs at on the lab PC, so
the gains tuned in simulation are the gains used on the arm.
"""
from __future__ import annotations

import numpy as np

from ..env import VELOCITY_CMD_LIMIT
from ..model import TORQUE_LIMITS
from .base import Controller, NominalDynamics

HARDWARE_RATE_HZ = 125.0


class _PIDCore:
    """Per-joint PID state with the anti-windup used by both outputs."""

    def __init__(self, ki, i_limit, alpha, dt):
        self.ki = np.broadcast_to(np.asarray(ki, float), (6,)).copy()
        self.i_limit = np.broadcast_to(np.asarray(i_limit, float), (6,)).copy()
        self.alpha = float(alpha)
        self.dt = float(dt)
        self.xi = np.zeros(6)

    def integral(self) -> np.ndarray:
        return self.ki * self.xi

    def update(self, e, u, u_limit) -> None:
        """Integrate after the command u is known (conditional integration)."""
        pushing = (np.abs(u) >= u_limit) & (np.sign(e) == np.sign(u))
        self.xi = np.where(pushing, self.xi, self.alpha * self.xi + e * self.dt)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi_max = np.where(self.ki > 0, self.i_limit / self.ki, np.inf)
        self.xi = np.clip(self.xi, -xi_max, xi_max)


class VelocityPIDGravity(Controller):
    """Lab 7 joint PID on the velocity interface (UR's servo supplies gravity)."""

    output = "velocity"

    def __init__(self, kp: float = 10.0, ki: float = 5.0, kd: float = 0.0,
                 i_limit: float = 0.3, alpha: float = 1.0,
                 rate_hz: float = HARDWARE_RATE_HZ, name: str = "PID+g"):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit, self.alpha = i_limit, alpha
        self.rate_hz, self.name = rate_hz, name
        self.last_terms: dict[str, np.ndarray] = {}

    def reset(self, ref):
        self.core = _PIDCore(self.ki, self.i_limit, self.alpha, 1.0 / self.rate_hz)

    def act(self, obs, ref):
        q_r, qd_r, _ = ref.at(obs.t)
        e = q_r - obs.q
        u_p, u_i, u_d = self.kp * e, self.core.integral(), self.kd * (qd_r - obs.qd)
        u = qd_r + u_p + u_i + u_d
        self.core.update(e, u, 0.95 * VELOCITY_CMD_LIMIT)
        self.last_terms = {"u_ff": qd_r, "u_p": u_p, "u_i": u_i, "u_d": u_d}
        return u


class TorquePIDGravity(Controller):
    """PID + inverse-dynamics feedforward on the torque interface; gravity from the robot."""

    output = "torque"

    def __init__(self, wn: float = 30.0, zeta: float = 1.0, ki_frac: float = 0.1,
                 i_limit_frac: float = 0.25, alpha: float = 1.0, rate_hz: float = 500.0,
                 feedforward: bool = True, name: str = "PID+g (torque)", dynamics=None):
        self.wn, self.zeta, self.ki_frac = wn, zeta, ki_frac
        self.i_limit_frac, self.alpha = i_limit_frac, alpha
        self.rate_hz, self.name, self.feedforward = rate_hz, name, feedforward
        self.dyn = dynamics or NominalDynamics()
        self.last_terms: dict[str, np.ndarray] = {}

    def reset(self, ref):
        m = np.diag(self.dyn.mass_matrix(ref.q[0]))
        self.kp = m * self.wn**2
        self.kd = m * 2 * self.zeta * self.wn
        ki = self.kp * self.wn * self.ki_frac
        self.core = _PIDCore(ki, self.i_limit_frac * TORQUE_LIMITS, self.alpha, 1.0 / self.rate_hz)

    def act(self, obs, ref):
        q_r, qd_r, qdd_r = ref.at(obs.t)
        e = q_r - obs.q
        ff = self.dyn.inverse(q_r, qd_r, qdd_r) if self.feedforward else np.zeros(6)
        u_p, u_i, u_d = self.kp * e, self.core.integral(), self.kd * (qd_r - obs.qd)
        u = ff + u_p + u_i + u_d
        self.core.update(e, u, 0.9 * TORQUE_LIMITS)
        self.last_terms = {"u_ff": ff, "u_p": u_p, "u_i": u_i, "u_d": u_d}
        return u

"""Classical baselines: PID + inverse-dynamics feedforward, and computed torque.

Both output gravity-free joint torque (the robot adds gravity), and both get the
same feedforward information: q_ref, qd_ref, qdd_ref at the current time.

Gains are parameterized so they can be tuned by the shared tuner:
* CTC:    natural frequency wn [rad/s] and damping ratio zeta (per joint group)
* PID+FF: per-joint Kp, Kd, Ki derived from wn, zeta and the nominal diagonal
          inertia at the start pose, so one (wn, zeta, ki_frac) set scales
          sensibly across joints of very different inertia.
"""
from __future__ import annotations

import numpy as np

from ..model import TORQUE_LIMITS
from .base import Controller, NominalDynamics


class ComputedTorque(Controller):
    """tau = M(q) (qdd_ref + Kd e_dot + Kp e + Ki int(e)) + C(q, qd) qd   (no gravity term).

    ki_frac > 0 adds the standard integral term (PID computed torque, Ki = ki_frac wn^3),
    with the integral clamped at +-i_limit rad s, so model error (payload, friction) leaves
    no steady offset. ki_frac = 0 is classic PD computed torque."""

    output = "torque"

    def __init__(self, wn: float = 30.0, zeta: float = 1.0, ki_frac: float = 0.0,
                 i_limit: float = 0.05, rate_hz: float = 500.0, name: str = "CTC"):
        self.dyn = NominalDynamics()
        self.kp = wn**2
        self.kd = 2 * zeta * wn
        self.ki = ki_frac * wn**3
        self.i_limit = i_limit
        self.rate_hz = rate_hz
        self.name = name

    def reset(self, ref):
        self.integ = np.zeros(6)
        self.dt = 1.0 / self.rate_hz

    def act(self, obs, ref):
        q_r, qd_r, qdd_r = ref.at(obs.t)
        e = q_r - obs.q
        ed = qd_r - obs.qd
        if self.ki:
            self.integ = np.clip(self.integ + e * self.dt, -self.i_limit, self.i_limit)
        a = qdd_r + self.kd * ed + self.kp * e + self.ki * self.integ
        return self.dyn.inverse(obs.q, obs.qd, a)


class PIDFeedforward(Controller):
    """tau = Kp e + Ki int(e) + Kd e_dot + tau_ff(q_ref, qd_ref, qdd_ref)

    tau_ff is gravity-free inverse dynamics evaluated along the reference.
    Integrator anti-windup: clamp + freeze when the output saturates.
    """

    output = "torque"

    def __init__(self, wn: float = 30.0, zeta: float = 1.0, ki_frac: float = 0.1,
                 rate_hz: float = 500.0, name: str = "PID+FF", feedforward: bool = True):
        self.dyn = NominalDynamics()
        self.wn, self.zeta, self.ki_frac = wn, zeta, ki_frac
        self.rate_hz = rate_hz
        self.name = name
        self.feedforward = feedforward

    def reset(self, ref):
        Mdiag = np.diag(self.dyn.mass_matrix(ref.q[0]))
        self.kp = Mdiag * self.wn**2
        self.kd = Mdiag * 2 * self.zeta * self.wn
        self.ki = self.kp * self.wn * self.ki_frac
        self.integ = np.zeros(6)
        self.dt = 1.0 / self.rate_hz

    def act(self, obs, ref):
        q_r, qd_r, qdd_r = ref.at(obs.t)
        e = q_r - obs.q
        ed = qd_r - obs.qd
        ff = self.dyn.inverse(q_r, qd_r, qdd_r) if self.feedforward else 0.0
        u_no_i = self.kp * e + self.kd * ed + ff
        u = u_no_i + self.ki * self.integ
        # anti-windup: integrate only where not saturated (gravity margin ignored)
        free = np.abs(u) < 0.9 * TORQUE_LIMITS
        self.integ = self.integ + free * e * self.dt
        return u


class VelocityPIDFeedforward(Controller):
    """Velocity-interface baseline (PolyScope 5.22: no torque mode).

    qd_cmd = qd_ref + Kp e + Ki int(e)        with e = q_ref - q

    qd_ref is the feedforward term (the velocity-level analogue of inverse-
    dynamics feedforward); UR's internal servo handles the arm's dynamics.
    Gains are per joint group: kp [1/s], ki [1/s^2].
    """

    output = "velocity"

    def __init__(self, kp: float = 10.0, ki: float = 5.0, rate_hz: float = 500.0,
                 name: str = "VelPID+FF", feedforward: bool = True):
        self.kp, self.ki = kp, ki
        self.rate_hz = rate_hz
        self.name = name
        self.feedforward = feedforward

    def reset(self, ref):
        self.integ = np.zeros(6)
        self.dt = 1.0 / self.rate_hz

    def act(self, obs, ref):
        q_r, qd_r, _ = ref.at(obs.t)
        e = q_r - obs.q
        u_no_i = (qd_r if self.feedforward else 0.0) + self.kp * e
        u = u_no_i + self.ki * self.integ
        free = np.abs(u) < 0.95 * np.pi  # anti-windup at the speed limit
        self.integ = self.integ + free * e * self.dt
        return u
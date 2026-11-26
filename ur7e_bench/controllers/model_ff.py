"""Model-based plant-inversion feedforward + PID on the velocity interface (Mihir).

"ModelFeedforwardTracker": each joint behind UR's speedj interface behaves like a
delayed first-order velocity servo,

    tau_s qdd(t) + qd(t) = g qd_cmd(t - Td),

so the feedforward samples the reference Td ahead and inverts the lag:

    qd_ff(t) = (qd_ref(t + Td) + tau_s qdd_ref(t + Td)) / g

and a three-term PID with a clamped integrator closes the loop around it:

    qd_cmd = qd_ff + Kp (q_ref - q) + Ki I + Kd (qd_ref - qd),  I in [-I_max, I_max]

followed by the command clamps |qd_cmd| <= v_max and the servo-acceleration clamp
|wv (qd_cmd + delta - qd)| <= a_max: the same speed and acceleration inequalities MPC
enforces (constraints.velocity_constraints), with delta from the same nominal
input-offset observer MPC and the shared constraint monitor use (exposed as
`delta`, so the monitor checks exactly what the controller enforced). This is
the velocity-servo form of Mihir's A_MAX rate limiter: a clamp on |d qd_cmd/dt|
would not bound the acceleration the servo is asked for.

(Td, tau_s, g) are the NOMINAL servo parameters of the shared simulator
(constraints.SERVO_BANDWIDTH, env.SERVO_DELAY_STEPS, unit gain): the controller never
sees the randomized plant. Compared with VelPID+FF (feedforward qd_ref(t) only), the
delay preview and lag inversion are what a properly applied model-based velocity
controller adds. On hardware, (Td, tau_s, g) come from the step tests (servo_id.py).
"""
from __future__ import annotations

import numpy as np

from ..constraints import SERVO_ACC_LIMIT, SERVO_BANDWIDTH, VELOCITY_CMD_LIMIT

ACC_MARGIN = 0.98      # stay just inside the acceleration bound (measurement noise)
from .base import Controller

STREAM_DT = 0.002      # 500 Hz command stream (env.STREAM_HZ)
NOMINAL_DELAY_STEPS = 2  # env.SERVO_DELAY_STEPS (4 ms)


class VelocityModelFF(Controller):
    output = "velocity"

    def __init__(self, kp: float = 10.0, ki: float = 5.0, kd: float = 0.0, i_limit: float = 0.05,
                 rate_hz: float = 500.0, delay_s: float | None = None, tau_s: float | None = None,
                 gain: float = 1.0, v_max: float = 0.95 * VELOCITY_CMD_LIMIT,
                 a_max: float = SERVO_ACC_LIMIT, name: str = "PID+ModelFF"):
        self.kp, self.ki, self.kd = (np.asarray(x, float) for x in (kp, ki, kd))
        self.i_limit = float(i_limit)
        self.rate_hz = float(rate_hz)
        self.delay_s = NOMINAL_DELAY_STEPS * STREAM_DT if delay_s is None else float(delay_s)
        self.tau_s = 1.0 / SERVO_BANDWIDTH if tau_s is None else float(tau_s)
        self.gain = float(gain)
        self.v_max, self.a_max = float(v_max), float(a_max)
        self.wv = SERVO_BANDWIDTH        # nominal servo bandwidth (for the clamp and observer)
        self.dist_gain = 0.2             # input-offset observer gain (MPC's default)
        self.name = name

    def reset(self, ref):
        self.dt = 1.0 / self.rate_hz
        self.integ = np.zeros(6)
        self.u_prev = None
        self.v_prev = None
        self.delta = np.zeros(6)
        self._a = float(np.exp(-self.wv * self.dt))
        self._b = 1.0 - self._a

    def _update_offset(self, v):
        """Nominal input-offset observer, identical to constraints.VelocityConstraintMonitor."""
        if self.v_prev is not None:
            predicted = self._a * self.v_prev + self._b * (self.u_prev + self.delta)
            self.delta = np.clip(self.delta + self.dist_gain * (v - predicted) / self._b,
                                 -VELOCITY_CMD_LIMIT, VELOCITY_CMD_LIMIT)
        self.v_prev = np.asarray(v, float).copy()

    def act(self, obs, ref):
        q_r, qd_r, _ = ref.at(obs.t)
        _, qd_ahead, qdd_ahead = ref.at(obs.t + self.delay_s)
        ff = (qd_ahead + self.tau_s * qdd_ahead) / self.gain
        e, ed = q_r - obs.q, qd_r - obs.qd
        self.integ = np.clip(self.integ + e * self.dt, -self.i_limit, self.i_limit)
        u = ff + self.kp * e + self.ki * self.integ + self.kd * ed
        self._update_offset(obs.qd)
        band = ACC_MARGIN * self.a_max / self.wv          # |u + delta - v| <= band
        u = np.clip(u, obs.qd - self.delta - band, obs.qd - self.delta + band)
        u = np.clip(u, -self.v_max, self.v_max)
        self.u_prev = u.copy()
        return u

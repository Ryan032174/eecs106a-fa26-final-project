"""Model-based plant-inversion feedforward + PID on the velocity interface (Mihir).

"ModelFeedforwardTracker": each joint behind UR's speedj interface behaves like a
delayed first-order velocity servo,

    tau_s qdd(t) + qd(t) = g (qd_cmd(t - Td) + delta),

so the feedforward samples the reference Td ahead, inverts the lag, and optionally
cancels the nominal input-offset estimate delta:

    qd_ff(t) = (qd_ref(t + Td) + tau_s qdd_ref(t + Td)) / g - dist_ff * delta

and a three-term PID with a clamped integrator closes the loop around it:

    qd_cmd = qd_ff + Kp (q_ref - q) + Ki I + Kd ed_filt,

followed by the command clamps |qd_cmd| <= v_max and the servo-acceleration clamp
|wv (qd_cmd + delta - qd)| <= a_max: the same speed and acceleration inequalities MPC
enforces (constraints.velocity_constraints), with delta from the same nominal
input-offset observer MPC and the shared constraint monitor use (exposed as
`delta`, so the monitor checks exactly what the controller enforced).
"""
from __future__ import annotations

import numpy as np

from ..constraints import SERVO_ACC_LIMIT, SERVO_BANDWIDTH, VELOCITY_CMD_LIMIT
from .base import Controller
from .limiter import ServoLimiter

STREAM_DT = 0.002      # 500 Hz command stream (env.STREAM_HZ)
NOMINAL_DELAY_STEPS = 2  # env.SERVO_DELAY_STEPS (4 ms)


class VelocityModelFF(Controller):
    output = "velocity"

    def __init__(self, kp: float = 10.0, ki: float = 5.0, kd: float = 0.0, i_limit: float = 0.05,
                 rate_hz: float = 500.0, delay_s: float | None = None, tau_s: float | None = None,
                 gain: float = 1.0, v_max: float = 0.95 * VELOCITY_CMD_LIMIT,
                 a_max: float = SERVO_ACC_LIMIT, name: str = "PID+ModelFF",
                 kd_alpha: float = 1.0, dist_ff: float = 0.0,
                 anti_windup: bool = False, ki_in_vel_units: bool = False):
        self.kp, self.ki, self.kd = (np.asarray(x, float) for x in (kp, ki, kd))
        self.i_limit = float(i_limit)
        self.rate_hz = float(rate_hz)
        self.delay_s = NOMINAL_DELAY_STEPS * STREAM_DT if delay_s is None else float(delay_s)
        self.tau_s = 1.0 / SERVO_BANDWIDTH if tau_s is None else float(tau_s)
        self.gain = float(gain)
        self.v_max, self.a_max = float(v_max), float(a_max)
        self.kd_alpha = float(kd_alpha)
        self.dist_ff = float(dist_ff)
        self.anti_windup = bool(anti_windup)
        self.ki_in_vel_units = bool(ki_in_vel_units)
        self.limiter = ServoLimiter(v_max=self.v_max, a_max=self.a_max)
        self.name = name

    def reset(self, ref):
        self.dt = 1.0 / self.rate_hz
        self.integ = np.zeros(6)
        self.ed_filt = np.zeros(6)
        self._has_ed = False
        self.limiter.reset(self.rate_hz)

    @property
    def delta(self):
        """Input-offset estimate the limiter enforced against (read by UREnv's monitor)."""
        return self.limiter.delta

    def notify_sent(self, u):
        """Command actually sent after an outside limiter (hardware session): observe that one."""
        self.limiter.notify_sent(u)

    def _i_bound(self) -> np.ndarray | float:
        if not self.ki_in_vel_units:
            return self.i_limit
        ki_arr = np.broadcast_to(self.ki, (6,))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(ki_arr > 0.0, self.i_limit / ki_arr, np.inf)

    def act(self, obs, ref):
        q_r, qd_r, _ = ref.at(obs.t)
        _, qd_ahead, qdd_ahead = ref.at(obs.t + self.delay_s)
        ff = (qd_ahead + self.tau_s * qdd_ahead) / self.gain - self.dist_ff * self.limiter.delta
        e, ed_raw = q_r - obs.q, qd_r - obs.qd
        if not self._has_ed or self.kd_alpha >= 1.0:
            self.ed_filt = ed_raw.copy()
            self._has_ed = True
        else:
            self.ed_filt = self.kd_alpha * ed_raw + (1.0 - self.kd_alpha) * self.ed_filt

        bound = self._i_bound()
        if self.anti_windup:
            u_pre = ff + self.kp * e + self.ki * self.integ + self.kd * self.ed_filt
            u_cmd = self.limiter.apply(u_pre, obs.qd)
            saturated = (np.abs(u_pre - u_cmd) > 1e-6) & (np.sign(e) == np.sign(u_pre))
            self.integ = np.where(saturated, self.integ, np.clip(self.integ + e * self.dt, -bound, bound))
            return u_cmd

        self.integ = np.clip(self.integ + e * self.dt, -bound, bound)
        u = ff + self.kp * e + self.ki * self.integ + self.kd * self.ed_filt
        return self.limiter.apply(u, obs.qd)

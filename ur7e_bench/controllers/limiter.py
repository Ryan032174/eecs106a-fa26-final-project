"""Shared servo command limiter for velocity-interface controllers.

MPC enforces the speed and servo-acceleration inequalities inside its QP
(constraints.velocity_constraints):

    |u| <= v_max,    |wv (u + delta - qd)| <= a_max,

where delta is the nominal input-offset estimate. The PID-type velocity controllers
have no such constraint handling, so under the shared objective (1000 per violation
per 20 ms) their tuning can only soften the gains until violations stop. That is
the unfair-baseline problem of Kunapuli et al., so every velocity controller gets
the same limiter: it projects the command onto the same box MPC's QP uses, with
delta from the same nominal observer as constraints.VelocityConstraintMonitor.

The limiter exposes `delta`, so the shared monitor checks exactly the offset the
controller enforced against (UREnv passes controller.delta to the monitor).
"""
from __future__ import annotations

import numpy as np

from ..constraints import SERVO_ACC_LIMIT, SERVO_BANDWIDTH, VELOCITY_CMD_LIMIT
from .base import Controller

ACC_MARGIN = 0.98      # stay just inside the acceleration bound (measurement noise)
DIST_GAIN = 0.2        # MPC's and the monitor's default observer gain


class ServoLimiter:
    """Speed + servo-acceleration projection with the nominal input-offset observer."""

    def __init__(self, v_max: float = 0.95 * VELOCITY_CMD_LIMIT, a_max: float = SERVO_ACC_LIMIT,
                 wv: float = SERVO_BANDWIDTH, dist_gain: float = DIST_GAIN):
        self.v_max, self.a_max, self.wv, self.dist_gain = float(v_max), float(a_max), float(wv), float(dist_gain)

    def reset(self, rate_hz: float):
        dt = 1.0 / float(rate_hz)
        self._a = float(np.exp(-self.wv * dt))
        self._b = 1.0 - self._a
        self.delta = np.zeros(6)
        self.u_prev = None
        self.v_prev = None

    def _update_offset(self, v):
        if self.v_prev is not None:
            predicted = self._a * self.v_prev + self._b * (self.u_prev + self.delta)
            self.delta = np.clip(self.delta + self.dist_gain * (v - predicted) / self._b,
                                 -VELOCITY_CMD_LIMIT, VELOCITY_CMD_LIMIT)
        self.v_prev = np.asarray(v, float).copy()

    def apply(self, u, qd):
        """Return the limited command (call once per controller decision)."""
        self._update_offset(qd)
        band = ACC_MARGIN * self.a_max / self.wv
        u = np.clip(u, qd - self.delta - band, qd - self.delta + band)
        u = np.clip(u, -self.v_max, self.v_max)
        self.u_prev = u.copy()
        return u

    def notify_sent(self, u):
        """Command actually sent after an outside limiter (hardware session): observe that one."""
        self.u_prev = np.asarray(u, dtype=float).copy()


class Limited(Controller):
    """Wraps a velocity controller with the shared ServoLimiter (same name, same gains)."""

    def __init__(self, inner: Controller, limiter: ServoLimiter | None = None):
        if getattr(inner, "output", "velocity") != "velocity":
            raise ValueError("the servo limiter applies to velocity-interface controllers only")
        self.inner = inner
        self.limiter = limiter or ServoLimiter()
        self.name, self.rate_hz, self.output = inner.name, inner.rate_hz, inner.output

    @property
    def delta(self):
        return self.limiter.delta

    @property
    def tracked_reference(self):
        return getattr(self.inner, "tracked_reference", None)

    def __getattr__(self, item):
        # Only reached for attributes not found normally (e.g. last_terms, kp): forward.
        if item in ("inner", "limiter"):
            raise AttributeError(item)
        return getattr(self.inner, item)

    def reset(self, ref):
        self.inner.reset(ref)
        self.limiter.reset(self.rate_hz)

    def act(self, obs, ref):
        return self.limiter.apply(self.inner.act(obs, ref), obs.qd)

    def notify_sent(self, u):
        self.limiter.notify_sent(u)
        if hasattr(self.inner, "notify_sent"):
            self.inner.notify_sent(u)

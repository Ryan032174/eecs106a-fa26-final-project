"""MPC velocity/acceleration constraints and PPO penalties before actuator clipping."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SERVO_BANDWIDTH = 50.0
SERVO_ACC_LIMIT = 40.0
VELOCITY_CMD_LIMIT = np.pi
# OSQP uses absolute + relative tolerances over the complete QP. A few 1e-6
# rad/s of residual at an active bound becomes a few 1e-4 rad/s^2 after wv.
SPEED_TOLERANCE = 1e-5
ACCELERATION_TOLERANCE = SERVO_BANDWIDTH * SPEED_TOLERANCE
DEFAULT_CONSTRAINT_PENALTY = 1000.0
CONSTRAINT_PROTOCOL = "mpc-constraints-v1"
PENALTY_INTERVAL_S = 0.02
MAX_VIOLATIONS = 12  # speed and acceleration, six joints each


@dataclass
class ConstraintReport:
    speed: np.ndarray
    acceleration: np.ndarray
    acceleration_demand: np.ndarray
    offset: np.ndarray

    @property
    def count(self):
        return int(np.count_nonzero(self.speed) + np.count_nonzero(self.acceleration))


def velocity_constraints(command, velocity, offset=None, *, bandwidth=SERVO_BANDWIDTH,
                         speed_limit=VELOCITY_CMD_LIMIT, acceleration_limit=SERVO_ACC_LIMIT):
    """Check the SAME current-stage inequalities as MPC's QP, before clipping.

    abs(u) <= speed_limit; abs(bandwidth * (u + delta - v)) <= acceleration_limit.
    delta is an estimate from measured history, never a hidden plant parameter.
    Solver tolerances avoid classifying roundoff at active QP bounds as violations.
    This does not claim to constrain torque, joint position or future PPO actions.
    """
    u, v = np.asarray(command, dtype=float), np.asarray(velocity, dtype=float)
    delta = np.zeros(6) if offset is None else np.asarray(offset, dtype=float)
    if any(a.shape != (6,) or not np.all(np.isfinite(a)) for a in (u, v, delta)):
        raise ValueError("constraint checks require three finite six-joint vectors")
    demand = bandwidth * (u + delta - v)
    return ConstraintReport(np.abs(u) > speed_limit + SPEED_TOLERANCE,
                            np.abs(demand) > acceleration_limit + ACCELERATION_TOLERANCE,
                            demand, delta.copy())


class VelocityConstraintMonitor:
    """MPC's nominal input-offset observer using only measured velocity/history."""

    def __init__(self, rate_hz=50.0, dist_gain=0.2, bandwidth=SERVO_BANDWIDTH,
                 speed_limit=VELOCITY_CMD_LIMIT, acceleration_limit=SERVO_ACC_LIMIT):
        if not all(np.all(np.isfinite(v)) and np.all(np.asarray(v) > 0) for v in (rate_hz, bandwidth, speed_limit, acceleration_limit)) or not 0 <= dist_gain <= 1:
            raise ValueError("invalid nominal velocity observer parameters")
        self.dt, self.dist_gain, self.bandwidth = 1.0 / rate_hz, dist_gain, bandwidth
        self.speed_limit, self.acceleration_limit = speed_limit, acceleration_limit
        self.a = float(np.exp(-bandwidth * self.dt))
        self.b = 1.0 - self.a
        self.delta = np.zeros(6)
        self.previous_velocity = None
        self.previous_command = np.zeros(6)

    def check(self, command, velocity, offset=None):
        velocity = np.asarray(velocity, dtype=float)
        if (velocity.shape != (6,) or np.asarray(command).shape != (6,)
                or not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(command))):
            raise ValueError("constraint monitor requires finite six-joint command/velocity vectors")
        if self.previous_velocity is not None:
            predicted = self.a * self.previous_velocity + self.b * (self.previous_command + self.delta)
            self.delta += self.dist_gain * (velocity - predicted) / self.b
            self.delta = np.clip(self.delta, -self.speed_limit, self.speed_limit)
        report = velocity_constraints(command, velocity, self.delta if offset is None else offset,
                                      bandwidth=self.bandwidth, speed_limit=self.speed_limit,
                                      acceleration_limit=self.acceleration_limit)
        self.previous_velocity = velocity.copy()
        self.previous_command = np.clip(command, -self.speed_limit, self.speed_limit).copy()
        return report


def constraint_penalty(count, duration_s, weight=DEFAULT_CONSTRAINT_PENALTY):
    """1000 by default per violating joint/inequality per 20 ms of command hold."""
    if (not np.isfinite(weight) or weight < 0 or not np.isfinite(duration_s) or duration_s < 0
            or not np.isfinite(count) or not 0 <= count <= MAX_VIOLATIONS):
        raise ValueError("constraint penalty weight and duration must be nonnegative and finite")
    return float(weight * count * duration_s / PENALTY_INTERVAL_S)


def failure_constraint_penalty(expected_steps, observed_steps, stream_hz, weight=DEFAULT_CONSTRAINT_PENALTY):
    """Make any failed return worse than every possible accepted completed return.

    Charge a worst-case whole episode, plus worst-case missing duration. This
    prevents ending early to avoid future large constraint penalties.
    """
    if expected_steps <= 0 or not 0 <= observed_steps <= expected_steps or not np.isfinite(stream_hz) or stream_hz <= 0:
        raise ValueError("invalid failure horizon or stream rate")
    return constraint_penalty(MAX_VIOLATIONS, (2 * expected_steps - observed_steps) / stream_hz, weight)

"""Dense millimetre tracking rewards for direct PPO and the explicit hybrid experiment.

These training rewards are separate from the original benchmark cost. The
benchmark still reports physical position/orientation errors, original costs,
and failures. Do not compare this raw return to a legacy PPO raw return.
"""
from __future__ import annotations

import numpy as np

TRACKING_REWARD_PROFILE = "tracking-mm-v2"
REWARD_INTERVAL_S = 0.02
MAX_DECISION_COST = 30.0
FAILURE_TERMINAL_COST = 100.0
MULTISCALE_TRACKING_PROFILE = "shared-cost-multiscale-v1"


def multiscale_tracking_reward(mean_stream_cost, duration_s, violation_count=0, failed=False):
    """Optional circle-inspired reward using the shared position/pose stream cost.

    Broad/fine kernels use 20 mm / 3 mm equivalent-error widths. The cost
    already includes TCP position, pose orientation when requested, effort and
    torque changes. No joint/velocity target bonus is added: the raw wrist IK
    reference can be infeasible. This nonlinear learning reward is distinct
    from the exact objective used for checkpoint selection and final scoring.
    """
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration_s must be finite and nonnegative")
    if not np.isfinite(violation_count) or not 0 <= violation_count <= 12:
        raise ValueError("violation_count must be between zero and twelve")
    if failed:
        return -5.0
    if not np.isfinite(mean_stream_cost) or mean_stream_cost < 0:
        raise ValueError("mean stream cost must be finite and nonnegative")
    tracking = (np.exp(-mean_stream_cost / 0.02**2)
                + 0.5 * np.exp(-mean_stream_cost / 0.003**2))
    return float(tracking * np.exp(-0.1 * violation_count) * duration_s / REWARD_INTERVAL_S)


def pure_tracking_reward(tcp, tcp_ref, q, q_ref, qd, qd_ref, action,
                         previous_action, duration_s, violation_count=0, failed=False):
    """Bounded dense rewards for direct-velocity PPO, independent of benchmark cost.

    Broad and fine TCP rewards provide signal both during acquisition and close
    to the path. Joint tracking removes the task-space nullspace ambiguity;
    velocity tracking rewards matching the moving target instead of stopping.
    All successful rewards are nonnegative, so failure cannot escape negative
    future costs. No episode-length divisor or million-scale terminal penalty.
    """
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration_s must be finite and nonnegative")
    if not np.isfinite(violation_count) or not 0 <= violation_count <= 12:
        raise ValueError("violation_count must be between zero and twelve")
    if failed:
        return -5.0
    values = [np.asarray(v, dtype=float) for v in
              (tcp, tcp_ref, q, q_ref, qd, qd_ref, action, previous_action)]
    if any(v.shape != shape or not np.all(np.isfinite(v)) for v, shape in
           zip(values, ((3,), (3,), (6,), (6,), (6,), (6,), (6,), (6,)))):
        raise ValueError("expected finite three-vector TCPs and six-vector joint/action inputs")
    tcp, tcp_ref, q, q_ref, qd, qd_ref, action, previous_action = values
    position_m2 = float(np.sum((tcp - tcp_ref) ** 2))
    joint_mse = float(np.mean((q - q_ref) ** 2))
    velocity_mse = float(np.mean((qd - qd_ref) ** 2))
    tracking = (np.exp(-joint_mse / 0.03**2)
                + np.exp(-position_m2 / 0.02**2)
                + 0.5 * np.exp(-position_m2 / 0.003**2)
                + 0.25 * np.exp(-velocity_mse / 0.2**2))
    regularization = (0.002 * float(action @ action)
                      + 0.01 * float(np.sum((action - previous_action) ** 2))
                      + 0.1 * violation_count)
    return float(tracking * np.exp(-regularization) * duration_s / REWARD_INTERVAL_S)


def tracking_reward(tcp, tcp_ref, q, q_ref, residual, previous_residual,
                    duration_s, violation_count=0, failed=False,
                    remaining_decisions=0) -> float:
    """Return a finite nonpositive reward for one held command interval.

    TCP positions are metres, joint positions radians, and residual velocity
    commands radians/second. ``previous_residual=None`` means zero residual at
    episode start. Costs are integrated over ``duration_s`` relative to the
    normal 20 ms decision interval, including a shorter final interval.

    Failure charges every missing (possibly fractional) decision at the maximum
    cost plus a terminal charge. It cannot avoid future negative rewards by
    ending early. Failure selection remains separate from this finite reward.
    Invalid measured/model state on a failed step incurs the maximum interval
    cost; otherwise invalid state is an error, rather than a silent repair.
    """
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration_s must be finite and nonnegative")
    if (not np.isfinite(remaining_decisions) or remaining_decisions < 0):
        raise ValueError("remaining_decisions must be finite and nonnegative")
    if (not np.isfinite(violation_count) or not 0 <= violation_count <= 12
            or int(violation_count) != violation_count):
        raise ValueError("violation_count must be an integer from zero to twelve")
    values = [np.asarray(value, dtype=float) for value in
              (tcp, tcp_ref, q, q_ref, residual,
               np.zeros(6) if previous_residual is None else previous_residual)]
    for value, shape in zip(values, ((3,), (3,), (6,), (6,), (6,), (6,))):
        if value.shape != shape:
            raise ValueError("expected three-vector TCPs and six-vector joint/residual inputs")
    if not all(np.all(np.isfinite(value)) for value in values):
        if not failed:
            raise ValueError("tracking reward inputs must be finite unless the step failed")
        cost = MAX_DECISION_COST
    else:
        tcp, tcp_ref, q, q_ref, residual, previous_residual = values
        # Clip before squaring so extreme but finite states cannot overflow.
        # These limits are far beyond where the final reward cap is active.
        with np.errstate(over="ignore"):
            position = np.clip((tcp - tcp_ref) / 0.001, -1e6, 1e6)
            joint = np.clip((q - q_ref) / 0.01, -1e6, 1e6)
            action = np.clip(residual / 0.02, -1e6, 1e6)
            change = np.clip((residual - previous_residual) / 0.02, -1e6, 1e6)
        tracking = min(25.0, np.log1p(position @ position) + 0.05 * (joint @ joint))
        cost = min(MAX_DECISION_COST,
                   tracking + 0.002 * (action @ action)
                   + 0.01 * (change @ change) + 5.0 * violation_count)
    reward = -float(cost) * duration_s / REWARD_INTERVAL_S
    if failed:
        reward -= MAX_DECISION_COST * remaining_decisions + FAILURE_TERMINAL_COST
    return float(reward)

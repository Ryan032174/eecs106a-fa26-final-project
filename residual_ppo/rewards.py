"""Millimetre residual tracking reward, separate from the exact benchmark objective."""
from __future__ import annotations

import numpy as np

PROFILE = "residual-shared-cost-mm-v1"
INTERVAL_S = 0.02
MAX_INTERVAL_COST = 30.0
FAILURE_COST = 100.0


def reward_parameters():
    return dict(tracking_scale_m=0.001, tracking_cap=25.0, interval_cost_cap=MAX_INTERVAL_COST,
                residual_scale_rad_s=0.02, residual_weight=0.002, change_weight=0.01,
                violation_weight=5.0, interval_s=INTERVAL_S, failure_terminal_cost=FAILURE_COST,
                geometry="mean shared stream cost, including pose, effort and torque changes",
                raw_joint_reference_bonus=False, failure_tail="maximum cost per missing decision")


def residual_tracking_components(mean_stream_cost, residual, previous_residual, duration_s,
                                 violation_count=0, failed=False, remaining_decisions=0):
    """Return reward terms for a held residual velocity command (rad/s).

    The log tracking term retains a gradient around one millimetre. Using the
    shared stream cost includes orientation on pose tasks, without encouraging
    the near-singular task's infeasible raw joint positions or velocities.
    Violations count joint/inequality pairs over all base updates in the window,
    so the count can exceed twelve. Successful rewards are in [-30, 0] per
    20 ms; failures charge the worst possible missing tail plus a terminal cost.
    """
    for name, value in (("duration_s", duration_s), ("remaining_decisions", remaining_decisions)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if (not np.isfinite(violation_count) or violation_count < 0
            or int(violation_count) != violation_count):
        raise ValueError("violation_count must be a nonnegative integer")
    residual = np.asarray(residual, dtype=float)
    previous = np.zeros(6) if previous_residual is None else np.asarray(previous_residual, dtype=float)
    if residual.shape != (6,) or previous.shape != (6,):
        raise ValueError("residual commands must be six-vectors")
    valid = (np.isfinite(mean_stream_cost) and mean_stream_cost >= 0
             and np.all(np.isfinite(residual)) and np.all(np.isfinite(previous)))
    if not valid and not failed:
        raise ValueError("successful tracking inputs must be finite with nonnegative cost")
    if valid:
        # Bound before division/squaring so extreme finite inputs stay finite.
        tracking = min(25.0, float(np.log1p(min(mean_stream_cost, 1e6) / 0.001**2)))
        with np.errstate(over="ignore", invalid="ignore"):
            magnitude = np.clip(residual / 0.02, -1e6, 1e6)
            change = np.clip((residual - previous) / 0.02, -1e6, 1e6)
        residual_cost = 0.002 * float(magnitude @ magnitude)
        change_cost = 0.01 * float(change @ change)
        constraint_cost = min(MAX_INTERVAL_COST, 5.0 * violation_count)
        cost = min(MAX_INTERVAL_COST, tracking + residual_cost + change_cost + constraint_cost)
    else:
        tracking, residual_cost, change_cost, constraint_cost = MAX_INTERVAL_COST, 0.0, 0.0, 0.0
        cost = MAX_INTERVAL_COST
    interval_cost = cost * duration_s / INTERVAL_S
    failure_cost = MAX_INTERVAL_COST * remaining_decisions + FAILURE_COST if failed else 0.0
    return dict(tracking_cost=tracking, residual_cost=residual_cost, change_cost=change_cost,
                constraint_cost=constraint_cost, interval_cost=interval_cost, failure_cost=failure_cost,
                total=-float(interval_cost + failure_cost))


def residual_tracking_reward(*args, **kwargs):
    return residual_tracking_components(*args, **kwargs)["total"]

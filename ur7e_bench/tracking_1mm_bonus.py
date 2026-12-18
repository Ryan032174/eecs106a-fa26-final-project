"""Optional geometric tracking reward with a separately balanced 1 mm bonus.

Existing rewards are not modified. Costs are decision-window means at the same
500 Hz stream samples as the benchmark. Pose geometry includes its 0.1 m
orientation lever. This learning reward does not replace exact scoring.
"""
from __future__ import annotations

import numpy as np

PROFILE = "tracking_1mm_bonus-v1"
INTERVAL_S = 0.02
BROAD_WIDTH_M, MID_WIDTH_M, FINE_WIDTH_M = 0.02, 0.003, 0.001
BROAD_WEIGHT, MID_WEIGHT, FINE_WEIGHT = 0.75, 0.50, 0.25
REGULARIZATION_SCALE_M2 = 0.01**2
VIOLATION_EXPONENT = 0.1
FAILURE_REWARD = -5.0


def reward_parameters():
    return dict(broad_width_m=BROAD_WIDTH_M, mid_width_m=MID_WIDTH_M, fine_width_m=FINE_WIDTH_M,
                broad_weight=BROAD_WEIGHT, mid_weight=MID_WEIGHT, fine_weight=FINE_WEIGHT,
                regularization_scale_m2=REGULARIZATION_SCALE_M2,
                violation_exponent=VIOLATION_EXPONENT, failure_reward=FAILURE_REWARD,
                maximum_successful_reward=1.5, interval_s=INTERVAL_S,
                raw_joint_reference_bonus=False, geometry="TCP position plus pose orientation when requested",
                regularization="shared weighted effort and torque-change costs, outside tracking kernels")


def tracking_1mm_components(geometric_cost, effort_cost, smoothness_cost, duration_s,
                            violation_count=0, failed=False):
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration must be finite and nonnegative")
    if not np.isfinite(violation_count) or not 0 <= violation_count <= 12 or int(violation_count) != violation_count:
        raise ValueError("violation_count must be an integer between zero and twelve")
    if failed:
        return dict(bonus_20mm=0., bonus_3mm=0., bonus_1mm=0., regularization_multiplier=0.,
                    effort_exponent=0., smoothness_exponent=0., constraint_exponent=0.,
                    failure=FAILURE_REWARD, total=FAILURE_REWARD)
    if any(not np.isfinite(c) or c < 0 for c in (geometric_cost, effort_cost, smoothness_cost)):
        raise ValueError("component costs must be finite and nonnegative")
    effort = effort_cost / REGULARIZATION_SCALE_M2
    smoothness = smoothness_cost / REGULARIZATION_SCALE_M2
    constraints = VIOLATION_EXPONENT * violation_count
    multiplier = float(np.exp(-effort - smoothness - constraints))
    scale = duration_s / INTERVAL_S * multiplier
    broad = float(BROAD_WEIGHT * np.exp(-geometric_cost / BROAD_WIDTH_M**2) * scale)
    mid = float(MID_WEIGHT * np.exp(-geometric_cost / MID_WIDTH_M**2) * scale)
    fine = float(FINE_WEIGHT * np.exp(-geometric_cost / FINE_WIDTH_M**2) * scale)
    return dict(bonus_20mm=broad, bonus_3mm=mid, bonus_1mm=fine,
                regularization_multiplier=multiplier, effort_exponent=effort,
                smoothness_exponent=smoothness, constraint_exponent=constraints,
                failure=0., total=broad + mid + fine)


def tracking_1mm_bonus(geometric_cost, effort_cost, smoothness_cost, duration_s,
                       violation_count=0, failed=False):
    return tracking_1mm_components(geometric_cost, effort_cost, smoothness_cost, duration_s,
                                   violation_count, failed)["total"]

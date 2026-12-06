"""Reward bounds, precision sensitivity, regularization balance and failure handling."""
import numpy as np
import pytest

from ppo.train_reward_variant import parse_args
from ur7e_bench.tracking_1mm_bonus import tracking_1mm_bonus, tracking_1mm_components, reward_parameters
from ur7e_bench.tracking_reward import multiscale_tracking_reward


def value(error_mm, effort=0., smoothness=0., duration=.02, violations=0):
    return tracking_1mm_bonus((error_mm / 1000)**2, effort, smoothness, duration, violations)


def test_bounds_and_acquisition_are_preserved_with_more_precision_signal():
    assert value(0) == pytest.approx(1.5)
    errors = [0, .25, .5, 1, 2, 3, 10, 20, 50]
    rewards = [value(e) for e in errors]
    assert all(0 < b < a <= 1.5 for a, b in zip(rewards, rewards[1:]))
    assert value(20) > .25  # Broad acquisition remains useful outside the fine kernels.
    old_gain = multiscale_tracking_reward(.0005**2, .02) - multiscale_tracking_reward(.001**2, .02)
    assert value(.5) - value(1) > 3 * old_gain
    assert reward_parameters()["raw_joint_reference_bonus"] is False


def test_regularization_does_not_set_a_floor_inside_the_1mm_kernel():
    ratio_at_zero = value(0, smoothness=1e-6) / value(0)
    ratio_at_three = value(3, smoothness=1e-6) / value(3)
    assert ratio_at_zero == pytest.approx(ratio_at_three)
    assert ratio_at_zero > .98
    precision_gain = value(.5, smoothness=1e-6) - value(1, smoothness=1e-6)
    regularization_loss = value(1) - value(1, smoothness=1e-6)
    assert precision_gain > 5 * regularization_loss
    assert value(1, effort=1e-6) == value(1, smoothness=1e-6)


def test_components_sum_duration_scales_and_constraints_still_reduce_reward():
    terms = tracking_1mm_components(1e-6, 1e-7, 1e-6, .02, 1)
    assert terms["total"] == pytest.approx(sum(terms[k] for k in ("bonus_20mm", "bonus_3mm", "bonus_1mm", "failure")))
    assert value(1, duration=.004) == pytest.approx(value(1) / 5)
    assert value(1, duration=0) == 0
    assert 0 <= value(1, violations=12) < value(1, violations=1) < value(1)
    assert tracking_1mm_bonus(np.nan, np.inf, np.nan, 0, failed=True) == -5


@pytest.mark.parametrize("costs,duration,violations", [((-1, 0, 0), .02, 0), ((0, np.nan, 0), .02, 0),
    ((0, 0, np.inf), .02, 0), ((0, 0, 0), -1, 0), ((0, 0, 0), .02, .5), ((0, 0, 0), .02, 13)])
def test_invalid_successful_inputs_rejected(costs, duration, violations):
    with pytest.raises(ValueError):
        tracking_1mm_bonus(*costs, duration, violations)


def test_additive_entrypoint_accepts_new_reward_and_keeps_pure_ppo_defaults():
    for argv in ([], ["--reward", "tracking_1mm_bonus"], ["--reward=tracking_1mm_bonus"]):
        args = parse_args(argv)
        assert args.reward == "tracking_1mm_bonus" and args.ppo_profile == "standard"
        assert args.interface == "v1" and args.residual_base is None
    assert parse_args(["--reward", "shaped"]).reward == "shaped"
    with pytest.raises(SystemExit):
        parse_args(["--reward", "tracking_1mm_bonus", "--residual-base", "MPC"])

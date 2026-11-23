"""Independent numerical checks of the benchmark cost, without the simulator."""
from types import SimpleNamespace

import numpy as np
import pytest

from ur7e_bench.metrics import (
    MAX_STREAM_COST, completion_cost, episode_cost, stream_cost, training_episode_cost,
)


def test_shared_cost_matches_literal_formula_without_clipping():
    p, target = np.array([0.01, -0.02, 0.03]), np.zeros(3)
    tau, previous = np.arange(6.0), np.arange(6.0) + 2
    angle = np.radians(2)
    R = np.array([[np.cos(angle), -np.sin(angle), 0],
                  [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    expected = p @ p + 1e-9 * (tau @ tau) + 1e-6 * 24 + (0.1 * angle) ** 2
    assert stream_cost(p, target, tau, previous, tcp_R=R, tcp_R_ref=np.eye(3),
                       ori_lever_m=0.1) == pytest.approx(expected)
    assert stream_cost(p, target, tau) == pytest.approx(p @ p + 1e-9 * (tau @ tau))
    assert stream_cost(np.ones(3), target, tau) > MAX_STREAM_COST


@pytest.mark.parametrize("lever", [0.0, 0.1])
def test_stream_and_episode_cost_match_across_decision_boundaries(lever):
    rng = np.random.default_rng(12)
    n = 24
    tcp, target, tau = rng.normal(0, .01, (n, 3)), np.zeros((n, 3)), rng.normal(0, 3, (n, 6))
    angles = np.linspace(0, .1, n)
    rotations = np.array([[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] for a in angles])
    r = SimpleNamespace(t=np.arange(n) * .002, tcp=tcp, tcp_ref=target, tau=tau,
                        tcp_R=rotations, tcp_R_ref=np.eye(3), expected_stream_steps=n, failed=False)
    costs, previous = [], None
    for start, end in ((0, 10), (10, 20), (20, 24)):
        for k in range(start, end):
            costs.append(stream_cost(tcp[k], target[k], tau[k], previous, tcp_R=rotations[k],
                                     tcp_R_ref=np.eye(3), ori_lever_m=lever))
            previous = tau[k]
    literal = (np.sum(tcp ** 2, axis=1) + (lever * angles) ** 2
               + 1e-9 * np.sum(tau ** 2, axis=1)
               + 1e-6 * np.r_[0, np.sum(np.diff(tau, axis=0) ** 2, axis=1)])
    np.testing.assert_allclose(costs, literal, atol=1e-15)
    assert episode_cost(r, ori_lever_m=lever) == pytest.approx(np.mean(literal))
    assert training_episode_cost(r, lever) == pytest.approx(np.mean(literal))
    r.failed = True
    assert episode_cost(r, ori_lever_m=lever) == np.inf
    assert training_episode_cost(r, lever) >= MAX_STREAM_COST
    r.failed = False
    r.expected_stream_steps += 1
    assert episode_cost(r, ori_lever_m=lever) == np.inf


def test_early_failure_always_loses_to_every_accepted_completion():
    for n in (24, 2600, 7400):
        for observed in (0, 1, n // 2, n):
            assert completion_cost(0.0, n, observed, True) >= MAX_STREAM_COST
        assert completion_cost((MAX_STREAM_COST - 1e-9) * n, n, n) < MAX_STREAM_COST
    with pytest.raises(ValueError, match="sample counts"):
        completion_cost(0, 10, 11)


def test_pose_cost_requires_orientations():
    with pytest.raises(ValueError, match="orientations"):
        stream_cost(np.zeros(3), np.zeros(3), np.zeros(6), ori_lever_m=0.1)


def test_failed_sample_surrogate_remains_finite_for_extreme_torques():
    r = SimpleNamespace(t=np.array([.002]), tcp=np.zeros((1, 3)), tcp_ref=np.zeros((1, 3)),
                        tau=np.full((1, 6), 1e150), expected_stream_steps=2600, failed=True)
    assert episode_cost(r) == np.inf
    assert training_episode_cost(r) == pytest.approx(2 * MAX_STREAM_COST)

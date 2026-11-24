"""Circle geometry, actual MPC bounds and large PPO constraint-penalty checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.trajectories import CircleTrajectory, RotatingTarget
from ur7e_bench.constraints import (
    ACCELERATION_TOLERANCE, DEFAULT_CONSTRAINT_PENALTY, MAX_VIOLATIONS,
    SPEED_TOLERANCE, VelocityConstraintMonitor, constraint_penalty,
    failure_constraint_penalty, velocity_constraints,
)
from ur7e_bench.controllers.mpc import VelocityMPC
from ur7e_bench.metrics import (
    MAX_STREAM_COST, PPO_REWARD_SCALE, completion_cost, episode_cost,
    ppo_episode_cost, rollout_constraint_penalty,
)


def test_constraints_are_checked_before_speed_and_acceleration_clipping():
    at_limit = np.full(6, np.pi)
    assert velocity_constraints(at_limit, at_limit).count == 0
    excessive = at_limit + 2 * SPEED_TOLERANCE
    report = velocity_constraints(excessive, excessive)
    assert report.speed.all() and not report.acceleration.any()
    assert not velocity_constraints(np.clip(excessive, -np.pi, np.pi), excessive).speed.any()
    u = np.array([.8, -.8, .8 + ACCELERATION_TOLERANCE / 25, 0, 0, 0])
    report = velocity_constraints(u, np.zeros(6))
    np.testing.assert_array_equal(report.acceleration, [False, False, True, False, False, False])
    # Offset-free MPC constrains u + delta - v, not just u - v.
    report = velocity_constraints(np.zeros(6), np.zeros(6), offset=np.ones(6))
    assert report.acceleration.all() and not report.speed.any()
    assert constraint_penalty(report.count, .02) == 6000


def test_offset_observer_uses_measured_history_and_nominal_parameters():
    observer = VelocityConstraintMonitor()
    assert observer.check(np.zeros(6), np.zeros(6)).count == 0
    report = observer.check(np.zeros(6), np.full(6, .2))
    expected_delta = .2 * .2 / (1 - np.exp(-1.0))
    np.testing.assert_allclose(report.offset, expected_delta)
    observer.check(np.full(6, 10.0), np.zeros(6))
    np.testing.assert_array_equal(observer.previous_command, np.full(6, np.pi))


def test_actual_mpc_qp_commands_satisfy_the_same_constraint_checks():
    class Reference:
        def preview(self, t, horizon, step):
            return np.full((horizon, 6), 10.0), np.full((horizon, 6), 2 * np.pi)

    reference = Reference()
    controller = VelocityMPC()
    controller.reset(reference)
    q, qd = np.zeros(6), np.zeros(6)
    for k in range(20):
        command = controller.act(SimpleNamespace(t=k * .02, q=q, qd=qd), reference)
        assert controller.fail_count == 0
        report = velocity_constraints(command, qd, controller.delta)
        assert report.count == 0, (command, report.acceleration_demand)
        state = controller.A_d @ np.array([q, qd]) + controller.B_d @ command[None, :]
        q, qd = state[0].copy(), state[1].copy()


@pytest.mark.parametrize("speed", [0.25, .4, .55, .7, .85, 1.0])
def test_circle_is_closed_planar_and_starts_and_ends_at_rest(speed):
    T = np.eye(4)
    T[:3, 3] = [.4, .2, .5]
    circle = CircleTrajectory(T, radius=.05, period=2 / speed, plane="yz")
    t, p, phase = circle.rest_to_rest()
    center = T[:3, 3] + [0, -.05, 0]
    np.testing.assert_allclose(np.linalg.norm(p - center, axis=1), .05, atol=1e-12)
    np.testing.assert_allclose(p[:, 0], T[0, 3])
    np.testing.assert_allclose(p[[0, -1]], np.repeat([T[:3, 3]], 2, axis=0), atol=1e-12)
    assert phase[-1] == pytest.approx(4 * np.pi)
    v = np.gradient(p, .001, axis=0)
    assert np.linalg.norm(v[0]) < 1e-6 and np.linalg.norm(v[-1]) < 1e-6
    assert np.linalg.norm(v, axis=1).max() <= .05 * np.pi * speed * 1.001
    assert np.diff(t).min() > 0


def test_geometry_module_has_no_missing_external_rotation_dependency():
    path = CircleTrajectory(np.eye(4), radius=.05, period=2)
    rotating = RotatingTarget(path, axis=np.array([0, 0, 1]), amplitude=.1, rot_period=2)
    T, twist, _ = rotating.evaluate(.5)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    assert np.all(np.isfinite(twist))


def test_large_penalties_and_failure_bound_include_partial_intervals():
    assert constraint_penalty(2, .02) == 2000
    assert constraint_penalty(2, .008) == 800
    assert constraint_penalty(12, .02, 0.0) == 0
    for n in (24, 2500, 8500):
        max_completed = PPO_REWARD_SCALE * MAX_STREAM_COST + constraint_penalty(MAX_VIOLATIONS, n / 500)
        for observed in (0, 1, n // 2, n):
            failed = (PPO_REWARD_SCALE * completion_cost(0, n, observed, True)
                      + failure_constraint_penalty(n, observed, 500))
            assert failed >= max_completed
    for weight, duration in ((-1, .02), (np.nan, .02), (np.inf, .02), (1000, np.nan)):
        with pytest.raises(ValueError):
            constraint_penalty(1, duration, weight)


def test_augmented_objective_keeps_the_original_benchmark_cost_separate():
    n = 24
    speed, acceleration = np.zeros((3, 6), bool), np.zeros((3, 6), bool)
    speed[0, 0] = speed[1, 2] = True
    acceleration[1, 2] = acceleration[2, 4] = True
    r = SimpleNamespace(t=np.arange(n) * .002, tcp=np.zeros((n, 3)), tcp_ref=np.zeros((n, 3)),
                        tau=np.ones((n, 6)), failed=False, expected_stream_steps=n,
                        constraint_speed=speed, constraint_acceleration=acceleration,
                        decision_stream_steps=np.array([10, 10, 4]))
    assert episode_cost(r) == pytest.approx(6e-9)
    assert rollout_constraint_penalty(r) == pytest.approx(3400)
    assert ppo_episode_cost(r) == pytest.approx(3400 + 1e4 * 6e-9)
    assert ppo_episode_cost(r, 0.0) == pytest.approx(1e4 * episode_cost(r))
    r.failed = True
    assert np.isfinite(ppo_episode_cost(r)) and episode_cost(r) == np.inf

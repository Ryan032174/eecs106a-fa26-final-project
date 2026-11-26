"""Shared hybrid command mapping, saved settings, reset and legacy compatibility."""
from types import SimpleNamespace

import numpy as np
import pytest

from ur7e_bench.controllers.learned import PolicyController
from ur7e_bench.policy_interface import CONTROL_HZ, TrackingCommand, velocity_command


class Reference:
    def at(self, t):
        return np.full(6, 0.1 + 0.2 * t), np.full(6, 0.2 + 0.3 * t), np.full(6, 0.3)

    def preview(self, t, horizon, step):
        values = [self.at(t + (i + 1) * step) for i in range(horizon)]
        return np.array([v[0] for v in values]), np.array([v[1] for v in values])


def test_legacy_mapping_is_unchanged():
    mapper, ref = TrackingCommand(), Reference()
    action = np.linspace(-2, 2, 6)
    np.testing.assert_array_equal(mapper.command(action, np.zeros(6), np.zeros(6), .3, ref),
                                  velocity_command(action, .3, ref))
    np.testing.assert_array_equal(mapper.residual, .5 * np.clip(action, -1, 1))
    assert mapper.config == {"mode": "legacy"}


def test_pure_ppo_commands_are_entirely_the_policy_action():
    mapper = TrackingCommand({"mode": "pure_ppo", "velocity_scale": 1.0})
    action = np.linspace(-2, 2, 6)
    # No reference, state feedback, or controller state is needed for this map.
    for _ in range(3):
        np.testing.assert_array_equal(mapper.command(action, None, None, None, None),
                                      np.clip(action, -1, 1))
    np.testing.assert_array_equal(mapper.command(np.zeros(6), None, None, None, None), np.zeros(6))


def test_hybrid_feedback_integrates_measured_error_and_resets():
    ref = Reference()
    mapper = TrackingCommand({"mode": "pi_residual_v2"})
    q = ref.at(0)[0] - .01
    feedforward = ref.at(.034)[1]
    first = mapper.command(np.zeros(6), q, np.zeros(6), 0, ref)
    np.testing.assert_allclose(first, feedforward + 20 * .01)
    np.testing.assert_allclose(mapper.integral, .01 / CONTROL_HZ)
    second = mapper.command(np.zeros(6), q, np.zeros(6), 0, ref)
    np.testing.assert_allclose(second - first, 40 * .01 / CONTROL_HZ)
    mapper.reset()
    np.testing.assert_array_equal(mapper.integral, np.zeros(6))
    np.testing.assert_array_equal(mapper.filtered_residual, np.zeros(6))
    np.testing.assert_array_equal(mapper.command(np.zeros(6), q, np.zeros(6), 0, ref), first)


def test_hybrid_filters_residual_and_preserves_requested_command_for_constraint_checks():
    ref = Reference()
    mapper = TrackingCommand({"mode": "pi_residual_v2", "kp": 0., "ki": 0.})
    first = mapper.command(np.ones(6), ref.at(0)[0], np.zeros(6), 0, ref)
    expected = .02 * (1 - np.exp(-2 * np.pi * 5 / CONTROL_HZ))
    np.testing.assert_allclose(first - ref.at(.034)[1], expected)
    for _ in range(100):
        mapper.command(np.full(6, 2.), ref.at(0)[0], np.zeros(6), 0, ref)
    np.testing.assert_allclose(mapper.filtered_residual, .02)
    mapper = TrackingCommand({"mode": "pi_residual_v2"})
    command = mapper.command(np.zeros(6), np.full(6, -1.), np.zeros(6), 0, ref)
    assert np.all(command > np.pi)
    np.testing.assert_array_equal(mapper.integral, np.zeros(6))


def test_hybrid_integral_is_bounded_and_invalid_actions_fail_visibly():
    ref = Reference()
    mapper = TrackingCommand({"mode": "pi_residual_v2", "kp": 0., "ki": 0., "integral_limit": .001})
    for _ in range(100):
        mapper.command(np.zeros(6), np.zeros(6), np.zeros(6), 0, ref)
    np.testing.assert_array_equal(mapper.integral, np.full(6, .001))
    before = mapper.integral.copy()
    assert not np.all(np.isfinite(mapper.command(np.full(6, np.inf), np.zeros(6), np.zeros(6), 0, ref)))
    np.testing.assert_array_equal(mapper.integral, before)


def test_policy_controller_uses_identical_shared_mapping_and_resets_state():
    class Policy:
        def predict(self, obs, deterministic=True):
            return np.full(6, .5), None

    ref = Reference()
    controller = PolicyController(Policy(), control_config={"mode": "pi_residual_v2"})
    mapper = TrackingCommand(controller.control_config)
    controller.reset(ref)
    obs = SimpleNamespace(q=np.zeros(6), qd=np.zeros(6), t=0.)
    for _ in range(3):
        np.testing.assert_array_equal(controller.act(obs, ref),
                                      mapper.command(np.full(6, .5), obs.q, obs.qd, obs.t, ref))
    controller.reset(ref)
    np.testing.assert_array_equal(controller.tracking_command.integral, np.zeros(6))
    np.testing.assert_array_equal(controller.prev_action, np.zeros(6))


@pytest.mark.parametrize("config", [{"mode": "bad"}, {"mode": "pi_residual_v2", "kp": -1},
                                    {"mode": "pi_residual_v2", "lead_s": np.inf},
                                    {"mode": "pi_residual_v2", "residual_cutoff_hz": 0},
                                    {"mode": "legacy", "kp": 20}])
def test_invalid_saved_controller_config_is_rejected(config):
    with pytest.raises(ValueError):
        TrackingCommand(config)

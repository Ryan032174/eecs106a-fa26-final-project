"""PPO's public interface, cost, timing and failure contract with the benchmark."""
import dataclasses

import numpy as np
import pytest

from ur7e_bench.controllers.learned import PolicyController
from ur7e_bench.env import STREAM_HZ, UREnv
from ur7e_bench.metrics import episode_cost, ppo_episode_cost, rollout_costs, tracking_metrics, training_episode_cost
from ur7e_bench.model import NOMINAL
from ur7e_bench.rl_env import URTrackingEnv, _reference


@pytest.fixture(scope="module")
def short_ref():
    ref = _reference(0.55)
    # 47 ms reference -> 24 stream samples -> 10 + 10 + 4, not three full intervals.
    return dataclasses.replace(ref, **{k: getattr(ref, k)[:48].copy()
                                      for k in ("t", "q", "qd", "qdd", "p")})


@pytest.mark.parametrize("noise,cost", [(0.0, "position"), (1e-4, "position"), (1e-4, "pose")])
@pytest.mark.parametrize("control_config", [None, {"mode": "pure_ppo", "velocity_scale": .5}])
def test_training_and_harness_match_observations_rollout_and_cost(short_ref, noise, cost, control_config):
    actions = np.array([[1.5, -1.5, .1, -.2, .3, -.4],
                        [-.2, .1, -.5, .4, -.3, .2], [.05] * 6])
    training = URTrackingEnv(plant=NOMINAL, randomize=False, sensor_noise_std=noise, cost=cost,
                              control_config=control_config)
    obs, _ = training.reset(seed=0, options={"reference": short_ref, "sim_seed": 123})
    observations, states, torques, commands, intervals = [], [], [], [], []
    original_step = training.sim._stream_step

    def record(command):
        tau, sat = original_step(command)
        states.append(training.sim.data.qpos.copy())
        torques.append(tau.copy())
        commands.append(command.copy())
        return tau, sat

    training.sim._stream_step = record
    total_reward = 0.0
    for action in actions:
        observations.append(obs.copy())
        obs, reward, terminated, truncated, info = training.step(action)
        intervals.append(info["stream_steps"])
        total_reward += reward
    assert terminated and not truncated and not info["failed"]
    assert intervals == [10, 10, 4]

    class ScriptedPolicy:
        def __init__(self):
            self.k = 0

        def predict(self, obs, deterministic=True):
            np.testing.assert_array_equal(obs, observations[self.k])
            action = actions[self.k]
            self.k += 1
            return action, None

    harness = UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=noise, seed=123)
    r = harness.run(PolicyController(ScriptedPolicy(), control_config=control_config), short_ref,
                    ori_lever_m=training.ori_lever_m)
    assert not r.failed and len(r.t) == int(round(short_ref.duration * STREAM_HZ))
    np.testing.assert_array_equal(r.q, states)
    np.testing.assert_array_equal(r.tau, torques)
    assert r.t[-1] == pytest.approx(training.sim.data.time)
    # Full feedforward+residual is constant inside each decision interval.
    for lo, hi in ((0, 10), (10, 20), (20, 24)):
        np.testing.assert_array_equal(commands[lo:hi], np.repeat([commands[lo]], hi - lo, axis=0))
    costs = rollout_costs(r, ori_lever_m=training.ori_lever_m)
    assert costs.sum() == pytest.approx(training.cost_sum, rel=1e-12)
    assert -total_reward / training.reward_scale == pytest.approx(
        episode_cost(r, ori_lever_m=training.ori_lever_m), rel=1e-12)
    assert info["training_episode_cost"] == pytest.approx(
        training_episode_cost(r, ori_lever_m=training.ori_lever_m))
    assert -total_reward == pytest.approx(ppo_episode_cost(r, ori_lever_m=training.ori_lever_m))
    # A reset at policy boundaries would omit the change in servo torque here.
    omitted = sum(1e-6 * np.sum((r.tau[k] - r.tau[k - 1]) ** 2) for k in (10, 20))
    assert omitted > 0
    with pytest.raises(RuntimeError, match="reset"):
        training.step(np.zeros(6))


def test_random_phase_training_has_correct_time_limits_and_seeded_resets():
    env = URTrackingEnv(plant=NOMINAL, task="circle", control_config={"mode": "pure_ppo"},
                        reward_profile="tracking-v3", episode_steps=3,
                        random_start_probability=1.0, initial_error_std=.015)
    obs, info = env.reset(seed=74)
    first_q, start = env.sim.data.qpos.copy(), info["start_time"]
    assert 0 < start < env.ref.duration
    np.testing.assert_allclose(env.sim.data.time, start)
    np.testing.assert_allclose(obs[:6], (env.ref.at(start)[0] - env._last_obs.q) / .05, rtol=1e-6)
    for _ in range(3):
        _, reward, terminated, truncated, info = env.step(np.zeros(6))
        assert np.isfinite(reward)
    assert truncated and not terminated and not info["failed"]
    np.testing.assert_allclose(env.sim.data.time, start + .06)
    env.reset(seed=74)
    np.testing.assert_array_equal(env.sim.data.qpos, first_q)
    assert env.sim.data.time == start
    # A fragment that reaches the actual reference endpoint is terminal.
    env.reset(seed=74, options={"start_time": env.ref.duration - .02})
    _, _, terminated, truncated, _ = env.step(np.zeros(6))
    assert terminated and not truncated


def test_training_plant_reuse_resets_physics_and_resamples_after_its_budget(short_ref):
    env = URTrackingEnv(sensor_noise_std=0, plant_refresh_episodes=2)
    env.reset(seed=8, options={"reference": short_ref})
    sim, plant = env.sim, env.plant
    env.step(np.zeros(6))
    env.reset(options={"reference": short_ref})
    assert env.sim is sim and env.plant is plant
    assert env.sim.data.time == 0 and env.sim._cmd_queue == []
    np.testing.assert_array_equal(env.sim.data.qvel, np.zeros(6))
    env.reset(options={"reference": short_ref})
    assert env.sim is not sim and env.plant is not plant


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_invalid_action_is_finite_terminal_failure_in_both_paths(short_ref, invalid):
    training = URTrackingEnv(plant=NOMINAL, sensor_noise_std=0)
    training.reset(options={"reference": short_ref})
    obs, reward, terminated, truncated, info = training.step(np.full(6, invalid))
    assert terminated and not truncated and info["failed"]
    assert info["failure_reason"] == "invalid_command"
    assert np.all(np.isfinite(obs)) and np.isfinite(reward)

    class InvalidPolicy:
        def predict(self, obs, deterministic=True):
            return np.full(6, invalid), None

    r = UREnv(plant=NOMINAL, mode="velocity").run(PolicyController(InvalidPolicy()), short_ref)
    assert r.failed and r.failure_reason == "invalid_command" and len(r.t) == 0
    assert episode_cost(r) == np.inf
    assert ppo_episode_cost(r) == pytest.approx(-reward)
    assert tracking_metrics(r)["failed"]


def test_large_penalty_uses_requested_command_before_servo_clipping(short_ref):
    qd = np.zeros_like(short_ref.qd)
    qd[:, 0] = 4.0  # deliberate infeasible command in this synthetic test
    ref = dataclasses.replace(short_ref, qd=qd)
    rewards, states = [], []
    for weight in (0.0, 1000.0):
        env = URTrackingEnv(plant=NOMINAL, sensor_noise_std=0, constraint_penalty_weight=weight)
        env.reset(seed=0, options={"reference": ref, "sim_seed": 123})
        _, reward, _, _, info = env.step(np.zeros(6))
        assert not info["failed"]
        assert info["speed_constraint_count"] == info["acceleration_constraint_count"] == 1
        rewards.append(reward)
        states.append(env.sim.data.qpos.copy())
    assert rewards[1] - rewards[0] == pytest.approx(-2000)
    np.testing.assert_array_equal(states[0], states[1])


def test_circle_joint_references_are_usable_at_every_training_speed():
    from ur7e_bench.randomization import TRAIN_SPEEDS
    from ur7e_bench.model import VELOCITY_LIMITS
    for speed in TRAIN_SPEEDS:
        ref = _reference(speed, "circle")
        assert ref.name.startswith("circle_") and np.all(np.isfinite(ref.q))
        np.testing.assert_allclose(ref.p[0], ref.p[-1], atol=1e-10)
        np.testing.assert_allclose(ref.q[0], ref.q[-1], atol=1e-6)
        assert np.all(np.abs(ref.qd).max(axis=0) <= VELOCITY_LIMITS)
        assert np.all(ref.qd[[0, -1]] == 0) and np.all(ref.qdd[[0, -1]] == 0)

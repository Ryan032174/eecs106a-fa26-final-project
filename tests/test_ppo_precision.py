"""Precision PPO critic isolation, KL stopping, schedules and benchmark loading."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from ppo.precision import LinearFloorSchedule, PrecisionPPO
from ppo.train import parse_args, save_checkpoint
from ur7e_bench.controllers.learned import load_ppo
from ur7e_bench.metrics import COST_PROTOCOL


class ToyTrackingEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (90,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.k = 0
        return self.np_random.normal(0, .1, 90).astype(np.float32), {}

    def step(self, action):
        self.k += 1
        return (self.np_random.normal(0, .1, 90).astype(np.float32),
                -1.0 - float(action @ action), self.k == 7, False, {})


def test_schedule_preserves_nonzero_precision_rate_and_standard_cli_defaults():
    schedule = LinearFloorSchedule()
    assert schedule(1) == pytest.approx(1e-4)
    assert schedule(.5) == pytest.approx(6.5e-5)
    assert schedule(0) == pytest.approx(3e-5)
    assert schedule(-1) == pytest.approx(3e-5)
    assert parse_args([]).ppo_profile == "standard"
    assert parse_args(["--ppo-profile", "precision", "--seed", "0"]).ppo_profile == "precision"
    for initial, final in ((0, 0), (.01, -.01), (.01, .02), (np.inf, .01), (.01, np.nan)):
        with pytest.raises(ValueError):
            LinearFloorSchedule(initial, final)


def test_critic_keeps_training_after_kl_stop_without_modifying_actor():
    torch.set_num_threads(1)
    env = DummyVecEnv([ToyTrackingEnv])
    try:
        model = PrecisionPPO("MlpPolicy", env, n_steps=8, batch_size=4, n_epochs=3,
                             learning_rate=.05, critic_learning_rate=.001, target_kl=1e-10,
                             seed=11, policy_kwargs=dict(net_arch=dict(pi=[16], vf=[16]), log_std_init=-2))
        original_step = model._step_loss
        counts = dict(actor=0, critic=0)

        def checked_step(loss, parameters, learning_rate):
            actor, critic = model.parameter_groups()
            actor_step = {id(p) for p in parameters} == {id(p) for p in actor}
            untouched = critic if actor_step else actor
            before = [p.detach().clone() for p in untouched]
            result = original_step(loss, parameters, learning_rate)
            for old, current in zip(before, untouched):
                assert torch.equal(old, current.detach())
            counts["actor" if actor_step else "critic"] += 1
            return result

        model._step_loss = checked_step
        critic_before = [p.detach().clone() for p in model.parameter_groups()[1]]
        model.learn(16)
        assert counts["critic"] == 2 * 3 * 2  # two rollouts, all three epochs, two minibatches
        assert 0 < counts["actor"] < counts["critic"]
        assert model.logger.name_to_value["train/actor_kl_stopped"] == 1
        assert any(not torch.equal(a, b) for a, b in zip(critic_before, model.parameter_groups()[1]))
    finally:
        env.close()


def test_precision_checkpoint_loads_in_standard_ppo_and_benchmark(tmp_path):
    torch.set_num_threads(1)
    env = VecNormalize(DummyVecEnv([ToyTrackingEnv]), norm_obs=True, norm_reward=True, gamma=.98)
    try:
        model = PrecisionPPO("MlpPolicy", env, n_steps=8, batch_size=4, n_epochs=2,
                             learning_rate=LinearFloorSchedule(), seed=3,
                             policy_kwargs=dict(net_arch=dict(pi=[16], vf=[16]), log_std_init=-2))
        model.learn(16)
        features = env.normalize_obs(np.linspace(-.1, .1, 90, dtype=np.float32))
        expected, _ = model.predict(features, deterministic=True)
        prefix = tmp_path / "ppo_seed3"
        save_checkpoint(model, env, prefix, dict(cost_protocol=COST_PROTOCOL, task="figure8", cost="position",
                                               policy_interface="v1", ppo_profile="precision"))
        standard = PPO.load(prefix.with_suffix(".zip"), device="cpu")
        np.testing.assert_array_equal(standard.predict(features, deterministic=True)[0], expected)
        resumed = PrecisionPPO.load(prefix.with_suffix(".zip"), device="cpu")
        np.testing.assert_array_equal(resumed.predict(features, deterministic=True)[0], expected)
        controller = load_ppo(3, tmp_path, expected_task="figure8", expected_cost="position")
        np.testing.assert_array_equal(controller.policy.predict(features, deterministic=True)[0], expected)
        assert controller.rate_hz == 50
        assert controller.obs_mean.shape == (90,)
    finally:
        env.close()

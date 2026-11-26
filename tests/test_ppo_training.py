"""Policy interface and actual SB3 checkpoint round trip, without MuJoCo."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ur7e_bench.controllers.learned import PolicyController, load_ppo
from ur7e_bench.metrics import COST_PROTOCOL
from ur7e_bench.policy_interface import build_obs, velocity_command


class ReferenceStub:
    def at(self, t):
        return np.arange(6) * .1 + t, np.arange(6) * .2, np.zeros(6)

    def preview(self, t, horizon, step):
        values = [self.at(t + (k + 1) * step) for k in range(horizon)]
        return np.array([v[0] for v in values]), np.array([v[1] for v in values])


def trainer_module():
    spec = importlib.util.spec_from_file_location("train_ppo", Path(__file__).parents[1] / "scripts/train_ppo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_policy_schema_and_residual_units_are_preserved():
    ref = ReferenceStub()
    q, qd, prev = np.arange(6) * .03, np.arange(6) * .04, np.linspace(-1, 1, 6)
    o = build_obs(q, qd, .02, ref, prev)
    qr, qdr, _ = ref.at(.02)
    future, _ = ref.preview(.02, 10, .02)
    assert o.dtype == np.float32 and o.shape == (90,)
    expected = np.r_[qr - q, qdr - qd, q, qd, (future - q).ravel(), prev].astype(np.float32)
    np.testing.assert_array_equal(o, expected)
    action = np.array([-2, -1, 0, .5, 1, 2])
    np.testing.assert_allclose(velocity_command(action, .02, ref), qdr + .5 * np.clip(action, -1, 1))
    assert not np.all(np.isfinite(velocity_command(np.full(6, np.inf), .02, ref)))


@pytest.mark.parametrize("normalize_reward", [False, True])
def test_actual_ppo_checkpoint_and_normalization_round_trip(tmp_path, normalize_reward):
    sb3 = pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(1)

    class ToyEnv(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (90,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.k = 0
            return self.np_random.normal(0, .1, 90).astype(np.float32), {}

        def step(self, action):
            self.k += 1
            return self.np_random.normal(0, .1, 90).astype(np.float32), -float(action @ action), self.k == 7, False, {}

    venv = VecNormalize(VecMonitor(DummyVecEnv([ToyEnv])), norm_obs=True,
                        norm_reward=normalize_reward, clip_reward=float("inf"), gamma=1.0)
    try:
        model = sb3.PPO("MlpPolicy", venv, n_steps=8, batch_size=8, gamma=1.0,
                        policy_kwargs=dict(net_arch=[16, 16]), seed=11, device="cpu")
        trainer = trainer_module()
        event_dir = tmp_path / "tensorboard" / "ppo_seed11"
        model.set_logger(trainer.configure_training_logger(tmp_path / "ppo_seed11", event_dir))
        model.learn(16, log_interval=1)
        model.logger.close()
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(str(event_dir)).Reload()
        assert events.Scalars("rollout/ep_rew_mean")[-1].step == 16
        assert "train/value_loss" in events.Tags()["scalars"]
        ref = ReferenceStub()
        obs = SimpleNamespace(t=.02, q=np.arange(6) * .03, qd=np.arange(6) * .04)
        raw = build_obs(obs.q, obs.qd, obs.t, ref, np.zeros(6))
        # Low variances expose premature float32 rounding of running statistics.
        venv.obs_rms.mean = raw.astype(np.float64) + np.linspace(1e-9, 9e-8, 90)
        venv.obs_rms.var = np.linspace(1e-12, 1e-9, 90)
        expected_normalized = venv.normalize_obs(raw)
        seen = []

        class Observer:
            def predict(self, features, deterministic=True):
                seen.append(features.copy())
                return np.zeros(6), None

        observer = PolicyController(Observer(), obs_mean=venv.obs_rms.mean, obs_var=venv.obs_rms.var)
        observer.reset(ref)
        observer.act(obs, ref)
        np.testing.assert_array_equal(seen[0], expected_normalized)
        expected_action, _ = model.predict(expected_normalized, deterministic=True)
        config = dict(cost_protocol=COST_PROTOCOL, task="figure8", cost="position")
        trainer.save_checkpoint(model, venv, tmp_path / "ppo_seed11", config)
        loaded = load_ppo(11, tmp_path, expected_task="figure8", expected_cost="position")
        loaded.reset(ref)
        np.testing.assert_allclose(loaded.act(obs, ref), velocity_command(expected_action, obs.t, ref), atol=1e-12)
        assert json.loads((tmp_path / "ppo_seed11_checkpoint.json").read_text())["timesteps"] == 16
        with pytest.raises(ValueError, match="expected pose"):
            load_ppo(11, tmp_path, expected_cost="pose")
        with (tmp_path / "ppo_seed11_vecnorm.pkl").open("ab") as f:
            f.write(b"mismatched statistics")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_ppo(11, tmp_path)
    finally:
        venv.close()


def test_training_cli_validates_budgets_and_distinct_seeds():
    trainer = trainer_module()
    defaults = trainer.parse_args([])
    assert defaults.steps == 1_000_000 and defaults.envs == 8
    assert defaults.constraint_penalty == 1000.0
    assert defaults.control_mode == "pure_ppo" and defaults.reward_profile == "tracking-v3"
    assert defaults.normalize_reward and defaults.log_std_init == -1.8
    assert defaults.episode_steps == 128 and defaults.random_start_probability == .8
    legacy = trainer.parse_args(["--control-mode", "legacy"])
    assert not legacy.normalize_reward and legacy.log_std_init == -1.0
    assert legacy.reward_profile == "benchmark" and legacy.episode_steps is None
    smoother = trainer.parse_args(["--normalize-reward", "--log-std-init", "-2"])
    assert smoother.normalize_reward and smoother.log_std_init == -2.0
    circle = trainer.parse_args(["--task", "circle", "--check-only", "--constraint-penalty", "2000"])
    assert circle.task == "circle" and circle.check_only and circle.constraint_penalty == 2000
    for argv in (["--steps", "0"], ["--batch-size", "7"], ["--validation-seed", "9999"],
                 ["--seeds", "0", "0"], ["--constraint-penalty", "-1"], ["--constraint-penalty", "nan"],
                 ["--log-std-init", "nan"], ["--velocity-scale", "0"],
                 ["--random-start-probability", "nan"], ["--episode-steps", "0"],
                 ["--initial-error-std", "-1"], ["--learning-rate-final", "1"]):
        with pytest.raises(SystemExit):
            trainer.parse_args(argv)


def test_source_snapshot_preserves_binary_gripper_assets(tmp_path):
    trainer = trainer_module()
    sources = ["models/robotiq_hande/hande.xml", "models/robotiq_hande/assets/hande.stl"]
    prefix = tmp_path / "ppo_seed0"
    trainer.snapshot_sources(prefix, {"source_sha256": dict.fromkeys(sources)})
    snapshot = json.loads((tmp_path / "ppo_seed0_source.json").read_text())
    assert snapshot[sources[0]] == (trainer.ROOT / sources[0]).read_text(encoding="utf-8")
    assert (tmp_path / "ppo_seed0_source_assets" / sources[1]).read_bytes() == (trainer.ROOT / sources[1]).read_bytes()


def test_pure_ppo_checkpoint_preserves_fixed_inputs_and_direct_actions(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)

    class ToyEnv(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (90,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(90, np.float32), {}

    env = VecNormalize(DummyVecEnv([ToyEnv]), norm_obs=False, norm_reward=True)
    try:
        model = sb3.PPO("MlpPolicy", env, n_steps=8, batch_size=8, seed=11,
                        policy_kwargs=dict(net_arch=[16, 16]), device="cpu")
        config = dict(cost_protocol=COST_PROTOCOL, task="circle", cost="position",
                      control_config=dict(mode="pure_ppo", velocity_scale=1.0))
        trainer_module().save_checkpoint(model, env, tmp_path / "ppo_seed11", config)
        loaded = load_ppo(11, tmp_path, expected_task="circle", expected_cost="position")
        ref = ReferenceStub()
        obs = SimpleNamespace(q=np.zeros(6), qd=np.ones(6) * .1, t=.3)
        raw = build_obs(obs.q, obs.qd, obs.t, ref, np.zeros(6), config["control_config"])
        expected, _ = model.predict(raw, deterministic=True)
        loaded.reset(ref)
        np.testing.assert_array_equal(loaded.act(obs, ref), expected)
        assert loaded.obs_mean is None
    finally:
        env.close()

"""SAC architecture, actual simulator learning, checkpoint parity and integrity."""
import json

import numpy as np
import pytest

from sac.controller import load_sac
from sac.train import experiment_config, make_model, parse_args


def test_sac_arguments_and_output_location():
    args = parse_args([])
    assert args.models_dir.name == "models" and args.models_dir.parent.name == "sac"
    assert args.steps == 1_500_000 and args.gradient_steps == -1
    for argv in (["--steps", "3"], ["--buffer-size", "1"], ["--learning-starts", "-1"],
                 ["--learning-rate", "nan"], ["--gradient-steps", "0"]):
        with pytest.raises(SystemExit):
            parse_args(argv)


def test_sac_learns_and_roundtrips_through_shared_simulator(tmp_path):
    pytest.importorskip("stable_baselines3")
    import mujoco
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
    from scripts.train_ppo import configure_training_logger, make_callback
    from ur7e_bench.env import UREnv
    from ur7e_bench.model import HOME_Q, NOMINAL, build_model
    from ur7e_bench.references import Reference
    from ur7e_bench.rl_env import URTrackingEnv

    torch.set_num_threads(1)
    physics = build_model(NOMINAL)
    data = mujoco.MjData(physics)
    data.qpos[:] = HOME_Q
    mujoco.mj_forward(physics, data)
    t = np.arange(81) * .001
    ref = Reference(t, np.repeat(HOME_Q[None], len(t), axis=0),
                    np.zeros((len(t), 6)), np.zeros((len(t), 6)),
                    np.repeat(data.site_xpos[physics.site("tcp").id][None], len(t), axis=0))
    args = parse_args(["--envs", "1", "--steps", "32", "--batch-size", "8",
                       "--buffer-size", "64", "--learning-starts", "0", "--eval-every", "16",
                       "--validation-conditions", "1", "--models-dir", str(tmp_path)])
    config, _ = experiment_config(args)
    assert config["algorithm"] == "SAC" and "ppo" not in config
    assert config["reward_profile"] == "tracking-v3" and not config["norm_reward"]

    class ShortTracking(URTrackingEnv):
        def reset(self, *, seed=None, options=None):
            return super().reset(seed=seed, options={"reference": ref})

    def factory():
        return ShortTracking(plant=NOMINAL, control_config=config["control_config"],
                              reward_profile="tracking-v3", episode_steps=3, plant_refresh_episodes=8)

    env = VecNormalize(VecMonitor(DummyVecEnv([factory])), norm_obs=False, norm_reward=False)
    try:
        model = make_model(config, env)
        assert isinstance(model.actor.latent_pi[1], torch.nn.Tanh)
        assert model.actor.latent_pi[0].in_features == 90
        assert model.actor.latent_pi[0].out_features == 128
        assert model.actor.latent_pi[2].out_features == 128
        assert len(model.critic.q_networks) == len(model.critic_target.q_networks) == 2
        assert model.critic.q_networks[0][0].in_features == 96
        torch.testing.assert_close(model.actor.log_std.bias, torch.full((6,), -1.8))
        initial = model.critic.q_networks[0][0].weight.detach().clone()
        prefix = tmp_path / "circle_seed0" / "sac_seed0"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        model.set_logger(configure_training_logger(tmp_path / "sac", tmp_path / "events"))
        callback = make_callback(prefix, env, config, [(NOMINAL, 1.)], reference_factory=lambda speed: ref)
        model.learn(32, callback=callback)
        assert model._n_updates > 0
        assert not torch.equal(initial, model.critic.q_networks[0][0].weight)
        manifest = json.loads(prefix.with_name(prefix.name + "_manifest.json").read_text())
        assert manifest["status"] == "complete" and manifest["budget"]["transitions"] == 32
        loaded = load_sac(tmp_path, final=True)
        obs = np.zeros(90, dtype=np.float32)
        expected, _ = model.predict(obs, deterministic=True)
        actual, _ = loaded.policy.predict(obs, deterministic=True)
        np.testing.assert_array_equal(actual, expected)
        rollout = UREnv(plant=NOMINAL, mode="velocity").run(loaded, ref)
        assert not rollout.failed and len(rollout.t) == 40
        with prefix.with_name(prefix.name + "_final_vecnorm.pkl").open("ab") as handle:
            handle.write(b"mismatch")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_sac(tmp_path, final=True)
    finally:
        if "model" in locals():
            model.logger.close()
        env.close()

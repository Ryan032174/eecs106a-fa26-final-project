"""SAC architecture, actual simulator learning, checkpoint parity and integrity."""
import json

import numpy as np
import pytest

from sac.controller import load_sac
from sac.train import experiment_config, make_model, parse_args


def test_sac_arguments_and_output_location():
    args = parse_args([])
    assert args.models_dir.name == "frozen" and args.models_dir.parent.name == "models"
    assert args.task == "figure8" and args.cost == "position" and args.reward == "shaped"
    assert args.steps == 1_500_000 and args.gradient_steps == -1
    for argv in (["--steps", "3"], ["--buffer-size", "1"], ["--learning-starts", "-1"],
                 ["--learning-rate", "nan"], ["--gradient-steps", "0"]):
        with pytest.raises(SystemExit):
            parse_args(argv)


@pytest.mark.parametrize("reward,profile", [("shaped", "standard"), ("tracking", "standard"),
                                          ("shaped", "fast"), ("tracking_shared_cost", "fast")])
def test_sac_learns_and_roundtrips_through_shared_simulator(tmp_path, reward, profile):
    pytest.importorskip("stable_baselines3")
    import mujoco
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
    from ppo.train import configure_training_logger, make_callback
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
    args = parse_args(["--envs", "1", "--steps", "32", "--batch-size", "8", "--reward", reward,
                       "--sac-profile", profile,
                       "--task", "circle",
                       "--buffer-size", "64", "--learning-starts", "0", "--eval-every", "16",
                       "--validation-conditions", "1", "--models-dir", str(tmp_path)])
    config, _ = experiment_config(args)
    assert config["algorithm"] == "SAC" and "ppo" not in config
    assert config["benchmark_profile"] == "integration-shared-v1"
    assert config["reward_mode"] == reward and config["norm_reward"]
    assert "reward_profile" not in config and "training_reset" not in config
    from ur7e_bench.env import MEASURED_JOINT_NOISE_STD
    from ur7e_bench.policy_interface import build_obs, velocity_command
    assert config["sensor_noise_std"] == MEASURED_JOINT_NOISE_STD == 1.5e-5

    class ShortTracking(URTrackingEnv):
        def reset(self, *, seed=None, options=None):
            return super().reset(seed=seed, options={"reference": ref})

    def factory():
        return ShortTracking(plant=NOMINAL, task="circle", reward_mode=config["reward_mode"], interface="v1")

    env = VecNormalize(VecMonitor(DummyVecEnv([factory])), norm_obs=True, norm_reward=True, gamma=.98)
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
        prefix = tmp_path / "circle_position_seed0" / "sac_seed0"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        model.set_logger(configure_training_logger(tmp_path / "sac", tmp_path / "events"))
        callback = make_callback(prefix, env, config, [(NOMINAL, 1.)], reference_factory=lambda speed: ref)
        model.learn(32, callback=callback)
        assert model._n_updates == (8 if profile == "fast" else 32)
        assert not torch.equal(initial, model.critic.q_networks[0][0].weight)
        manifest = json.loads(prefix.with_name(prefix.name + "_manifest.json").read_text())
        assert manifest["status"] == "complete" and manifest["budget"]["transitions"] == 32
        loaded = load_sac(tmp_path, task="circle", final=True)
        obs = np.zeros(90, dtype=np.float32)
        expected, _ = model.predict(obs, deterministic=True)
        actual, _ = loaded.policy.predict(obs, deterministic=True)
        np.testing.assert_array_equal(actual, expected)
        observation = UREnv(plant=NOMINAL, mode="velocity").reset(ref.q[0])
        loaded.reset(ref)
        raw = build_obs(observation.q, observation.qd, observation.t, ref, np.zeros(6))
        action, _ = model.predict(env.normalize_obs(raw), deterministic=True)
        np.testing.assert_allclose(loaded.act(observation, ref), velocity_command(action, observation.t, ref))
        rollout = UREnv(plant=NOMINAL, mode="velocity").run(loaded, ref)
        assert not rollout.failed and len(rollout.t) == 40
        with prefix.with_name(prefix.name + "_final_vecnorm.pkl").open("ab") as handle:
            handle.write(b"mismatch")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_sac(tmp_path, task="circle", final=True)
    finally:
        if "model" in locals():
            model.logger.close()
        env.close()


def test_sac_rejects_experimental_reward_in_frozen_evaluation(tmp_path):
    pytest.importorskip("stable_baselines3")
    from ur7e_bench.metrics import COST_PROTOCOL
    run = tmp_path / "circle_position_seed0"
    run.mkdir()
    (run / "sac_seed0_checkpoint.json").write_text(json.dumps({"config": dict(
        algorithm="SAC", cost_protocol=COST_PROTOCOL, task="circle", cost="position",
        reward_profile="tracking-v3")}))
    with pytest.raises(ValueError, match="experimental"):
        load_sac(tmp_path, task="circle")


@pytest.mark.parametrize("task,cost,reward,gamma", [
    ("figure8", "position", "shaped", .98), ("wrist", "pose", "exact", 1.0),
    ("figure8", "position", "tracking", .98), ("wrist", "pose", "tracking", .98)])
def test_sac_uses_shared_task_cost_reward_and_selection(task, cost, reward, gamma):
    pytest.importorskip("mujoco")
    from ur7e_bench.model import GRIPPER_MASS_KG
    config, _ = experiment_config(parse_args(["--task", task, "--cost", cost, "--reward", reward]))
    assert (config["task"], config["cost"], config["reward_mode"]) == (task, cost, reward)
    assert config["sac"]["gamma"] == gamma
    assert config["norm_reward"] == (reward != "exact")
    assert config["optimizer"]["implementation"] == "stable_baselines3.SAC"
    assert "ppo_profile" not in config
    assert GRIPPER_MASS_KG == 1.07
    assert config["constraint_penalty_weight"] == 1000
    assert "ppo_episode_cost" in config["selection"]

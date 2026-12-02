"""Residual PPO reward, benchmark parity, provenance and real checkpoint checks."""
import copy
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from residual_ppo import benchmark, train
from residual_ppo.evaluate import evaluation_descriptor
from residual_ppo.rewards import (FAILURE_COST, MAX_INTERVAL_COST, PROFILE,
                                  residual_tracking_reward)
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL
from ur7e_bench.metrics import COST_PROTOCOL, stream_cost


def reward(cost=0.0, residual=None, previous=None, **kwargs):
    return residual_tracking_reward(cost, np.zeros(6) if residual is None else residual,
                                    previous, kwargs.pop("duration_s", 0.02), **kwargs)


def test_residual_reward_has_millimetre_signal_and_physical_action_regularization():
    assert reward() == 0
    assert reward(1e-6) == pytest.approx(-np.log(2))
    assert reward(1e-4) < reward(1e-6) < reward(1e-8) < 0
    assert reward(1e-6, duration_s=0.004) == pytest.approx(reward(1e-6) / 5)
    residual = np.array([0.02, 0, 0, 0, 0, 0])
    assert reward(residual=residual, previous=residual) == pytest.approx(-0.002)
    assert reward(residual=residual) == pytest.approx(-0.012)
    assert reward(violation_count=1) == -5
    assert reward(violation_count=120) == -MAX_INTERVAL_COST
    assert reward(1e300, np.full(6, 1e300)) == -MAX_INTERVAL_COST


def test_residual_pose_reward_preserves_orientation_cost_at_identical_tcp_positions():
    angle = 0.1
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    position = stream_cost(np.zeros(3), np.zeros(3), np.zeros(6),
                           tcp_R=rotation, tcp_R_ref=np.eye(3))
    pose = stream_cost(np.zeros(3), np.zeros(3), np.zeros(6),
                       tcp_R=rotation, tcp_R_ref=np.eye(3), ori_lever_m=0.1)
    assert position == 0
    assert reward(pose) < reward(position)


def test_failure_reward_charges_the_worst_missing_tail_even_without_executing_physics():
    assert reward(1e-6, failed=True, remaining_decisions=3.5) == pytest.approx(
        reward(1e-6) - 3.5 * MAX_INTERVAL_COST - FAILURE_COST)
    assert reward(np.nan, np.full(6, np.nan), failed=True, duration_s=0,
                  remaining_decisions=2.4) == pytest.approx(-2.4 * MAX_INTERVAL_COST - FAILURE_COST)
    assert np.isfinite(reward(np.nan, failed=True))
    for kwargs in (dict(cost=-1), dict(cost=np.inf), dict(duration_s=-1),
                   dict(violation_count=0.5), dict(remaining_decisions=np.nan),
                   dict(residual=np.zeros(5))):
        with pytest.raises(ValueError):
            reward(**kwargs)


def test_cli_defaults_isolate_rewards_and_select_the_near_singular_pose_task():
    figure8 = train.parse_args([])
    wrist = train.parse_args(["--task", "wrist", "--reward", "tracking"])
    assert figure8.cost == "position" and wrist.cost == "pose"
    assert figure8.residual_base == wrist.residual_base == train.DEFAULT_BASE
    assert figure8.out_dir != wrist.out_dir
    assert wrist.residual_scale == 0.05 and wrist.interface == "v1"
    for argv in (["--steps", "1"], ["--envs", "0"], ["--residual-scale", "nan"],
                 ["--residual-scale", "0"], ["--constraint-penalty", "-1"],
                 ["--seeds", "0", "0"], ["--validation-seed", "9999"],
                 ["--residual-base", "MPC"], ["--batch-size", "3"]):
        with pytest.raises(SystemExit):
            train.parse_args(argv)


def test_tuned_base_requires_current_matching_protocol_and_embeds_selected_gains(tmp_path):
    path = tmp_path / "gains.json"
    gains = dict(task="wrist", cost="pose", mode="velocity", cost_protocol=COST_PROTOCOL,
                 constraint_protocol=CONSTRAINT_PROTOCOL, constraint_penalty_weight=1000.0,
                 controllers={train.DEFAULT_BASE: [dict(seed=0, best_params={"kp": 5}),
                                                    dict(seed=1, best_params={"kp": 8})]})
    path.write_text(json.dumps(gains))
    args = train.parse_args(["--task", "wrist", "--base-gains", str(path)])
    base = train.base_configuration(args, 3)
    assert base["params"] == {"kp": 8} and base["tuning_seed"] == 1
    assert len(base["gains_sha256"]) == 64
    for key, wrong in (("task", "figure8"), ("cost_protocol", "old"), ("mode", "torque"),
                       ("constraint_protocol", None), ("constraint_penalty_weight", 0)):
        mismatched = dict(gains, **{key: wrong})
        path.write_text(json.dumps(mismatched))
        with pytest.raises(ValueError, match="current protocol"):
            train.base_configuration(args, 0)


def test_plan_covers_both_tasks_rewards_and_pins_sources_without_frozen_gain_relabeling():
    plan = benchmark.make_plan()
    assert plan["total_transitions"] == 4_000_000 and plan["concurrency"] == 1
    assert {(job["task"], job["cost"], job["reward"]) for job in plan["jobs"]} == {
        (task, cost, reward_name) for task, cost in benchmark.CASES for reward_name in ("shaped", "tracking")}
    assert len({job["model_dir"] for job in plan["jobs"]}) == 4
    assert all(job["base"]["selection"] == "fixed candidate; not tuned" for job in plan["jobs"])
    assert all("--residual" not in job["train"] for job in plan["jobs"])
    benchmark.verify_plan(plan)
    changed = copy.deepcopy(plan)
    changed["source_sha256"]["residual_ppo/rewards.py"] = "wrong"
    with pytest.raises(RuntimeError, match="changed"):
        benchmark.verify_plan(changed)


def test_completed_jobs_require_matching_rollout_settings_and_plant_assets(tmp_path, monkeypatch):
    job = benchmark.make_plan()["jobs"][0]
    args = train.parse_args(job["train"][1:])
    config = dict(task=job["task"], cost=job["cost"], reward_mode=job["reward"], seed=job["seed"],
        requested_transitions=job["steps"], benchmark_profile=train.BENCHMARK_PROFILE,
        envs=args.envs, residual_base=args.residual_base, residual_scale=args.residual_scale,
        residual_base_params=job["base"]["params"], lr_schedule=args.lr_schedule,
        residual_base_gains_sha256=None, constraint_penalty_weight=args.constraint_penalty,
        validation_seed=args.validation_seed, eval_every=args.eval_every,
        ppo=dict(n_steps=args.rollout_steps, batch_size=args.batch_size),
        source_sha256={"models/arm.xml": "plant-hash"})
    manifest = dict(status="complete", config=config, budget=dict(transitions=job["steps"]))
    path = tmp_path / job["model_dir"] / "ppo_seed0_manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    assert benchmark.completed(job, {"models/arm.xml": "plant-hash"})
    with pytest.raises(RuntimeError, match="different sources"):
        benchmark.completed(job, {"models/arm.xml": "changed-plant"})
    config["ppo"]["n_steps"] = 500
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="rollout settings"):
        benchmark.completed(job, {"models/arm.xml": "plant-hash"})


@pytest.mark.parametrize("task,cost", benchmark.CASES)
def test_rewards_preserve_every_observation_stream_sample_and_benchmark_cost(task, cost):
    from residual_ppo.env import ResidualTrackingEnv
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.controllers.learned import ResidualPolicyController
    from ur7e_bench.env import MEASURED_JOINT_NOISE_STD, UREnv
    from ur7e_bench.metrics import ppo_episode_cost
    from ur7e_bench.model import NOMINAL
    from ur7e_bench.rl_env import _reference

    ref = _reference(1.0, task)
    if task == "wrist":
        assert np.abs(ref.qd).max() > np.pi  # The shared high-speed IK path is infeasible.
    ref = dataclasses.replace(ref, **{key: getattr(ref, key)[:48].copy() for key in ("t", "q", "qd", "qdd", "p")})
    actions = np.array([[0.2, -0.2, 0.1, 0, 0.4, -0.3], [-0.3] * 6, [0.05] * 6])
    results = []
    for mode in ("shaped", "tracking", "exact"):
        env = ResidualTrackingEnv(task=task, cost=cost, residual_params=train.FIXED_BASE_PARAMS,
                                  reward_mode=mode, plant=NOMINAL, randomize=False,
                                  sensor_noise_std=MEASURED_JOINT_NOISE_STD)
        try:
            obs, _ = env.reset(options={"reference": ref, "sim_seed": 123})
            observations, states, torques, commands, infos, rewards = [], [], [], [], [], []
            original = env.sim._stream_step

            def record(command):
                tau, saturated = original(command)
                states.append(env.sim.data.qpos.copy())
                torques.append(tau.copy())
                commands.append(command.copy())
                return tau, saturated

            env.sim._stream_step = record
            for action in actions:
                observations.append(obs.copy())
                obs, value, done, truncated, info = env.step(action)
                rewards.append(value)
                infos.append({key: value for key, value in info.items() if key != "reward_components"})
            assert done and not truncated and not info["failed"]
            assert [info["stream_steps"] for info in infos] == [10, 10, 4]
            results.append((observations, states, torques, commands, infos, rewards))
        finally:
            env.close()
    shaped, tracking, exact = results
    for candidate in (tracking, exact):
        for left, right in zip(shaped[:4], candidate[:4]):
            np.testing.assert_array_equal(left, right)
        assert shaped[4] == candidate[4]
    assert shaped[5] != tracking[5]

    class Replay:
        index = 0

        def predict(self, features, deterministic=True):
            np.testing.assert_array_equal(features, exact[0][self.index])
            result = actions[self.index]
            self.index += 1
            return result, None

    controller = ResidualPolicyController(make_controller(train.DEFAULT_BASE, train.FIXED_BASE_PARAMS), Replay())
    rollout = UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=123).run(
        controller, ref, ori_lever_m=0.1 if cost == "pose" else 0.0)
    np.testing.assert_array_equal(rollout.q, exact[1])
    np.testing.assert_array_equal(rollout.tau, exact[2])
    objective = ppo_episode_cost(rollout, ori_lever_m=0.1 if cost == "pose" else 0.0)
    assert exact[4][-1]["ppo_episode_cost"] == pytest.approx(objective, rel=1e-12)
    assert -sum(exact[5]) == pytest.approx(objective, rel=1e-12)


@pytest.mark.parametrize("mode", ["shaped", "tracking", "exact"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_invalid_residual_is_a_finite_terminal_failure_on_the_first_decision(mode, invalid):
    from residual_ppo.env import ResidualTrackingEnv
    env = ResidualTrackingEnv(reward_mode=mode, residual_params=train.FIXED_BASE_PARAMS, randomize=False)
    try:
        env.reset(options={"speed": 1.0, "sim_seed": 3})
        observation, value, terminated, truncated, info = env.step(np.full(6, invalid))
        assert terminated and not truncated and info["failed"]
        assert info["failure_reason"] == "invalid_command" and info["stream_steps"] == 0
        assert np.isfinite(value) and np.all(np.isfinite(observation))
        assert np.isfinite(info["ppo_episode_cost"]) and np.isinf(info["episode_cost"])
        if mode == "exact":
            assert -value == pytest.approx(info["ppo_episode_cost"])
    finally:
        env.close()


def test_real_ppo_checkpoint_loads_with_matching_residual_controller_and_normalization(tmp_path):
    import gymnasium as gym
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.controllers.learned import ResidualPolicyController, load_ppo
    from ur7e_bench.rl_env import _reference

    torch.set_num_threads(1)

    class ToyEnv(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (90,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.k = 0
            return self.np_random.normal(0, 0.1, 90).astype(np.float32), {}

        def step(self, action):
            self.k += 1
            return self.np_random.normal(0, 0.1, 90).astype(np.float32), -float(np.sum((action - 0.1)**2)), self.k == 7, False, {}

    args = train.parse_args(["--reward", "tracking", "--steps", "32", "--envs", "1",
                             "--rollout-steps", "16", "--batch-size", "16"])
    config, _ = train.experiment_config(args, 0)
    assert config["training_reward_profile"] == PROFILE
    assert config["action_scale"] == 0.05 and config["rate_hz"] == 50 and config["base_rate_hz"] == 500
    assert "residual_ppo/rewards.py" in config["source_sha256"]
    assert config["residual_base_gains_file"] is None
    env = VecNormalize(DummyVecEnv([ToyEnv]), norm_obs=True, norm_reward=True, gamma=0.98)
    try:
        model = train.make_model(config, env, 0)
        np.testing.assert_array_equal(model.predict(np.ones(90), deterministic=True)[0], np.zeros(6))
        model.learn(32)
        prefix = tmp_path / "ppo_seed0"
        pair = train.shared.save_checkpoint(model, env, prefix, config)
        loaded = load_ppo(0, tmp_path, expected_task="figure8", expected_cost="position")
        assert isinstance(loaded, ResidualPolicyController)
        reference = _reference(1.0, "figure8")
        direct = ResidualPolicyController(make_controller(train.DEFAULT_BASE, config["residual_base_params"]), model,
                    obs_mean=env.obs_rms.mean, obs_var=env.obs_rms.var,
                    clip_obs=env.clip_obs, eps=env.epsilon, scale=0.05)
        observation = SimpleNamespace(t=0.0, q=reference.q[0].copy(), qd=np.zeros(6))
        loaded.reset(reference)
        direct.reset(reference)
        np.testing.assert_array_equal(loaded.act(observation, reference), direct.act(observation, reference))
        descriptor = evaluation_descriptor(pair)
        assert descriptor["controllers"][train.DEFAULT_BASE][0]["best_params"] == config["residual_base_params"]
        with pytest.raises(ValueError, match="expected pose"):
            load_ppo(0, tmp_path, expected_cost="pose")
        with prefix.with_name(prefix.name + "_vecnorm.pkl").open("ab") as handle:
            handle.write(b"mismatched statistics")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_ppo(0, tmp_path)
    finally:
        env.close()

"""Residual SAC optimizer, command parity, paired-checkpoint integrity and benchmark plans."""
import copy
import json
import numpy as np
import pytest

from residual_sac import BENCHMARK_PROFILE
from residual_sac import benchmark, train
from residual_sac.controller import load_residual_sac


def test_defaults_match_the_existing_residual_and_sac_protocols():
    shaped = train.parse_args([])
    alias = train.parse_args(["--reward", "benchmark"])
    tracking = train.parse_args(["--task", "wrist", "--reward", "tracking"])
    assert shaped.cost == "position" and tracking.cost == "pose"
    assert shaped.reward == alias.reward == "shaped"
    assert shaped.models_dir != tracking.models_dir
    assert shaped.steps == 1_000_000 and shaped.envs == 1
    assert shaped.gradient_steps == -1 and shaped.sac_profile == "standard"
    assert shaped.residual_scale == 0.05 and shaped.constraint_penalty == 1000
    for argv in (["--residual-scale", "nan"], ["--residual-scale", "0"], ["--steps", "3", "--envs", "2"],
                 ["--reward", "tracking_shared_cost"], ["--task", "circle"], ["--buffer-size", "1"]):
        with pytest.raises(SystemExit):
            train.parse_args(argv)


@pytest.mark.parametrize("task,cost", benchmark.CASES)
def test_only_the_reward_changes_between_versions_and_base_gains_are_embedded(task, cost):
    a, _ = train.experiment_config(train.parse_args(["--task", task]))
    b, _ = train.experiment_config(train.parse_args(["--task", task, "--reward", "tracking"]))
    pure_args = train.sac_reference.parse_args(["--task", task, "--cost", cost, "--envs", "1"])
    pure, _ = train.sac_reference.experiment_config(pure_args)
    assert a["sac"] == b["sac"] == pure["sac"]
    assert a["benchmark_profile"] == b["benchmark_profile"] == BENCHMARK_PROFILE
    for key in ("residual_base", "residual_base_params", "residual_scale", "base_rate_hz", "rate_hz",
                "policy_interface", "weights", "validation_conditions", "validation_noise_seeds",
                "failure_policy", "training_distribution", "sensor_noise_std", "constraint_penalty_weight"):
        assert a[key] == b[key]
    assert a["rate_hz"] == 50 and a["base_rate_hz"] == 500 and a["observation_dim"] == 90
    assert a["residual_base_gains_sha256"] and a["residual_base_tuning_seed"] == 0
    assert a["task"] == task and a["cost"] == cost
    assert a["training_reward_profile"] == "shaped"
    assert b["training_reward_profile"] == "residual-shared-cost-mm-v1"
    assert "residual_ppo/env.py" in a["source_sha256"]
    assert "residual_sac/train.py" in a["source_sha256"]
    assert "ppo_episode_cost" in a["selection"]


def test_plan_pins_both_tasks_rewards_full_update_budget_and_exact_bases():
    plan = benchmark.make_plan()
    assert plan["total_transitions"] == 4_000_000 and plan["concurrency"] == 1
    assert {(j["task"], j["cost"], j["reward"]) for j in plan["jobs"]} == {
        (task, cost, reward) for task, cost in benchmark.CASES for reward in ("shaped", "tracking")}
    assert len({j["name"] for j in plan["jobs"]}) == 4
    assert all(j["base"]["gains_sha256"] for j in plan["jobs"])
    benchmark.verify_plan(plan)
    changed = copy.deepcopy(plan)
    changed["source_sha256"]["residual_sac/train.py"] = "changed"
    with pytest.raises(RuntimeError, match="changed"):
        benchmark.verify_plan(changed)
    changed = copy.deepcopy(plan)
    changed["jobs"][0]["train"] += ["--learning-rate", "0.01"]
    with pytest.raises(ValueError, match="settings changed"):
        benchmark.verify_plan(changed)


def test_completed_runs_require_matching_action_scale_optimizer_and_sources(tmp_path, monkeypatch):
    plan = benchmark.make_plan()
    job = plan["jobs"][0]
    config, _ = train.experiment_config(train.parse_args(job["train"][2:]))
    path = tmp_path / job["model_root"] / f"{job['task']}_{job['cost']}_seed0" / "sac_seed0_manifest.json"
    path.parent.mkdir(parents=True)
    manifest = dict(status="complete", config=config, budget=dict(transitions=job["steps"]))
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    assert benchmark.completed(job, plan["source_sha256"])
    config["residual_scale"] = 0.1
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="configuration"):
        benchmark.completed(job, plan["source_sha256"])


def short_reference():
    import mujoco
    from ur7e_bench.model import HOME_Q, NOMINAL, build_model
    from ur7e_bench.references import Reference
    model = build_model(NOMINAL)
    data = mujoco.MjData(model)
    data.qpos[:] = HOME_Q
    mujoco.mj_forward(model, data)
    t = np.arange(81) * 0.001
    return Reference(t, np.repeat(HOME_Q[None], len(t), axis=0), np.zeros((len(t), 6)),
                     np.zeros((len(t), 6)), np.repeat(data.site_xpos[model.site("tcp").id][None], len(t), axis=0),
                     name="short actual-physics test", R=data.site_xmat[model.site("tcp").id].reshape(3, 3).copy())


@pytest.mark.parametrize("task,cost", benchmark.CASES)
@pytest.mark.parametrize("reward", ("benchmark", "tracking"))
def test_real_sac_updates_checkpoint_roundtrip_and_training_benchmark_trajectory_parity(tmp_path, task, cost, reward):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
    from residual_ppo.env import ResidualTrackingEnv
    from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD
    from ur7e_bench.metrics import ppo_episode_cost
    from ur7e_bench.model import NOMINAL

    torch.set_num_threads(1)
    ref = short_reference()
    args = train.parse_args(["--task", task, "--cost", cost, "--reward", reward, "--steps", "32",
                             "--batch-size", "8", "--buffer-size", "64", "--learning-starts", "0",
                             "--eval-every", "16", "--validation-conditions", "1",
                             "--models-dir", str(tmp_path / "models"), "--logs-dir", str(tmp_path / "logs")])
    config, _ = train.experiment_config(args)

    class ShortResidual(ResidualTrackingEnv):
        def reset(self, *, seed=None, options=None):
            return super().reset(seed=seed, options=dict(options or {}, reference=ref))

    def factory():
        return ShortResidual(plant=NOMINAL, task=task, cost=cost, randomize=False,
                             residual_base=config["residual_base"], residual_params=config["residual_base_params"],
                             residual_scale=config["residual_scale"], reward_mode=config["reward_mode"])

    env = VecNormalize(VecMonitor(DummyVecEnv([factory])), norm_obs=True, norm_reward=True, gamma=0.98)
    model = None
    try:
        model = train.make_model(config, env)
        np.testing.assert_array_equal(model.predict(np.ones(90), deterministic=True)[0], np.zeros(6))
        initial = model.critic.q_networks[0][0].weight.detach().clone()
        prefix = args.models_dir / f"{task}_{cost}_seed0" / "sac_seed0"
        prefix.parent.mkdir(parents=True)
        shared = train.sac_reference.shared
        model.set_logger(shared.configure_training_logger(tmp_path / "progress", tmp_path / "events"))
        callback = shared.make_callback(prefix, env, config, [(NOMINAL, 1.0)], reference_factory=lambda speed: ref)
        model.learn(32, callback=callback)
        assert model.num_timesteps == 32 and model._n_updates == 32
        assert not torch.equal(initial, model.critic.q_networks[0][0].weight)
        manifest = json.loads(prefix.with_name("sac_seed0_manifest.json").read_text())
        assert manifest["status"] == "complete" and manifest["budget"]["transitions"] == 32
        from rl_results.benchmark import policy_case
        assert policy_case(prefix.parent, "SAC")["family"] == "Residual SAC"
        loaded = load_residual_sac(args.models_dir, task=task, cost=cost, final=True)
        raw = np.full(90, 0.02, dtype=np.float32)
        np.testing.assert_array_equal(loaded.policy.predict(raw, deterministic=True)[0],
                                      model.predict(raw, deterministic=True)[0])
        raw_env = factory()
        try:
            obs, _ = raw_env.reset(options={"reference": ref, "sim_seed": 123})
            states, torques = [], []
            original_step = raw_env.sim._stream_step

            def record(command):
                tau, saturated = original_step(command)
                states.append(raw_env.sim.data.qpos.copy())
                torques.append(tau.copy())
                return tau, saturated

            raw_env.sim._stream_step = record
            while True:
                action, _ = model.predict(env.normalize_obs(obs), deterministic=True)
                obs, _, done, truncated, info = raw_env.step(action)
                assert not truncated
                if done:
                    break
            rollout = UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD,
                            seed=123).run(loaded, ref, ori_lever_m=config["weights"]["ori_lever_m"])
            np.testing.assert_array_equal(rollout.q, states)
            np.testing.assert_array_equal(rollout.tau, torques)
            assert info["ppo_episode_cost"] == pytest.approx(
                ppo_episode_cost(rollout, ori_lever_m=config["weights"]["ori_lever_m"]), rel=1e-12)
        finally:
            raw_env.close()
        with pytest.raises((ValueError, FileNotFoundError)):
            load_residual_sac(args.models_dir, task=task, cost="pose" if cost == "position" else "position")
        with prefix.with_name("sac_seed0_final_vecnorm.pkl").open("ab") as handle:
            handle.write(b"wrong statistics")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_residual_sac(args.models_dir, task=task, cost=cost, final=True)
    finally:
        if model is not None:
            model.logger.close()
        env.close()

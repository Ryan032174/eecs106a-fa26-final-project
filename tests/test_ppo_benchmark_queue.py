"""PPO-only queue commands, exact budgets, checkpoint guards and scoring."""
import json

import pytest

from ppo.benchmark import completed, make_plan, run_manifest, sha, summarize, training_command, verify_plan


def test_plan_schedules_ppo_only_for_both_tasks_and_three_seeds():
    plan = make_plan()
    assert plan["algorithm"] == "PPO" and plan["total_transitions"] == 18_000_000
    assert len(plan["jobs"]) == 6 and plan["concurrency"] == 1
    assert {(j["task"], j["cost"], j["seed"]) for j in plan["jobs"]} == {
        (task, cost, seed) for task, cost in (("figure8", "position"), ("wrist", "pose"))
        for seed in (0, 1, 2)}
    assert not any(path.startswith("sac/") for path in plan["source_sha256"])


def test_training_command_has_exact_ppo_budget_and_correct_model_location():
    from ppo.train import parse_args
    job = dict(task="figure8", cost="position", seed=0, steps=3_000_000, envs=4)
    command = training_command(job)
    # A checkout may itself live under a directory named "sac" (or user Isaac).
    # The selected trainer determines the algorithm, not substrings in paths.
    assert command[2] == "ppo/train.py"
    args = parse_args(command[3:])
    assert args.steps % (args.envs * args.rollout_steps) == 0
    assert args.rollout_steps == args.batch_size == 1000
    assert args.interface == "v1" and args.reward == "shaped" and args.residual_base is None
    assert args.out_dir.name == "figure8_position" and "ppo" in args.out_dir.parts


def test_completed_runs_require_matching_ppo_protocol_and_budget(tmp_path):
    job = dict(task="wrist", cost="pose", seed=2, steps=3_000_000)
    path = run_manifest(job, tmp_path)
    path.parent.mkdir(parents=True)
    assert path.name == "ppo_seed2_manifest.json" and path.parent.name == "wrist_pose"
    value = dict(status="complete", budget=dict(transitions=3_000_000),
                 config=dict(task="wrist", cost="pose", seed=2, requested_transitions=3_000_000,
                             policy_interface="v1", reward_mode="shaped", residual_base=None,
                             source_sha256={"ppo/train.py": "expected"}))
    path.write_text(json.dumps(value))
    assert completed(job, tmp_path, {"ppo/train.py": "expected"})
    value['config']['ppo_profile'] = 'precision'
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='does not match'):
        completed(job, tmp_path)
    value['config']['ppo_profile'] = 'standard'
    value["config"]["residual_base"] = "MPC"
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="does not match"):
        completed(job, tmp_path)


def test_ppo_source_guard_rejects_changes(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("original")
    plan = dict(source_sha256={"source.py": sha(source)}, baseline_gains_sha256={})
    verify_plan(plan, tmp_path)
    source.write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        verify_plan(plan, tmp_path)


def test_ppo_summary_does_not_treat_failed_prefixes_as_success():
    rows = [dict(scenario="held-out randomized plants", speed="1.0", tuning_seed=str(seed),
                 plant_index=str(plant), failed="False", episode_cost="0.01", ppo_episode_cost="1",
                 ee_rmse_mm=str((seed + 1) * 10 + plant), ori_rms_deg="1.5",
                 speed_constraint_count="0", acceleration_constraint_count="0")
            for seed in (0, 1, 2) for plant in range(4)]
    assert summarize(rows)[0]["ee_rmse_mm"] == 21.5
    rows[0]["failed"] = "True"
    rows[0]["episode_cost"] = "inf"
    assert summarize(rows)[0]["ee_rmse_mm"] is None

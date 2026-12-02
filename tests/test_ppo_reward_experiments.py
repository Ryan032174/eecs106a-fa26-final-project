"""Single-seed PPO reward ablation budgets, isolation, provenance and failed scoring."""
import json
import sys

import pytest

from ppo import reward_experiments as experiments
from ppo.train import parse_args


def test_wrist_plan_is_two_rewards_one_seed_and_exactly_one_million_each():
    plan = experiments.make_plan()
    assert plan["concurrency"] == 1 and plan["total_transitions"] == 2_000_000
    assert len(plan["jobs"]) == 2 and not plan["automatic_seed_expansion"]
    assert {(j["task"], j["cost"], j["reward"], j["seed"]) for j in plan["jobs"]} == {
        ("wrist", "pose", reward, 0) for reward in ("shaped", "tracking_shared_cost")}
    args = [parse_args(experiments.training_command(job)[3:]) for job in plan["jobs"]]
    for a in args:
        assert a.steps == 1_000_000 and a.envs == 4
        assert a.steps % (a.envs * a.rollout_steps) == 0
        assert a.interface == "v1" and a.ppo_profile == "standard" and a.residual_base is None
    assert args[0].out_dir != args[1].out_dir
    for key in ("task", "cost", "seed", "steps", "envs", "rollout_steps", "batch_size", "lr_schedule"):
        assert getattr(args[0], key) == getattr(args[1], key)


def test_completed_rejects_other_rewards_and_inexact_budgets(tmp_path):
    job = experiments.make_plan()["jobs"][1]
    path = experiments.manifest_path(job, tmp_path)
    path.parent.mkdir(parents=True)
    config = dict(task="wrist", cost="pose", reward_mode="tracking_shared_cost", seed=0, requested_transitions=1_000_000,
                  policy_interface="v1", residual_base=None, ppo_profile="standard")
    value = dict(status="complete", config=config, budget=dict(transitions=1_000_000))
    path.write_text(json.dumps(value))
    assert experiments.completed(job, tmp_path)
    value["budget"]["transitions"] += 4000
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="budget"):
        experiments.completed(job, tmp_path)
    value["budget"]["transitions"] = 1_000_000
    config["reward_mode"] = "shaped"
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="match"):
        experiments.completed(job, tmp_path)


def test_summary_retains_orientation_and_does_not_score_failed_prefix_as_success():
    rows = [dict(scenario="heldout", speed="1.0", failed="False", ppo_episode_cost="2",
                 ee_rmse_mm="3", ori_rms_deg=str(deg), speed_constraint_count="0",
                 acceleration_constraint_count="1") for deg in (1, 3)]
    summary = experiments.summarize(rows)[0]
    assert summary["ee_rmse_mm"] == 3 and summary["ori_rms_deg"] == 2
    assert summary["acceleration_violations"] == 2
    rows[0]["failed"] = "True"
    summary = experiments.summarize(rows)[0]
    assert summary["failures"] == 1 and summary["ee_rmse_mm"] is None and summary["ori_rms_deg"] is None


def test_source_guard_catches_changes(tmp_path):
    path = tmp_path / "source.py"
    path.write_text("initial")
    plan = dict(source_sha256={"source.py": experiments.sha(path)}, gains_sha256={})
    experiments.verify(plan, tmp_path)
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        experiments.verify(plan, tmp_path)


def test_queued_tensorboard_runs_contain_configuration_without_fake_training_metrics(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    plan = experiments.make_plan()
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    experiments.seed_tensorboard_metadata(plan)
    for job in plan["jobs"]:
        events = EventAccumulator(str(tmp_path / job["tensorboard_dir"] / "ppo_seed0")).Reload()
        assert events.Tags()["scalars"] == []
        setup = events.Tensors("experiment/configuration")[0].tensor_proto.string_val[0]
        assert json.loads(setup)["reward"] == job["reward"]


@pytest.mark.skipif(sys.platform == "win32", reason="The queue runs in the Linux simulator runtime")
def test_queue_does_not_start_a_trainer_while_figure8_is_running(tmp_path, monkeypatch):
    plan = experiments.make_plan()
    queue = tmp_path / "queue"
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps(dict(status="training_single_run")))
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    monkeypatch.setattr(experiments, "QUEUE", queue)
    monkeypatch.setattr(experiments, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(experiments, "PRIOR", prior)
    monkeypatch.setattr(experiments, "verify", lambda plan: None)
    monkeypatch.setattr(experiments, "seed_tensorboard_metadata", lambda plan: None)

    class EndWait(Exception):
        pass

    def stop_waiting(seconds):
        raise EndWait()

    def forbidden_spawn(*args, **kwargs):
        pytest.fail("A trainer was launched while the figure-eight pilot was active")

    monkeypatch.setattr(experiments.time, "sleep", stop_waiting)
    monkeypatch.setattr(experiments.subprocess, "Popen", forbidden_spawn)
    with pytest.raises(EndWait):
        experiments.run(plan)
    state = experiments.read_json(queue / "status.json")
    assert all(job["status"] == "queued" for job in state["jobs"])

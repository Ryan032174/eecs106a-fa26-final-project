"""Four SAC cases, reward isolation, exact budgets, scoring and safe scheduling."""
import json
import sys

import pytest

from sac import reward_experiments as study
from sac.train import parse_args
from ur7e_bench.metrics import COST_PROTOCOL


def test_plan_is_four_matched_single_seed_million_step_sac_runs():
    plan = study.make_plan()
    assert len(plan["jobs"]) == 4 and plan["total_transitions"] == 4_000_000 and plan["concurrency"] == 1
    assert {(j["task"], j["cost"], j["reward"], j["seed"]) for j in plan["jobs"]} == {
        (task, cost, reward, 0) for task, cost in (("figure8", "position"), ("wrist", "pose"))
        for reward in ("shaped", "tracking_shared_cost")}
    directories = set()
    for job in plan["jobs"]:
        command = study.training_command(job)
        assert command[2] == "sac/train.py" and "--overwrite" not in command
        args = parse_args(command[3:])
        assert args.steps == 1_000_000 and args.envs == 1 and args.gradient_steps == 1
        assert args.sac_profile == "fast" and args.train_freq == 4
        assert args.steps % args.envs == 0 and args.reward == job["reward"]
        directories.add(str(args.models_dir / f"{args.task}_{args.cost}_seed{args.seed}"))
    assert len(directories) == 4


def test_completed_rejects_wrong_reward_and_inexact_budget(tmp_path):
    job = study.make_plan()["jobs"][1]
    path = study.manifest_path(job, tmp_path)
    path.parent.mkdir(parents=True)
    config = dict(algorithm="SAC", task="figure8", cost="position", reward_mode="tracking_shared_cost", seed=0,
                  requested_transitions=1_000_000, envs=1, policy_interface="v1", residual_base=None,
                  benchmark_profile="integration-shared-v1", constraint_penalty_weight=1000., sac_profile="fast",
                  sac=dict(train_freq=4, gradient_steps=1))
    manifest = dict(status="complete", config=config, budget=dict(transitions=1_000_000))
    path.write_text(json.dumps(manifest))
    assert study.completed(job, tmp_path)
    config['sac']['gradient_steps'] = -1
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='update settings'):
        study.completed(job, tmp_path)
    config['sac']['gradient_steps'] = 1
    manifest["budget"]["transitions"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="budget"):
        study.completed(job, tmp_path)
    manifest["budget"]["transitions"] = 1_000_000
    config["reward_mode"] = "shaped"
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError):
        study.completed(job, tmp_path)


def test_source_guard_rejects_changes(tmp_path):
    path = tmp_path / "source.py"
    path.write_text("initial")
    plan = dict(source_sha256={"source.py": study.sha(path)})
    study.verify(plan, tmp_path)
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        study.verify(plan, tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="Simulator imports use the working Linux runtime")
def test_all_four_configs_match_pinned_sources_and_share_sac_hyperparameters():
    from sac.train import experiment_config
    plan = study.make_plan()
    configurations = []
    for job in plan["jobs"]:
        config, _ = experiment_config(parse_args(study.training_command(job)[3:]))
        assert all(config["source_sha256"].get(path) == digest for path, digest in plan["source_sha256"].items())
        assert config["reward_mode"] == job["reward"]
        assert config["norm_obs"] and config["norm_reward"] and config["sac"]["gamma"] == .98
        assert config["rate_hz"] == 50 and config["observation_dim"] == 90
        configurations.append(config["sac"])
    assert all(config == configurations[0] for config in configurations)


def test_scoring_metadata_comes_from_sac_checkpoint():
    pair = dict(policy_sha256="policy", vecnorm_sha256="normalizer", config=dict(algorithm="SAC",
                task="wrist", cost="pose", cost_protocol=COST_PROTOCOL, constraint_penalty_weight=1000.))
    metadata = study.evaluation_descriptor(pair)
    assert metadata["task"] == "wrist" and metadata["cost"] == "pose"
    assert metadata["controllers"] == {} and metadata["constraint_penalty_weight"] == 1000
    assert metadata["cost_protocol"] == COST_PROTOCOL
    pair["config"]["algorithm"] = "PPO"
    with pytest.raises(ValueError):
        study.evaluation_descriptor(pair)


def test_queued_tensorboard_metadata_does_not_invent_training_metrics(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    plan = study.make_plan()
    monkeypatch.setattr(study, "ROOT", tmp_path)
    study.seed_tensorboard(plan)
    for job in plan["jobs"]:
        path = tmp_path / job["logs_dir"] / "tensorboard" / f"{job['task']}_{job['cost']}_seed0"
        events = EventAccumulator(str(path)).Reload()
        assert events.Tags()["scalars"] == []
        assert json.loads(events.Tensors("experiment/configuration")[0].tensor_proto.string_val[0])["reward"] == job["reward"]


@pytest.mark.skipif(sys.platform == "win32", reason="Queue uses the Linux training runtime")
def test_queue_waits_for_an_existing_trainer(tmp_path, monkeypatch):
    plan = study.make_plan()
    monkeypatch.setattr(study, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(study, "verify", lambda plan: None)
    monkeypatch.setattr(study, "refresh", lambda plan, state: None)
    monkeypatch.setattr(study, "seed_tensorboard", lambda plan: None)
    monkeypatch.setattr(study, "completed", lambda *args, **kwargs: False)
    monkeypatch.setattr(study, "manifest_path", lambda job: tmp_path / "missing.json")
    monkeypatch.setattr(study, "active_trainers", lambda: [123])
    monkeypatch.setattr(study, "available_memory_gib", lambda: 8.)

    class EndWait(Exception):
        pass

    def stop(seconds):
        raise EndWait()

    def forbidden(*args, **kwargs):
        pytest.fail("Cannot launch SAC while another trainer is active")

    monkeypatch.setattr(study.time, "sleep", stop)
    monkeypatch.setattr(study.subprocess, "Popen", forbidden)
    with pytest.raises(EndWait):
        study.run(plan)
    assert all(j["status"] == "queued" for j in study.read_json(study.QUEUE / "status.json")["jobs"])

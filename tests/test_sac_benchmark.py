"""Queue budgets, frozen-source protection and benchmark failure aggregation."""
import json
import re
from pathlib import Path

import pytest

from sac.benchmark import completed, make_plan, summarize, verify_execution_host, verify_plan


def test_queue_matches_two_tasks_three_seeds_and_ppo_budget():
    plan = make_plan()
    assert plan["total_transitions"] == 18_000_000 and plan["concurrency"] == 1
    assert len(plan["jobs"]) == 6
    assert {(j["task"], j["cost"], j["seed"]) for j in plan["jobs"]} == {
        (task, cost, seed) for task, cost in (("figure8", "position"), ("wrist", "pose"))
        for seed in (0, 1, 2)}
    assert all(j["steps"] == 3_000_000 for j in plan["jobs"])
    assert "| PPO" in plan["frozen_baseline_headline"]
    assert plan["execution_host"]
    assert plan["runtime_estimate"]["hours_at_5h_per_million"] == 90
    assert all("\\" not in path for path in plan["baseline_gains_sha256"])


@pytest.mark.parametrize('label', ['PPO', 'PPO, shaped reward'])
def test_readme_headline_accepts_both_ppo_row_labels(monkeypatch, label):
    original = Path.read_text

    def read(path, *args, **kwargs):
        content = original(path, *args, **kwargs)
        if path.name == 'README.md':
            # the README row may carry a note after the label, e.g. '| PPO, shaped reward (3M steps) |'
            content = re.sub(r'\| PPO, shaped reward[^|]*\|', f'| {label} |', content, count=1)
        return content

    monkeypatch.setattr(Path, 'read_text', read)
    assert f'| {label} |' in make_plan()['frozen_baseline_headline']


def test_sac_plan_belongs_to_the_machine_that_will_execute_it(monkeypatch):
    import sac.benchmark as benchmark
    monkeypatch.setattr(benchmark.socket, 'gethostname', lambda: 'Training_Host.localdomain')
    plan = make_plan()
    assert plan['execution_host'] == 'traininghost'
    verify_execution_host(plan)
    monkeypatch.setattr(benchmark.socket, 'gethostname', lambda: 'TRAININGHOST')
    verify_execution_host(plan)
    monkeypatch.setattr(benchmark.socket, 'gethostname', lambda: 'OtherLaptop')
    with pytest.raises(RuntimeError, match='different machine'):
        verify_execution_host(plan)
    with pytest.raises(RuntimeError, match='machine assignment'):
        verify_execution_host({})


def test_queue_rejects_source_changes(tmp_path):
    path = tmp_path / "source.py"
    path.write_text("original")
    from sac.benchmark import sha
    plan = dict(source_sha256={"source.py": sha(path)}, baseline_gains_sha256={})
    verify_plan(plan, tmp_path)
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        verify_plan(plan, tmp_path)


def test_queue_reuses_only_exact_completed_runs(tmp_path):
    job = dict(name="figure8_position_seed0", task="figure8", cost="position", seed=0, steps=3_000_000)
    path = tmp_path / job["name"] / "sac_seed0_manifest.json"
    path.parent.mkdir()
    assert not completed(job, tmp_path)
    value = dict(status="complete", budget=dict(transitions=3_000_000),
                 config=dict(benchmark_profile="integration-shared-v1", task="figure8", cost="position", seed=0,
                             requested_transitions=3_000_000, source_sha256={"source.py": "expected"}))
    path.write_text(json.dumps(value))
    assert completed(job, tmp_path, {"source.py": "expected"})
    value['config']['sac_profile'] = 'fast'
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='training profile'):
        completed(job, tmp_path)
    value['config']['sac_profile'] = 'standard'
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="different source"):
        completed(job, tmp_path, {"source.py": "different"})
    value["budget"]["transitions"] = 1_000_000
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="does not match"):
        completed(job, tmp_path)


def test_summary_matches_frozen_seed_aggregation_and_failure_rule():
    rows = [dict(scenario="held-out randomized plants", speed="1.0", tuning_seed=str(seed),
                 plant_index=str(plant), failed="False", episode_cost="0.01", ppo_episode_cost="1",
                 ee_rmse_mm=str((seed + 1) * 10 + plant), ori_rms_deg="1.5",
                 speed_constraint_count="0", acceleration_constraint_count="1")
            for seed in (0, 1, 2) for plant in range(4)]
    value = summarize(rows)[0]
    assert value["ee_rmse_mm"] == 21.5 and value["acceleration_violations"] == 12
    rows[0]["failed"] = "True"
    rows[0]["episode_cost"] = "inf"
    value = summarize(rows)[0]
    assert value["ee_rmse_mm"] is None and value["failures"] == 1 and value["complete_seeds"] == 2
    with pytest.raises(ValueError, match="Missing or duplicate"):
        summarize(rows[1:])

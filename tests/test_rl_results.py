"""Guard result aggregation, validation-only selection and synchronized replay."""
import json

import numpy as np
import pytest

from rl_results.benchmark import choose_demo, include_residual_bases, result_cache, summarize
from rl_results.view import load_demo


def row(**changes):
    result = dict(case_id="model", scenario="heldout", speed=1.0, failed=False,
                  speed_constraint_count=0, acceleration_constraint_count=0, ppo_episode_cost=0.1,
                  completion_frac=1.0, ee_rmse_mm=1.0, ori_rms_deg=0.1, episode_cost=1e-5,
                  effort_rms_nm=1.0, smooth_rms_nm=1.0, saturation_frac=0.0,
                  compute_ms_median=1.0, compute_ms_p99=2.0, servo_acc_limit_pct=0.0, ee_peak_mm=2.0)
    return result | changes


def test_failure_never_receives_a_successful_partial_trajectory_score():
    result, = summarize([row(), row(failed=True, ee_rmse_mm=0.01, episode_cost=None,
                                   completion_frac=0.1, ppo_episode_cost=1000.0,
                                   acceleration_constraint_count=3)])
    assert result["failures"] == 1
    assert result["ee_rmse_mm"] is None
    assert result["episode_cost"] is None
    assert result["ori_rms_deg"] is None
    assert result["ppo_episode_cost"] == 500.05
    assert result["acceleration_violations"] == 3


def test_successes_average_per_episode_and_preserve_scenario_boundaries():
    result = summarize([row(ee_rmse_mm=1.0), row(ee_rmse_mm=3.0, ee_peak_mm=7.0),
                        row(scenario="payload_2kg", ee_rmse_mm=8.0)])
    assert result[0]["ee_rmse_mm"] == 2.0
    assert result[0]["ee_peak_mm"] == 7.0
    assert result[0]["episodes"] == 2
    assert result[1]["ee_rmse_mm"] == 8.0


def test_missing_optional_servo_telemetry_is_preserved_as_unknown():
    result, = summarize([row(servo_acc_limit_pct=None), row(servo_acc_limit_pct=None)])
    assert result["servo_acc_limit_pct"] is None
    assert result["ee_rmse_mm"] == 1.0


def test_caches_do_not_reuse_results_for_changed_checkpoints_or_benchmark(tmp_path):
    original = dict(protocol=dict(commit="a"), cases=[dict(id="same", policy_sha256="first")])
    changed_policy = dict(protocol=dict(commit="a"), cases=[dict(id="same", policy_sha256="second")])
    changed_harness = dict(protocol=dict(commit="b"), cases=original["cases"])
    assert result_cache(tmp_path, original) != result_cache(tmp_path, changed_policy)
    assert result_cache(tmp_path, original) != result_cache(tmp_path, changed_harness)
    assert result_cache(tmp_path, original) == result_cache(tmp_path, dict(reversed(list(original.items()))))


def test_residual_ablation_uses_exact_custom_gains_and_is_not_duplicated():
    config = dict(residual_base="PID+ModelFF (feasible ref)", residual_base_params=dict(kp=7.0),
                  constraint_penalty_weight=1000.0)
    cases = [dict(id="res_sac", label="Residual SAC / tracking", kind="policy", task="figure8", cost="position",
                  seed=0, config=config)]
    include_residual_bases(cases)
    assert len(cases) == 2
    assert cases[1]["params"] == dict(kp=7.0)
    assert cases[1]["controller_name"] == config["residual_base"]
    include_residual_bases(cases)
    assert len(cases) == 2


def test_demo_selection_uses_saved_validation_and_completed_current_runs():
    cases = []
    for family in ("PPO", "SAC", "Residual PPO"):
        base = dict(family=family, task="figure8", training_status="complete", experimental=False)
        cases.extend([base | dict(id=family, validation=dict(failures=0, ppo_episode_cost=2.0)),
                      base | dict(id="incomplete", training_status="interrupted",
                                  validation=dict(failures=0, ppo_episode_cost=0.0)),
                      base | dict(id="legacy", experimental=True, validation=dict(failures=0, ppo_episode_cost=0.0)),
                      base | dict(id="failed", validation=dict(failures=1, ppo_episode_cost=0.0))])
    assert choose_demo(cases) == ["PPO", "SAC", "Residual PPO"]


def test_replay_rejects_different_sample_clocks(tmp_path):
    entries = []
    for i in range(3):
        path = tmp_path / f"model{i}.npz"
        np.savez(path, t=np.array([0.002, 0.004 + i * 0.001]), q_ref=np.zeros((2, 6)))
        entries.append(dict(rollout=str(path)))
    manifest = tmp_path / "demo.json"
    manifest.write_text(json.dumps(dict(models=entries)))
    with pytest.raises(ValueError, match="sample clock"):
        load_demo(manifest)

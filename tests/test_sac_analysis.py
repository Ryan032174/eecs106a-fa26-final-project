"""Keep failed-episode error and mismatched validation separate from scored accuracy."""
import csv

from sac.analyze_run import MATCH_FIELDS, latest_progress, matched_validation, validation_rows


def test_failed_rmse_is_never_treated_as_completed_episode_accuracy(tmp_path):
    path = tmp_path / 'validation.csv'
    columns = ['transitions', 'failures', 'episodes', 'ee_rmse_mm', 'ppo_episode_cost',
               'speed_constraint_count', 'acceleration_constraint_count']
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for failures, rmse in [(1, 1.), (0, 2.)]:
            writer.writerow(dict(transitions=100000 * (2 - failures), failures=failures, episodes=6,
                                 ee_rmse_mm=rmse, ppo_episode_cost='inf' if failures else .1,
                                 speed_constraint_count=0, acceleration_constraint_count=0))
    rows = validation_rows(path)
    assert rows[0]['completed_rmse_mm'] is None and rows[0]['exact_objective'] is None
    assert rows[1]['completed_rmse_mm'] == 2.


def test_final_callback_record_wins_and_transition_limit_is_enforced(tmp_path):
    path = tmp_path / 'validation.csv'
    path.write_text('transitions,failures,episodes,ee_rmse_mm,ppo_episode_cost,speed_constraint_count,acceleration_constraint_count\n'
                    '1000000,0,6,3,.1,0,0\n1000000,0,6,2,.09,0,0\n1100000,0,6,1,.08,0,0\n')
    rows = validation_rows(path)
    assert len(rows) == 1 and rows[0]['ee_rmse_mm'] == 2.


def test_no_comparison_claim_when_validation_bank_or_scoring_differs():
    config = {field: field for field in MATCH_FIELDS}
    assert all(matched_validation(config, config).values())
    for field in MATCH_FIELDS:
        other = dict(config, **{field: 'different'})
        assert not all(matched_validation(config, other).values())
    assert not any(matched_validation({}, {}).values())


def test_sparse_csv_dumps_preserve_last_actual_training_measurements():
    progress = latest_progress([{'train/critic_loss': '.2', 'time/total_timesteps': '90000'},
                                {'train/critic_loss': '', 'validation/failures': '6', 'time/total_timesteps': '100000'}])
    assert progress['train/critic_loss'] == .2 and progress['time/total_timesteps'] == 100000

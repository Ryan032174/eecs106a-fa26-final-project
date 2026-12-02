"""Compare a SAC reward-study run with recorded PPO curves without changing training."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sac.benchmark import now, write_json

PPO_RUNS = {
    'PPO baseline': 'ppo/models/frozen/figure8_position',
    'PPO tracking': 'ppo/models/tracking_figure8_position_1m_seed0',
    'PPO tracking 1mm': 'ppo/models/tracking_1mm_bonus_figure8_position_1m_seed0',
}
MATCH_FIELDS = ('task', 'cost', 'validation_conditions', 'validation_noise_seeds', 'validation_seed',
                'cost_protocol', 'constraint_protocol', 'constraint_penalty_weight', 'policy_interface',
                'weights', 'trajectory_config', 'sensor_noise_std', 'action_scale', 'rate_hz',
                'termination', 'training_distribution')


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def validation_rows(path, limit=1_000_000):
    # The training callback evaluates again after the final gradient update.
    # Keep that final record when a step appears twice.
    by_step = {}
    for row in csv_rows(path):
        step = int(row['transitions'])
        if step <= limit:
            failures = int(row['failures'])
            by_step[step] = dict(transitions=step, failures=failures, episodes=int(row['episodes']),
                ee_rmse_mm=number(row['ee_rmse_mm']), exact_objective=number(row['ppo_episode_cost']),
                completed_rmse_mm=number(row['ee_rmse_mm']) if failures == 0 else None,
                speed_violations=int(row['speed_constraint_count']),
                acceleration_violations=int(row['acceleration_constraint_count']))
    return [by_step[step] for step in sorted(by_step)]


def matched_validation(sac_config, ppo_config):
    return {field: field in sac_config and field in ppo_config and sac_config[field] == ppo_config[field]
            for field in MATCH_FIELDS}


def latest_progress(rows):
    result = {}
    for row in rows:
        result.update({key: value for key, raw in row.items()
                       if (value := number(raw)) is not None})
    return result


def plot_diagnostics(curves, progress, report, diagnostics_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ['#a35c27', '#888888', '#2876be', '#169869']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for (label, rows), color in zip(curves.items(), colors):
        x = [row['transitions'] / 1e6 for row in rows]
        y = [row['completed_rmse_mm'] if row['completed_rmse_mm'] is not None else np.nan for row in rows]
        axes[0, 0].plot(x, y, marker='o', ms=3, color=color, label=label)
        failed = [row for row in rows if row['failures']]
        if label.startswith('SAC') and failed:
            axes[0, 0].scatter([row['transitions'] / 1e6 for row in failed],
                              [row['ee_rmse_mm'] for row in failed], marker='x', color=color,
                              label='SAC error before failure (diagnostic)')
        axes[0, 1].plot(x, [100 * row['failures'] / row['episodes'] for row in rows],
                        marker='o', ms=3, color=color, label=label)
    axes[0, 0].set(title='Validation tracking error', ylabel='TCP RMSE (mm)', yscale='log')
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].set(title='Validation failures', ylabel='Failed episodes (%)', ylim=(-3, 103))
    axes[0, 1].legend(fontsize=7)
    for ax in axes[0]:
        ax.set_xlabel('Environment transitions (millions)')
        ax.grid(alpha=.2)
    for key, label, color in [('train/critic_loss', 'SAC critic loss', '#a35c27'),
                              ('train/ent_coef', 'Entropy coefficient alpha', '#2876be')]:
        points = [(number(row.get('time/total_timesteps')), number(row.get(key))) for row in progress]
        points = [(x, y) for x, y in points if x is not None and y is not None and y > 0]
        if points:
            ax = axes[1, 0] if key.endswith('critic_loss') else axes[1, 0].twinx()
            ax.plot([x / 1e6 for x, _ in points], [y for _, y in points], color=color, alpha=.7)
            ax.set_ylabel(label, color=color)
            ax.set_yscale('log')
    axes[1, 0].set(title='Loss is measured in normalized Q-value units',
                   xlabel='Environment transitions (millions)')
    trace_path = diagnostics_dir / 'validation_error_traces.npz'
    if trace_path.exists():
        with np.load(trace_path) as traces:
            for key in sorted(traces.files):
                if key.startswith('time_'):
                    index = key.split('_')[1]
                    axes[1, 1].plot(traces[key], traces[f'position_error_mm_{index}'],
                                    label=f'Validation plant {int(index) + 1}', lw=1)
        axes[1, 1].legend(fontsize=7)
    axes[1, 1].set(title='Saved SAC checkpoint: error until completion/failure',
                   xlabel='Simulation time (s)', ylabel='TCP error (mm)')
    axes[1, 1].grid(alpha=.2)
    fig.suptitle('Figure-eight / position, seed 0 — same validation plants and scoring')
    fig.savefig(report / 'training_diagnostics.png', dpi=160)
    plt.close(fig)


def analyze(job, plan):
    model_dir = ROOT / job['run_dir']
    report = ROOT / job['report_dir']
    report.mkdir(parents=True, exist_ok=True)
    manifest = read_json(model_dir / 'sac_seed0_manifest.json')
    config = manifest['config']
    is_complete = manifest['status'] == 'complete'
    history = validation_rows(model_dir / 'sac_seed0_validation.csv', job['steps'])
    progress = csv_rows(ROOT / job['logs_dir'] / f"{job['task']}_{job['cost']}_sac_seed0_log/progress.csv")
    latest = latest_progress(progress)
    selected = read_json(model_dir / 'sac_seed0_checkpoint.json')
    step = selected.get('timesteps', 0)
    diagnostics_dir = report / (f'diagnostics_selected_step{step}' if is_complete else f'diagnostics_step{step}')
    if is_complete and os.name != 'nt' and not (diagnostics_dir / 'checkpoint_diagnostics.json').exists():
        from sac.checkpoint_diagnostics import diagnose
        diagnose(model_dir / 'sac_seed0', diagnostics_dir)
    diagnostics = read_json(diagnostics_dir / 'checkpoint_diagnostics.json')
    curves = {'SAC baseline': history}
    matches = {}
    for label, relative in PPO_RUNS.items():
        directory = ROOT / relative
        ppo_config = read_json(directory / 'ppo_seed0_manifest.json').get('config', {})
        matches[label] = matched_validation(config, ppo_config)
        if ppo_config and all(matches[label].values()):
            curves[label] = validation_rows(directory / 'ppo_seed0_validation.csv', job['steps'])

    actual = max(int(manifest['budget']['transitions']), int(latest.get('time/total_timesteps', 0)))
    normalizer_std = diagnostics.get('reward_return_std')
    analysis = dict(updated_at_utc=now(), status='final' if is_complete else 'interim', actual_steps=actual,
        planned_steps=job['steps'], selected_step=step, stop_after_current=True,
        current_validation=history[-1] if history else None, latest_training=latest,
        matched_ppo_validation=matches, validation_curves=curves,
        normalization=dict(return_std=normalizer_std, raw_shaped_1mm_reward=-.001,
                           raw_shaped_3mm_reward=-.009,
                           normalized_1_to_3mm_reward_gap=.008 / normalizer_std if normalizer_std else None),
        checkpoint_diagnostics=diagnostics, official_evaluation=read_json(report / 'summary.json'),
        caveats=['RMSE on an interrupted episode measures only the prefix before failure.',
                 'Critic loss is normalized Bellman prediction error, not position RMSE.',
                 'Training failure rate reflects stochastic actions; validation uses deterministic actions.',
                 'These are single-seed ablations, separate from the frozen three-seed benchmark.',
                 'No SAC tracking or wrist run has been trained by this stopped queue.'],
        recommendations=[
            dict(priority=1, proposal='Test the existing tracking reward with unchanged SAC settings first',
                 expected='Strongest local evidence: PPO tracking improved full-run 1M validation from 18.11 to 3.00 mm; SAC gain remains unknown',
                 compatibility='Optional reward experiment; exact selection, evaluation, environment and baseline remain unchanged'),
            dict(priority=2, proposal='If tracking still fails, test lower-entropy SAC exploration in a separate ablation',
                 suggested='Expose target_entropy; test -12 versus current -6, or a separate fixed alpha=0.001 pilot; zero actor mean initialization',
                 expected='May reduce large velocity corrections; no measured SAC accuracy estimate yet',
                 compatibility='SAC training settings only; retain six actions, action scale, observation, control rate and deterministic scorer'),
            dict(priority=3, proposal='Only after reward/exploration, compare 256x256 twin critics and SAC ReLU activation',
                 expected='More critic capacity could improve value/action gradients; current small critic loss alone is inconclusive',
                 compatibility='Declare a separate SAC architecture variant, with the same transition budget and exact objective'),
            dict(priority=4, proposal='Keep the wrist task raw reference and pose objective when checking improvements',
                 expected='Reducing RMSE alone may leave speed/acceleration violations at fast wrist speeds',
                 compatibility='Do not loosen guards, alter costs or add raw IK joint/velocity bonuses; feasible-reference control needs a separate variant')],
        proposed_success_gate=dict(validation_failures=0, validation_episodes=6, figure8_validation_rmse_mm_below=5,
                                   require_exact_objective_improvement=True, compare_all_20_heldout_and_ood_episodes=True,
                                   expected_sac_rmse='Unknown; 3-5 mm is a pilot target informed by PPO, not a prediction'),
        external_references={
            'SAC reward/entropy trade-off': 'https://stable-baselines3.readthedocs.io/en/master/modules/sac.html',
            'SAC loss and target implementation': 'https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/sac/sac.html',
            'Optional smooth exploration research': 'https://arxiv.org/abs/2005.05719'})
    write_json(report / 'analysis.json', analysis)
    columns = ['model', 'transitions', 'failures', 'episodes', 'ee_rmse_mm', 'completed_rmse_mm',
               'exact_objective', 'speed_violations', 'acceleration_violations']
    with (report / 'validation_comparison.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for label, rows in curves.items():
            writer.writerows(dict(model=label, **row) for row in rows)
    lines = [f"SAC figure-eight analysis ({analysis['status']}; {actual:,}/{job['steps']:,} steps)",
             'Only the current baseline run will finish. All three subsequent runs are cancelled.', '',
             'Observed validation (failed-episode RMSE is diagnostic only):']
    current_step = history[-1]['transitions'] if history else 0
    for label, rows in curves.items():
        matched = [row for row in rows if row['transitions'] == current_step]
        if matched:
            row = matched[-1]
            lines.append(f"  {label} at {current_step:,}: {row['failures']}/{row['episodes']} failed; "
                         f"{row['ee_rmse_mm']:.3f} mm{' before failure' if row['failures'] else ''}")
    if diagnostics:
        lines.extend(['', f"Failure causes: {diagnostics['failure_reasons']}",
                      f"Deterministic action components above 95% amplitude: {100 * diagnostics['action_saturated_component_fraction']:.2f}%",
                      f"Reward-normalization return standard deviation: {normalizer_std:.3f}",
                      f"Raw baseline reward difference between 1 and 3 mm: 0.008; normalized: {0.008 / normalizer_std:.3g}"])
    lines.extend(['', 'PPO validation at exactly 1M transitions (previous completed runs):'])
    for label, rows in curves.items():
        if label.startswith('PPO'):
            for row in rows:
                if row['transitions'] == 1_000_000:
                    lines.append(f"  {label}: {row['ee_rmse_mm']:.3f} mm; {row['failures']}/{row['episodes']} failed")
    lines.extend(['', 'Recommended future experiments (none started):'])
    for recommendation in analysis['recommendations']:
        lines.append(f"  {recommendation['priority']}. {recommendation['proposal']}. {recommendation['expected']}.")
    lines.extend(['', 'A useful next-pilot gate is zero validation failures and <5 mm RMSE at 1M, followed by the unchanged official 20-episode evaluation.',
                  'SAC RMSE after these changes cannot be estimated reliably from this failing single baseline run.',
                  'All reward trials retain the exact shared objective for selection and scoring. Existing PPO/frozen results are preserved.'])
    if analysis['official_evaluation']:
        lines.extend(['', 'Official selected-checkpoint evaluation:', json.dumps(analysis['official_evaluation'], indent=2)])
    (report / 'analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    plot_diagnostics(curves, progress, report, diagnostics_dir)
    return analysis


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', default='figure8_position_shaped_1m_seed0')
    args = parser.parse_args()
    plan = read_json(ROOT / 'sac/logs/reward_comparison_1m_seed0/plan.json')
    result = analyze(next(job for job in plan['jobs'] if job['name'] == args.job), plan)
    print(json.dumps({key: result[key] for key in ['status', 'actual_steps', 'selected_step', 'current_validation']}, indent=2))

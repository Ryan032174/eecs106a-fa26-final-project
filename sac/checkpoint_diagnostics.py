"""Read-only SAC diagnostics on the recorded validation bank and shared harness."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def diagnose(prefix, out_dir):
    import numpy as np
    import torch
    from stable_baselines3 import SAC
    from sac.benchmark import now, sha, write_json
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.env import UREnv
    from ur7e_bench.metrics import tracking_metrics, ppo_episode_cost
    from ur7e_bench.model import PlantParams
    from ur7e_bench.rl_env import _reference

    prefix, out_dir = Path(prefix), Path(out_dir)
    pair = json.loads(prefix.with_name(prefix.name + '_checkpoint.json').read_text())
    config = pair['config']
    norm_path = prefix.with_name(prefix.name + '_vecnorm.pkl')
    if sha(prefix.with_suffix('.zip')) != pair['policy_sha256'] or sha(norm_path) != pair['vecnorm_sha256']:
        raise RuntimeError('Checkpoint and normalization checksums must match before diagnostics')
    if config['algorithm'] != 'SAC' or config.get('residual_base') is not None:
        raise ValueError('Diagnostics require standalone SAC')
    torch.set_num_threads(1)
    model = SAC.load(prefix.with_suffix('.zip'), device='cpu')
    with norm_path.open('rb') as handle:
        normalization = pickle.load(handle)

    class RecordingPolicy:
        def __init__(self):
            self.actions, self.log_stds, self.q_gaps, self.clipped_obs = [], [], [], []

        def predict(self, observation, deterministic=True):
            action, state = model.predict(observation, deterministic=deterministic)
            self.actions.append(action.copy())
            self.clipped_obs.append(float(np.mean(np.abs(observation) >= normalization.clip_obs)))
            with torch.no_grad():
                obs_tensor = torch.as_tensor(observation, device='cpu').reshape(1, -1)
                mean, log_std, _ = model.actor.get_action_dist_params(obs_tensor)
                self.log_stds.append(log_std.cpu().numpy()[0])
                q1, q2 = model.critic(obs_tensor, torch.tanh(mean))
                self.q_gaps.append(float(torch.abs(q1 - q2).item()))
            return action, state

    recorder = RecordingPolicy()
    controller = PolicyController(recorder, name='SAC', interface=config['policy_interface'],
        obs_mean=normalization.obs_rms.mean, obs_var=normalization.obs_rms.var,
        clip_obs=normalization.clip_obs, eps=normalization.epsilon)
    episodes, traces = [], {}
    for index, condition in enumerate(config['validation_conditions']):
        env = UREnv(plant=PlantParams(**condition['plant']), mode='velocity',
                    sensor_noise_std=config['sensor_noise_std'], seed=config['validation_noise_seeds'][index])
        rollout = env.run(controller, _reference(condition['speed'], config['task']),
                          ori_lever_m=config['weights']['ori_lever_m'])
        metrics = tracking_metrics(rollout)
        metrics['diagnostic_ee_rmse_mm'] = metrics.pop('ee_rmse_mm')
        episodes.append(dict(condition=index, speed=condition['speed'], **metrics,
            exact_objective=ppo_episode_cost(rollout, config['constraint_penalty_weight'],
                                             ori_lever_m=config['weights']['ori_lever_m']),
            max_joint_error_rad=float(np.max(np.abs(rollout.q - rollout.q_ref)))))
        traces[f'time_{index}'] = rollout.t
        traces[f'position_error_mm_{index}'] = 1000 * np.linalg.norm(rollout.tcp - rollout.tcp_ref, axis=1)
    actions, stds = np.asarray(recorder.actions), np.exp(np.asarray(recorder.log_stds))
    return_std = float(np.sqrt(normalization.ret_rms.var + normalization.epsilon))
    summary = dict(created_at_utc=now(), checkpoint=str(prefix), selected_step=pair['timesteps'],
        policy_sha256=pair['policy_sha256'], normalization_sha256=pair['vecnorm_sha256'],
        validation_only=True, official_heldout_results=False, model_modified=False,
        failed_rmse_is_pre_failure_diagnostic=True, episodes=episodes,
        failure_reasons=dict(Counter(row['failure_reason'] for row in episodes if row['failed'])),
        reward_return_std=return_std, normalized_1_to_3mm_shaped_reward_gap=.008 / return_std,
        action_saturated_component_fraction=float(np.mean(np.abs(actions) > .95)),
        action_rms=float(np.sqrt(np.mean(actions**2))),
        correction_rms_rad_s=float(config['action_scale'] * np.sqrt(np.mean(actions**2))),
        gaussian_std_pre_tanh_median=float(np.median(stds)),
        gaussian_std_pre_tanh_p95=float(np.percentile(stds, 95)),
        twin_q_disagreement_mean=float(np.mean(recorder.q_gaps)),
        clipped_observation_fraction=float(np.mean(recorder.clipped_obs)),
        alpha=float(model.log_ent_coef.detach().exp().item()) if model.log_ent_coef is not None else float(model.ent_coef_tensor),
        caveat='Action/noise diagnostics sample deterministic validation states, not the unsaved training replay buffer')

    def finite(value):
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [finite(item) for item in value]
        if isinstance(value, (float, np.floating)):
            return float(value) if np.isfinite(value) else None
        if isinstance(value, np.integer):
            return int(value)
        return value

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'checkpoint_diagnostics.json', finite(summary))
    np.savez_compressed(out_dir / 'validation_error_traces.npz', **traces)
    return finite(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.prefix, args.out_dir)
    print(json.dumps({key: result[key] for key in ['selected_step', 'failure_reasons', 'reward_return_std',
        'action_saturated_component_fraction', 'gaussian_std_pre_tanh_median', 'alpha']}, indent=2))

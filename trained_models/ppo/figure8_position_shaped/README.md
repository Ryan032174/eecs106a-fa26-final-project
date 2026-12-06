# PPO: figure8/position - shaped

[All model experiments](../../README.md)

This experiment uses the figure8 reference and position objective in simulation.
Only the named task was used for this run.

| Recorded field | Value |
|---|---|
| Seed | 0 |
| Run status at snapshot | interrupted |
| Requested training transitions | 3000000 |
| Recorded training transitions | 1428000 |
| Selected checkpoint transitions | 1000000 |
| Training Git commit | `7f8289760c55596dd5b54256e54eb729c6362316` |
| Local source directory | `ppo/models/frozen/figure8_position` |

The selected step can precede the final training step. An interrupted run or an
in-progress snapshot is not a completed training budget.

## Controller and observations

The v1 policy observes joint position/velocity errors, measured positions/velocities, ten future joint-position displacements and the previous action (90 features).

```text
command = reference_joint_velocity + 0.5 rad/s * clip(action, -1, 1)
```

## Learning reward and scoring

Per decision: max(-1000 * mean shared stream cost, -50) - violation count. Failure additionally charges 50 * (rounded-up remaining decisions + 1).

Learning rewards differ between experiments. Compare physical errors, failures
and the shared objective instead of comparing raw training returns. Position
cost ignores orientation; pose uses the recorded orientation lever (normally
0.1 m). Effort and torque-change weights are recorded below.

## Training, normalization and checkpoint selection

Key saved settings are summarized below; full metadata remains in the checkpoint JSON. Missing fields in old metadata are not inferred from current defaults. Selection: fewest validation failures, then lowest mean ppo_episode_cost (negative raw return).

| Setting | Recorded value |
|---|---|
| envs | `4` |
| rate_hz | `50.0` |
| stream_hz | `500` |
| physics_dt | `0.001` |
| policy_interface | `"v1"` |
| observation_dim | `90` |
| preview_horizon | `10` |
| preview_dt | `0.02` |
| action_scale | `0.5` |
| norm_obs | `true` |
| norm_reward | `true` |
| sensor_noise_std | `1.5e-05` |
| validation_seed | `20000` |
| eval_every | `100000` |
| constraint_penalty_weight | `1000.0` |
| weights | `{"w_tau":1e-09,"w_dtau":1e-06,"ori_lever_m":0.0}` |
| training_distribution | `{"speeds":[0.25,0.4,0.55,0.7,0.85,1.0],"gripper_scale":[0.8,1.2],"payload_kg":[0.0,1.5],"friction_scale":[0.5,1.5]}` |
| network | `{"net_arch":{"pi":[256,256],"vf":[256,256]},"log_std_init":-1.0}` |
| learning_rate_schedule | `"constant"` |
| learning_rate | `0.0003` |
| n_steps | `1000` |
| batch_size | `1000` |
| gamma | `0.98` |
| gae_lambda | `0.95` |
| clip_range | `0.2` |
| target_kl | `0.02` |
| n_epochs | `10` |
| ent_coef | `0.0` |
| termination | `"natural completion and failure are terminal; truncated=False"` |

Exact settings, validation plants, failure guards, source hashes and package versions: [ppo_seed0_checkpoint.json](ppo_seed0_checkpoint.json).

## Evaluation and limitations

The integration evaluator uses four reserved-seed randomized plants at speeds
0.25, 0.5, 0.75 and 1.0, plus a nominal-friction/gripper plant with an unmodeled
2 kg payload at those four speeds: 20 episodes per controller/seed. Training
payload spans 0–1.5 kg. This tests dynamics robustness and speed interpolation;
it does not establish transfer to unseen trajectory shapes or hardware.
This protocol description is not evidence that every published model was
evaluated under the current code. Recorded validation at publication is below.

Use the current benchmark loader with the matching task, cost and normalization file.

```json
{
  "transitions": 1000000,
  "failures": 0,
  "episodes": 6,
  "failure_rate": 0.0,
  "episode_cost": 0.0003357773215316518,
  "training_episode_cost": 0.0003357773215316518,
  "ppo_episode_cost": 3.357773215316518,
  "speed_constraint_count": 0,
  "acceleration_constraint_count": 0,
  "ee_rmse_mm": 18.109553700416797,
  "wall_s": 2849.035785608001
}
```

## Files and replay

These links refer to the published, checksum-paired snapshot. Later local training does not update it automatically.

- [ppo_seed0.zip](ppo_seed0.zip)
- [ppo_seed0_checkpoint.json](ppo_seed0_checkpoint.json)
- [ppo_seed0_manifest.json](ppo_seed0_manifest.json)
- [ppo_seed0_vecnorm.pkl](ppo_seed0_vecnorm.pkl)

For PPO and residual PPO, run `python ppo/view.py --results-dir trained_models/ppo/figure8_position_shaped` from the repository root. The viewer selects the historical PPO adapter from metadata when needed.

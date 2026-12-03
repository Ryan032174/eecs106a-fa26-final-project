# SAC: circle/position - tracking-v3

[All model experiments](../../../README.md)

This experiment uses the circle reference and position objective in simulation.
Only the named task was used for this run.

| Recorded field | Value |
|---|---|
| Seed | 0 |
| Run status at snapshot | complete |
| Requested training transitions | 1000000 |
| Recorded training transitions | 1000000 |
| Selected checkpoint transitions | 700000 |
| Training Git commit | `43a42ce71cd3289414454f42552414adb1bbf6a6` |
| Local source directory | `sac/models/circle_seed0` |

The selected step can precede the final training step. An interrupted run or an
in-progress snapshot is not a completed training budget.

## Controller and observations

Historical direct-velocity controller with 90 fixed-scaled observations. It uses the explicit experimental adapter, not the integration v1 action mapping.

```text
command = 1.0 rad/s * clip(action, -1, 1)
```

## Learning reward and scoring

Historical positive joint/TCP/velocity kernels: exp(-joint_MSE/0.03^2) + exp(-TCP_error_squared/0.02^2) + 0.5*exp(-TCP_error_squared/0.003^2) + 0.25*exp(-velocity_MSE/0.2^2), multiplied by exp(-0.002*sum(action^2)-0.01*sum(action_change^2)-0.1*violations) and dt/0.02. Failure reward is -5.

Learning rewards differ between experiments. Compare physical errors, failures
and the shared objective instead of comparing raw training returns. Position
cost ignores orientation; pose uses the recorded orientation lever (normally
0.1 m). Effort and torque-change weights are recorded below.

## Training, normalization and checkpoint selection

Key saved settings are summarized below; full metadata remains in the checkpoint JSON. Missing fields in old metadata are not inferred from current defaults. Selection: fewest failures, then mean squared TCP RMSE.

| Setting | Recorded value |
|---|---|
| envs | `4` |
| rate_hz | `50.0` |
| stream_hz | `500` |
| physics_dt | `0.001` |
| observation_dim | `90` |
| preview_horizon | `10` |
| preview_dt | `0.02` |
| action_scale | `1.0` |
| norm_obs | `false` |
| norm_reward | `false` |
| sensor_noise_std | `0.0001` |
| validation_seed | `20000` |
| eval_every | `100000` |
| constraint_penalty_weight | `1000.0` |
| weights | `{"w_tau":1e-09,"w_dtau":1e-06,"ori_lever_m":0.0}` |
| training_reset | `{"episode_steps":128,"random_start_probability":0.8,"initial_error_std":0.015,"plant_refresh_episodes":8}` |
| training_distribution | `{"speeds":[0.25,0.4,0.55,0.7,0.85,1.0],"gripper_scale":[0.8,1.2],"payload_kg":[0.0,1.5],"friction_scale":[0.5,1.5]}` |
| network | `{"net_arch":{"pi":[128,128],"qf":[128,128]},"activation_fn":"Tanh","n_critics":2}` |
| learning_rate | `0.0003` |
| batch_size | `256` |
| gamma | `0.98` |
| ent_coef | `"auto_0.01"` |
| buffer_size | `300000` |
| learning_starts | `5000` |
| gradient_steps | `-1` |
| tau | `0.005` |
| termination | `"natural completion and failure terminal; training fragment time limits truncated"` |

Exact settings, validation plants, failure guards, source hashes and package versions: [sac_seed0_checkpoint.json](sac_seed0_checkpoint.json).

## Evaluation and limitations

The integration evaluator uses four reserved-seed randomized plants at speeds
0.25, 0.5, 0.75 and 1.0, plus a nominal-friction/gripper plant with an unmodeled
2 kg payload at those four speeds: 20 episodes per controller/seed. Training
payload spans 0–1.5 kg. This tests dynamics robustness and speed interpolation;
it does not establish transfer to unseen trajectory shapes or hardware.
This protocol description is not evidence that every published model was
evaluated under the current code. Recorded validation at publication is below.

This is an experimental tracking-v3 circle model with historical noise/reset/control settings. Use its explicit experimental loader and keep its results separate from the integration benchmark.

```json
{
  "transitions": 700000,
  "failures": 0,
  "episodes": 6,
  "failure_rate": 0.0,
  "episode_cost": 2.1793983624733475e-05,
  "training_episode_cost": 2.1793983624733475e-05,
  "ppo_episode_cost": 333.5512731695806,
  "speed_constraint_count": 0,
  "acceleration_constraint_count": 2,
  "ee_rmse_mm": 2.355724272175993,
  "position_mse_m2": 5.608973550589414e-06,
  "wall_s": 11621.303988073
}
```

## Files and replay

These links refer to the published, checksum-paired snapshot. Later local training does not update it automatically.

- [sac_seed0.zip](sac_seed0.zip)
- [sac_seed0_checkpoint.json](sac_seed0_checkpoint.json)
- [sac_seed0_manifest.json](sac_seed0_manifest.json)
- [sac_seed0_vecnorm.pkl](sac_seed0_vecnorm.pkl)

SAC loader paths and experimental opt-in are documented in the linked model index. Local residual experiments use residual_ppo/train.py and the official evaluator.

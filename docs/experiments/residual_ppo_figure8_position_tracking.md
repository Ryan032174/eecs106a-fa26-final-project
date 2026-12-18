# Residual PPO: figure8/position - tracking

[All model experiments](../../trained_models/README.md)

This experiment uses the figure8 reference and position objective in simulation.
Only the named task was used for this run.

| Recorded field | Value |
|---|---|
| Seed | 0 |
| Run status at snapshot | complete |
| Requested training transitions | 1000000 |
| Recorded training transitions | 1000000 |
| Selected checkpoint transitions | 100000 |
| Training Git commit | `not recorded` |
| Local source directory | `results/_tmp_residual_ppo_push/residual_ppo/models/figure8_position_tracking` |

The selected step can precede the final training step. An interrupted run or an
in-progress snapshot is not a completed training budget.

## Controller and observations

The 90 v1 features use the feasible reference tracked by the base; physical costs use the original task. The residual is held at 50 Hz while the base updates at 500 Hz.

```text
command = shared_servo_limiter(base_command + residual_scale * clip(action, -1, 1))
```

## Learning reward and scoring

Negative millimetre shared-cost reward: C=min(30, min(25,log(1+c/0.001^2)) + 0.002*sum((v/0.02)^2) + 0.01*sum(((v-v_previous)/0.02)^2) + 5*violations); r=-C*dt/0.02. v is the residual in rad/s. Failure charges 30 per missing decision plus 100. Pose orientation, effort and torque changes remain inside c; no raw infeasible-joint bonus is added.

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
| base_rate_hz | `500.0` |
| stream_hz | `500` |
| physics_dt | `0.001` |
| policy_interface | `"v1"` |
| observation_dim | `90` |
| preview_horizon | `10` |
| preview_dt | `0.02` |
| action_scale | `0.05` |
| norm_obs | `true` |
| norm_reward | `true` |
| sensor_noise_std | `1.5e-05` |
| validation_seed | `20000` |
| eval_every | `100000` |
| constraint_penalty_weight | `1000.0` |
| weights | `{"w_tau":1e-09,"w_dtau":1e-06,"ori_lever_m":0.0}` |
| training_distribution | `{"speeds":[0.25,0.4,0.55,0.7,0.85,1.0],"gripper_scale":[0.8,1.2],"payload_kg":[0.0,1.5],"friction_scale":[0.5,1.5]}` |
| network | `{"net_arch":{"pi":[256,256],"vf":[256,256]},"log_std_init":-2.0}` |
| optimizer | `{"implementation":"stable_baselines3.PPO","actor_learning_rate_initial":0.0003,"actor_learning_rate_final":0.0003,"critic_learning_rate":"same as actor","critic_continues_after_actor_kl_stop":false}` |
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
| residual_base | `"PID+ModelFF (feasible ref)"` |
| residual_base_params | `{"kp":26.74211479429348,"ki":1599.7140556783609,"kd":2.2195826945706054,"i_limit":0.13261950502793612,"plan_w_ori":0.0001}` |
| residual_scale | `0.05` |
| residual_base_selection | `"tuned; training seed modulo tuning runs"` |
| residual_base_gains_file | `"tuned_gains_velocity_dr.json"` |
| residual_base_tuning_seed | `0` |
| termination | `"natural completion and failure are terminal; truncated=False"` |

Exact settings and validation conditions are in `results/_tmp_residual_ppo_push/residual_ppo/models/figure8_position_tracking/ppo_seed0_checkpoint.json` in the local run output. This document is a setup summary; live progress is recorded in that run's manifest.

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
  "transitions": 100000,
  "failures": 0,
  "episodes": 6,
  "failure_rate": 0.0,
  "episode_cost": 2.6195761897994283e-07,
  "training_episode_cost": 2.6195761897994283e-07,
  "ppo_episode_cost": 0.002619576189799428,
  "speed_constraint_count": 0,
  "acceleration_constraint_count": 0,
  "ee_rmse_mm": 0.35161848011605557,
  "ori_rms_deg": 0.03190678016769376,
  "wall_s": 518.8780474190007
}
```

## Files and replay

This document describes the local experiment observed on December 3, 2026. Its live status may advance; inspect its manifest and queue logs for current progress.

Local run directory: `results/_tmp_residual_ppo_push/residual_ppo/models/figure8_position_tracking`. No policy bundle for this run is published in trained_models yet.

SAC loader paths and experimental opt-in are documented in the linked model index. Local residual experiments use residual_ppo/train.py and the official evaluator.

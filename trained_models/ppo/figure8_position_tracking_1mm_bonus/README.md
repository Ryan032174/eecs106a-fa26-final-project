# PPO: figure8/position — tracking_1mm_bonus

[All model experiments](../../README.md)

This experiment uses the figure8 reference and position objective in simulation.
The wrist reference sweeps near a singularity; figure8 is a fixed-orientation figure-eight;
circle is the historical circular tracking task. Only the named task was used for this run.

| Recorded field | Value |
|---|---|
| Seed | 0 |
| Run status at snapshot | complete |
| Requested training transitions | 1000000 |
| Recorded training transitions | 1000000 |
| Selected checkpoint transitions | 1000000 |
| Training Git commit | `fd75953e36e9d0a54acc3a907e5285879cfa53b8` |
| Local source directory | `ppo/models/tracking_1mm_bonus_figure8_position_1m_seed0` |

The selected step can precede the final training step. An interrupted run or an
in-progress snapshot is not a completed training budget.

## Controller and observations

The v1 policy observes joint position/velocity errors, measured positions/velocities, ten future joint-position displacements and the previous action (90 features).

```text
command = reference_joint_velocity + 0.5 rad/s * clip(action, -1, 1)
```

## Learning reward and scoring

(0.75*exp(-g/0.02^2) + 0.5*exp(-g/0.003^2) + 0.25*exp(-g/0.001^2)) * exp(-(weighted effort + weighted torque changes)/0.01^2 - 0.1*violations) * dt/0.02. g is mean geometric position/pose cost; failure reward is -5.

Learning rewards differ between experiments. Compare physical errors, failures
and the shared objective instead of comparing raw training returns. Position
cost ignores orientation; pose uses the recorded orientation lever (normally
0.1 m). Effort and torque-change weights are recorded below.

## Training, normalization and checkpoint selection

The exact saved settings below include network sizes, optimization settings,
normalization, plant/speed randomization, reset behavior, failure guards and
validation conditions where those fields were recorded. Missing fields in old
metadata are not inferred from current defaults. Selection: fewest validation failures, then lowest mean ppo_episode_cost (negative raw return).

```json
{
  "mode": "velocity",
  "rate_hz": 50.0,
  "stream_hz": 500,
  "physics_dt": 0.001,
  "envs": 4,
  "environment_seeds": [
    0,
    1,
    2,
    3
  ],
  "policy_interface": "v1",
  "observation_dim": 90,
  "preview_horizon": 10,
  "preview_dt": 0.02,
  "action_scale": 0.5,
  "residual_base": null,
  "residual_base_params": null,
  "residual_scale": null,
  "residual_base_gains_file": null,
  "residual_base_gains_sha256": null,
  "residual_base_tuning_seed": null,
  "ppo": {
    "n_steps": 1000,
    "batch_size": 1000,
    "learning_rate": 0.0003,
    "gamma": 0.98,
    "gae_lambda": 0.95,
    "ent_coef": 0.0,
    "clip_range": 0.2,
    "target_kl": 0.02,
    "n_epochs": 10,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "normalize_advantage": true,
    "policy_kwargs": {
      "net_arch": {
        "pi": [
          256,
          256
        ],
        "vf": [
          256,
          256
        ]
      },
      "log_std_init": -1.0
    }
  },
  "optimizer": {
    "implementation": "stable_baselines3.PPO",
    "actor_learning_rate_initial": 0.0003,
    "actor_learning_rate_final": 0.0003,
    "critic_learning_rate": "same as actor",
    "critic_continues_after_actor_kl_stop": false
  },
  "lr_schedule": "constant",
  "norm_obs": true,
  "norm_reward": true,
  "clip_obs": 10.0,
  "clip_reward": 100.0,
  "sensor_noise_std": 1.5e-05,
  "training_distribution": {
    "speeds": [
      0.25,
      0.4,
      0.55,
      0.7,
      0.85,
      1.0
    ],
    "gripper_scale": [
      0.8,
      1.2
    ],
    "payload_kg": [
      0.0,
      1.5
    ],
    "friction_scale": [
      0.5,
      1.5
    ]
  },
  "termination": "natural completion and failure are terminal; truncated=False",
  "failure_policy": {
    "joint_error_rad": 0.5,
    "max_stream_cost": 0.05,
    "failure_cost": 0.05,
    "benchmark_failure_cost": "infinity"
  },
  "cost_protocol": "stream-cost-v1",
  "constraint_protocol": "mpc-constraints-v1",
  "constraint_penalty_weight": 1000.0,
  "weights": {
    "w_tau": 1e-09,
    "w_dtau": 1e-06,
    "ori_lever_m": 0.0
  },
  "training_reward_profile": "tracking_1mm_bonus-v1",
  "training_reward_parameters": {
    "broad_width_m": 0.02,
    "mid_width_m": 0.003,
    "fine_width_m": 0.001,
    "broad_weight": 0.75,
    "mid_weight": 0.5,
    "fine_weight": 0.25,
    "regularization_scale_m2": 0.0001,
    "violation_exponent": 0.1,
    "failure_reward": -5.0,
    "maximum_successful_reward": 1.5,
    "interval_s": 0.02,
    "raw_joint_reference_bonus": false,
    "geometry": "TCP position plus pose orientation when requested",
    "regularization": "shared weighted effort and torque-change costs, outside tracking kernels"
  },
  "validation_seed": 20000,
  "validation_conditions": [
    {
      "plant": {
        "gripper_mass_kg": 1.0814658747478125,
        "extra_payload_kg": 1.3529978213383085,
        "viscous": [
          0.2618304235963745,
          0.5932082711512496,
          0.5921616466698099,
          0.06571996174027703,
          0.055184733414894716,
          0.0513008976552835
        ],
        "coulomb": [
          1.0658418685722726,
          1.3348190591813087,
          0.72827325397215,
          0.18069826761642624,
          0.2798491645496987,
          0.22458257864079922
        ],
        "armature_scale": 1.0,
        "link_mass_scale": 1.0
      },
      "speed": 0.7
    },
    {
      "plant": {
        "gripper_mass_kg": 0.8830564634534094,
        "extra_payload_kg": 1.1670654758364263,
        "viscous": [
          0.26663410440637886,
          0.7376556142889017,
          0.3140911966968927,
          0.1489641941360545,
          0.0691589035443435,
          0.06506070978572005
        ],
        "coulomb": [
          1.3699808373805207,
          1.0298094785698302,
          0.5292163910882882,
          0.11841430196547933,
          0.12583869599871308,
          0.23064066983347475
        ],
        "armature_scale": 1.0,
        "link_mass_scale": 1.0
      },
      "speed": 0.85
    },
    {
      "plant": {
        "gripper_mass_kg": 1.0091363975234553,
        "extra_payload_kg": 0.9359105620670275,
        "viscous": [
          0.3865279187866523,
          0.3312356961913839,
          0.7170772135758834,
          0.11207321082810316,
          0.10164268887367545,
          0.09378500113906611
        ],
        "coulomb": [
          1.2619399269556204,
          0.5025298109458176,
          0.7105840934092786,
          0.2502564592183875,
          0.13504352311722517,
          0.15548563134681626
        ],
        "armature_scale": 1.0,
        "link_mass_scale": 1.0
      },
      "speed": 0.7
    },
    {
      "plant": {
        "gripper_mass_kg": 1.2630058722012338,
        "extra_payload_kg": 0.9875886354585492,
        "viscous": [
          0.4641414069750124,
          0.4799508063913837,
          0.6011762654444083,
          0.1402873277053021,
          0.10113875294170703,
          0.1287530134017547
        ],
        "coulomb": [
          1.1460715125191232,
          0.5788753853076022,
          1.137251007613699,
          0.27176887626820706,
          0.13045425202673733,
          0.2399264941726524
        ],
        "armature_scale": 1.0,
        "link_mass_scale": 1.0
      },
      "speed": 0.25
    },
    {
      "plant": {
        "gripper_mass_kg": 1.2612211295217892,
        "extra_payload_kg": 1.2014548967329741,
        "viscous": [
          0.6534884477140456,
          0.3024011254624479,
          0.4375950040901366,
          0.1479242364947873,
          0.07343790676166766,
          0.07151985078864671
        ],
        "coulomb": [
          1.4198370047741844,
          0.7665173118730462,
          1.4236200221820905,
          0.11920501746907988,
          0.288288849148192,
          0.1556512642487708
        ],
        "armature_scale": 1.0,
        "link_mass_scale": 1.0
      },
      "speed": 0.7
    },
    {
      "plant": {
        "gripper_mass_kg": 1.0342042704232246,
        "extra_payload_kg": 0.06652296617753306,
        "viscous": [
          0.3878893423156156,
          0.6982271065710746,
          0.6718132116135145,
          0.08492784468567342,
          0.12094243240689023,
          0.08862570878725334
        ],
        "coulomb": [
          0.6746186191597342,
          0.8792493774995432,
          1.2237892238350165,
          0.20453283080127327,
          0.2919994484889605,
          0.20973716260910547
        ],
        "armature_scale": 1.0,
        "link_mass_scale": 1.0
      },
      "speed": 0.4
    }
  ],
  "validation_noise_seeds": [
    30000,
    30001,
    30002,
    30003,
    30004,
    30005
  ],
  "eval_every": 100000,
  "selection": "fewest validation failures, then lowest mean ppo_episode_cost (negative raw return)",
  "device": "cpu",
  "torch_threads": 1
}
```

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
  "episode_cost": 3.7622499186406184e-06,
  "training_episode_cost": 3.7622499186406184e-06,
  "ppo_episode_cost": 0.03762249918640618,
  "speed_constraint_count": 0,
  "acceleration_constraint_count": 0,
  "ee_rmse_mm": 0.9228630265144191,
  "ori_rms_deg": 5.484136814729161,
  "wall_s": 3977.0849053990023
}
```

## Files and replay

These links refer to the published, checksum-paired snapshot. Later local training does not update it automatically.

- [ppo_seed0.zip](ppo_seed0.zip)
- [ppo_seed0_checkpoint.json](ppo_seed0_checkpoint.json)
- [ppo_seed0_manifest.json](ppo_seed0_manifest.json)
- [ppo_seed0_vecnorm.pkl](ppo_seed0_vecnorm.pkl)

For PPO and residual PPO, run `python ppo/view.py --results-dir trained_models/ppo/figure8_position_tracking_1mm_bonus` from the repository root. The viewer selects the historical PPO adapter from metadata when needed.

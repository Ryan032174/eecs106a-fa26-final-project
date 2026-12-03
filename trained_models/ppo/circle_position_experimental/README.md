# PPO: circle/position — tracking-v3

[All model experiments](../../README.md)

This experiment uses the circle reference and position objective in simulation.
The wrist reference sweeps near a singularity; figure8 is a fixed-orientation figure-eight;
circle is the historical circular tracking task. Only the named task was used for this run.

| Recorded field | Value |
|---|---|
| Seed | 0 |
| Run status at snapshot | complete |
| Requested training transitions | 1500000 |
| Recorded training transitions | 1500000 |
| Selected checkpoint transitions | 1200000 |
| Training Git commit | `8119a1f3ee4a81c96d5bffe530084abb16ee3764` |
| Local source directory | `ppo/models/ppo_pure_circle_1p5m_seed0` |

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

The exact saved settings below include network sizes, optimization settings,
normalization, plant/speed randomization, reset behavior, failure guards and
validation conditions where those fields were recorded. Missing fields in old
metadata are not inferred from current defaults. Selection: fewest failures, then mean squared TCP RMSE.

```json
{
  "mode": "velocity",
  "rate_hz": 50.0,
  "stream_hz": 500,
  "physics_dt": 0.001,
  "envs": 8,
  "environment_seeds": [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7
  ],
  "observation_dim": 90,
  "preview_horizon": 10,
  "preview_dt": 0.02,
  "action_scale": 1.0,
  "control_config": {
    "mode": "pure_ppo",
    "velocity_scale": 1.0
  },
  "ppo": {
    "n_steps": 250,
    "batch_size": 500,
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
          128,
          128
        ],
        "vf": [
          128,
          128
        ]
      },
      "log_std_init": -1.8
    }
  },
  "learning_rate_final": 3e-05,
  "norm_obs": false,
  "norm_reward": true,
  "clip_obs": 10.0,
  "sensor_noise_std": 0.0001,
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
  "training_reset": {
    "episode_steps": 128,
    "random_start_probability": 0.8,
    "initial_error_std": 0.015,
    "plant_refresh_episodes": 8
  },
  "termination": "natural completion and failure terminal; training fragment time limits truncated",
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
  "validation_seed": 20000,
  "validation_conditions": [
    {
      "plant": {
        "gripper_mass_kg": 1.0107157707923482,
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
        "gripper_mass_kg": 0.8252864144424387,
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
        "gripper_mass_kg": 0.9431181285265937,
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
        "gripper_mass_kg": 1.1803793198142372,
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
        "gripper_mass_kg": 1.178711336001672,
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
        "gripper_mass_kg": 0.966546047124509,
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
  "selection": "fewest failures, then mean squared TCP RMSE",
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

This is an experimental tracking-v3 circle model with historical noise/reset/control settings. Use its explicit experimental loader and keep its results separate from the integration benchmark.

```json
{
  "transitions": 1200000,
  "failures": 0,
  "episodes": 6,
  "failure_rate": 0.0,
  "episode_cost": 1.386815646826384e-06,
  "training_episode_cost": 1.386815646826384e-06,
  "ppo_episode_cost": 0.013868156468263842,
  "speed_constraint_count": 0,
  "acceleration_constraint_count": 0,
  "ee_rmse_mm": 0.5839508700471101,
  "position_mse_m2": 3.4924120641228006e-07,
  "wall_s": 2710.070587764
}
```

## Files and replay

These links refer to the published, checksum-paired snapshot. Later local training does not update it automatically.

- [ppo_seed0.zip](ppo_seed0.zip)
- [ppo_seed0_checkpoint.json](ppo_seed0_checkpoint.json)
- [ppo_seed0_manifest.json](ppo_seed0_manifest.json)
- [ppo_seed0_vecnorm.pkl](ppo_seed0_vecnorm.pkl)

For PPO and residual PPO, run `python ppo/view.py --results-dir trained_models/ppo/circle_position_experimental` from the repository root. The viewer selects the historical PPO adapter from metadata when needed.

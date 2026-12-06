# Residual PPO: circle/position - shaped

[All model experiments](../../README.md)

This experiment trains a PPO correction on top of `PID+ModelFF (feasible ref)` on the
circle reference with the position objective, using the `shaped` reward.

| Recorded field | Value |
|---|---|
| Seed | 0 |
| Run status at snapshot | complete |
| Requested training transitions | 1000000 |
| Recorded training transitions | 1000000 |
| Selected checkpoint transitions | 900000 |
| Residual scale | 0.05 rad/s per unit action |
| Base controller | PID+ModelFF (feasible ref), fixed candidate (kp=30, ki=500, kd=1, i_limit=0.05); not tuned |
| Training device | cuda (Colab T4) |
| Training wall time | 5044 s |
| Source directory | `residual_ppo/models/circle_position_shaped_seed0` |

## Files

- `ppo_seed0.zip`: selected policy (step 900,000). Its checksum matches `ppo_seed0_checkpoint.json`.
- `ppo_seed0_vecnorm.pkl`: observation normalization for the selected policy. Keep it with the policy.
- `ppo_seed0_checkpoint.json` and `ppo_seed0_manifest.json`: checkpoint and run metadata.

Only the selected policy is published. Intermediate checkpoints, the final policy, and
TensorBoard logs stay local.

## Held-out evaluation (seed 9999, speeds 0.25x to 1.0x)

Reported as position RMSE in mm, mean over plants. The base column is the same
fixed-candidate controller without the residual.

| Scenario | Speed | Base | Residual PPO |
|---|---:|---:|---:|
| Held-out randomized plants (4) | 0.25x | 0.104 | 0.090 |
| Held-out randomized plants (4) | 1.0x | 0.220 | 0.151 |
| +2 kg payload, out of distribution (1) | 1.0x | 0.378 | 0.270 |

Zero failed episodes and zero speed or acceleration violations in 40 episodes. The
sample is small: four held-out plants and one out-of-distribution plant.

Full reports: [`residual_ppo/reports/circle_position_shaped_seed0`](../../../residual_ppo/reports/circle_position_shaped_seed0/).

Run with `residual_ppo/evaluate.py` or `ur7e_bench.controllers.learned.load_ppo` using this
directory and the matching normalization file.

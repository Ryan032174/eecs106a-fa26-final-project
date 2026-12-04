# Checks of the protocol against the frozen results

L2 position RMSE in mm at 1.0x, held-out plants (+2 kg payload in brackets); median over tuning seeds of the mean over plants; FAIL if any run failed; '-' = not run. See scripts/summarize_checks.py for what each check changes.

| check | task | controller | frozen | check |
|---|---|---|---|---|
| hardware rate 100 Hz | figure-8 | PID+g | 0.39 (0.45) | 0.42 (0.50) |
| hardware rate 100 Hz | figure-8 | PID+ModelFF (feasible ref) | 0.54 (0.57) | 0.45 (0.45) |
| hardware rate 100 Hz | figure-8 | MPC (feasible ref) | 0.21 (0.36) | 0.30 (0.45) |
| matched 50 Hz | figure-8 | MPC (feasible ref) | 0.21 (0.36) | 0.45 (0.81) |
| matched 50 Hz | figure-8 | NMPC | 0.46 (0.44) | 0.53 (0.52) |
| matched 50 Hz | figure-8 | PID+g (feasible ref) | 0.45 (0.52) | 0.56 (0.68) |
| matched 50 Hz | figure-8 | PID+ModelFF (feasible ref) | 0.54 (0.57) | 0.45 (0.63) |
| matched 50 Hz | figure-8 | VelPID+FF (feasible ref) | 0.73 (0.94) | 2.08 (2.48) |
| PPO at 100 Hz | figure-8 | PPO (tracking reward) | 1.38 (3.19) | 2.04 (2.78) |
| PPO at 250 Hz | figure-8 | PPO (tracking reward) | 1.38 (3.19) | 7.26 (8.60) |
| PPO on feasible ref | figure-8 | PPO (tracking reward) | 1.38 (3.19) | 1.80 (2.50) |
| PPO on feasible ref | wrist (pose) | PPO (tracking reward) | FAIL (FAIL) | 18.87 (FAIL) |
| PPO 5M steps (5x) | figure-8 | PPO (tracking reward) | 1.38 (3.19) | 1.63 (2.70) |
| 20 held-out plants | figure-8 | MPC (feasible ref) | 0.21 (0.36) | 0.19 (0.36) |
| 20 held-out plants | figure-8 | NMPC | 0.46 (0.44) | 0.48 (0.44) |
| 20 held-out plants | figure-8 | PID+g (feasible ref) | 0.45 (0.52) | 0.46 (0.52) |
| 20 held-out plants | figure-8 | PID+ModelFF (feasible ref) | 0.54 (0.57) | 0.56 (0.57) |
| 20 held-out plants | figure-8 | PPO residual | 0.52 (0.49) | 0.53 (0.49) |
| 20 held-out plants | figure-8 | PPO (tracking reward) | 1.38 (3.19) | 1.47 (3.19) |
| 20 held-out plants | figure-8 | SAC (tracking reward) | 10.38 (10.21) | 10.58 (10.21) |
| 20 held-out plants | wrist (pose) | MPC (feasible ref) | 0.64 (0.97) | 0.64 (0.97) |
| 20 held-out plants | wrist (pose) | NMPC | 0.62 (0.73) | 0.62 (0.73) |
| 20 held-out plants | wrist (pose) | PID+ModelFF (feasible ref) | 2.77 (3.70) | 2.76 (3.70) |
| 20 held-out plants | wrist (pose) | PPO residual | 2.66 (3.59) | 2.65 (3.59) |
| MPC speed bound 0.95 pi | figure-8 | MPC (feasible ref) | 0.21 (0.36) | 0.21 (0.36) |
| MPC speed bound 0.95 pi | figure-8 | NMPC | 0.46 (0.44) | 0.46 (0.44) |
| MPC speed bound 0.95 pi | figure-8 | MPC | 0.33 (0.37) | 0.33 (0.37) |
| MPC speed bound 0.95 pi | wrist (pose) | MPC (feasible ref) | 0.64 (0.97) | 2.31 (2.99) |
| MPC speed bound 0.95 pi | wrist (pose) | NMPC | 0.62 (0.73) | FAIL (FAIL) |
| MPC speed bound 0.95 pi | wrist (pose) | MPC | 15.41 (15.71) | 18.20 (FAIL) |
| wider ranges | figure-8 | PID+g | 0.39 (0.45) | 0.63 (0.90) |
| wider ranges | figure-8 | PID+g (feasible ref) | 0.45 (0.52) | 0.45 (0.55) |
| wider ranges | figure-8 | PID+ModelFF (feasible ref) | 0.54 (0.57) | 0.54 (0.67) |
| wider ranges | wrist (pose) | PID+g | FAIL (FAIL) | FAIL (FAIL) |
| wider ranges | wrist (pose) | PID+g (feasible ref) | 3.55 (4.04) | 4.06 (4.48) |
| wider ranges | wrist (pose) | PID+ModelFF (feasible ref) | 2.77 (3.70) | 2.94 (3.56) |
| fresh noise | figure-8 | MPC (feasible ref) | 0.21 (0.36) | 0.21 (0.36) |
| fresh noise | figure-8 | NMPC | 0.46 (0.44) | 0.46 (0.44) |
| fresh noise | figure-8 | PID+g (feasible ref) | 0.45 (0.52) | 0.45 (0.52) |
| fresh noise | figure-8 | PID+ModelFF (feasible ref) | 0.54 (0.57) | 0.54 (0.57) |
| fresh noise | figure-8 | PPO residual | 0.52 (0.49) | 0.52 (0.49) |
| fresh noise | figure-8 | PPO (tracking reward) | 1.38 (3.19) | 1.38 (3.19) |
| fresh noise | figure-8 | SAC (tracking reward) | 10.38 (10.21) | 10.38 (10.21) |
| fresh noise | wrist (pose) | MPC (feasible ref) | 0.64 (0.97) | 0.64 (0.97) |
| fresh noise | wrist (pose) | NMPC | 0.62 (0.73) | 0.62 (0.73) |
| fresh noise | wrist (pose) | PID+ModelFF (feasible ref) | 2.77 (3.70) | 2.77 (3.70) |
| fresh noise | wrist (pose) | PPO residual | 2.66 (3.59) | 2.66 (3.59) |
| fresh noise | torque figure-8 | MPC (feasible ref) | 0.22 (0.42) | 0.23 (0.42) |
| fresh noise | torque figure-8 | CTC (feasible ref) | 0.56 (0.59) | 0.55 (0.60) |
| fresh noise | torque figure-8 | PPO on torques t1 | 2.57 (3.03) | 2.57 (3.04) |
| fresh noise | torque figure-8 | PPO on torques t2 | 1.23 (2.16) | 1.23 (2.16) |

## Reproduction of the frozen RL results (same noise as the frozen evaluation)

| policy | episodes compared | max abs difference of L2 position RMSE (mm) | reproduces |
|---|---|---|---|
| PPO (tracking reward), figure-8 | 60 of 60 | 0.00e+00 | yes |
| PPO residual, figure-8 | 60 of 60 | 0.00e+00 | yes |
| SAC (tracking reward), figure-8 | 60 of 60 | 0.00e+00 | yes |
| PPO (tracking reward), wrist | 60 of 60 | 0.00e+00 | yes |
| PPO residual, wrist | 60 of 60 | 0.00e+00 | yes |
| SAC (tracking reward), wrist | 60 of 60 | 0.00e+00 | yes |
| PPO on torques t1, figure-8 | 60 of 60 | 0.00e+00 | yes |
| PPO on torques t2, figure-8 | 60 of 60 | 0.00e+00 | yes |

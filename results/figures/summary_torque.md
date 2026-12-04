# torque interface: position RMSE, L2 (mm), median over tuning seeds

## figure8: held-out randomized plants

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| PID+FF | 0.20 | 0.32 | 0.41 | 0.49 |
| CTC | 0.19 | 0.32 | 0.43 | 0.54 |
| MPC | 0.15 | 0.22 | 0.29 | 0.37 |
| NMPC | 0.16 | 0.24 | 0.30 | 0.37 |
| PID+FF (feasible ref) | 0.21 | 0.33 | 0.44 | 0.53 |
| CTC (feasible ref) | 0.19 | 0.32 | 0.43 | 0.56 |
| PID+g | 0.19 | 0.32 | 0.42 | 0.50 |
| PID+g (feasible ref) | 0.21 | 0.33 | 0.43 | 0.56 |
| MPC (feasible ref) | 0.13 | 0.16 | 0.18 | 0.22 |
| PPO on torques t1 (tracking reward) | 1.31 | 1.28 | 1.84 | 2.57 |
| PPO on torques t2 (PD-target actions) | 0.93 | 0.94 | 0.97 | 1.23 |

## figure8: unmodeled +2 kg payload (out of distribution)

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| PID+FF | 0.34 | 0.49 | 0.56 | 0.67 |
| CTC | FAIL | FAIL | FAIL | FAIL |
| MPC | 0.19 | 0.27 | 0.35 | 0.45 |
| NMPC | 0.21 | 0.28 | 0.36 | 0.46 |
| PID+FF (feasible ref) | 0.38 | 0.51 | 0.64 | 0.71 |
| CTC (feasible ref) | 0.28 | 0.44 | 0.53 | 0.59 |
| PID+g | 0.37 | 0.52 | 0.60 | 0.72 |
| PID+g (feasible ref) | 0.43 | 0.57 | 0.66 | 0.80 |
| MPC (feasible ref) | 0.21 | 0.27 | 0.33 | 0.42 |
| PPO on torques t1 (tracking reward) | 1.36 | 1.50 | 2.06 | 3.03 |
| PPO on torques t2 (PD-target actions) | 1.20 | 1.19 | 1.66 | 2.16 |

## wrist: held-out randomized plants

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| PID+FF | 48.63 | 53.85 | FAIL | FAIL |
| CTC | 37.64 | 40.96 | FAIL | FAIL |
| MPC | 0.06 | 0.11 | 5.28 | 16.57 |
| NMPC | 0.17 | 0.24 | 0.29 | FAIL |
| PID+FF (feasible ref) | 0.20 | 0.27 | 0.32 | 0.37 |
| CTC (feasible ref) | 0.20 | 0.28 | 0.32 | 0.36 |
| PID+g | FAIL | FAIL | FAIL | FAIL |
| PID+g (feasible ref) | 0.20 | 0.28 | 0.32 | 0.37 |
| MPC (feasible ref) | 0.09 | 0.14 | 0.18 | 0.22 |

## wrist: unmodeled +2 kg payload (out of distribution)

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| PID+FF | FAIL | FAIL | FAIL | FAIL |
| CTC | FAIL | FAIL | FAIL | FAIL |
| MPC | 0.09 | 0.13 | 5.30 | 16.59 |
| NMPC | 0.36 | 0.48 | 0.56 | 0.64 |
| PID+FF (feasible ref) | 0.56 | 0.74 | 0.84 | 0.93 |
| CTC (feasible ref) | 0.61 | 0.79 | 0.89 | 0.99 |
| PID+g | FAIL | FAIL | FAIL | FAIL |
| PID+g (feasible ref) | 0.59 | 0.68 | 0.75 | 0.88 |
| MPC (feasible ref) | 0.16 | 0.22 | 0.27 | 0.31 |

## wrist, pose cost: held-out randomized plants

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| PID+FF | 48.63 | 53.85 | FAIL | FAIL |
| CTC | 37.64 | 40.96 | FAIL | FAIL |
| MPC | 0.07 | 0.11 | 5.32 | 16.66 |
| NMPC | 0.11 | 0.16 | 0.37 | 0.88 |
| PID+FF (feasible ref) | 0.21 | 0.28 | 0.40 | 0.70 |
| CTC (feasible ref) | 0.25 | 0.34 | 0.45 | 0.73 |
| PID+g | FAIL | FAIL | FAIL | FAIL |
| PID+g (feasible ref) | 0.21 | 0.29 | 0.40 | 0.70 |
| MPC (feasible ref) | 0.10 | 0.15 | 0.28 | 0.62 |
| PPO on torques t1 (tracking reward) | 2.16 | 3.86 | FAIL | FAIL |
| PPO on torques t2 (PD-target actions) | 2.10 | 3.04 | FAIL | FAIL |

## wrist, pose cost: unmodeled +2 kg payload (out of distribution)

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| PID+FF | FAIL | FAIL | FAIL | FAIL |
| CTC | FAIL | FAIL | FAIL | FAIL |
| MPC | 0.09 | 0.14 | 5.34 | 16.69 |
| NMPC | 0.21 | 0.29 | 0.43 | 0.95 |
| PID+FF (feasible ref) | 0.55 | 0.72 | 0.84 | 1.06 |
| CTC (feasible ref) | FAIL | FAIL | FAIL | FAIL |
| PID+g | FAIL | FAIL | FAIL | FAIL |
| PID+g (feasible ref) | 0.46 | 0.59 | 0.71 | 0.96 |
| MPC (feasible ref) | 0.18 | 0.24 | 0.36 | 0.66 |
| PPO on torques t1 (tracking reward) | 3.31 | 5.50 | FAIL | FAIL |
| PPO on torques t2 (PD-target actions) | 3.28 | 4.34 | FAIL | FAIL |

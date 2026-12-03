# velocity interface: position RMSE, L2 (mm), median over tuning seeds

## figure8: held-out randomized plants

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| VelPID+FF | 0.17 | 0.26 | 0.36 | 0.72 |
| VelPID+FF (feasible ref) | 0.17 | 0.27 | 0.37 | 0.73 |
| MPC | 0.14 | 0.21 | 0.26 | 0.33 |
| MPC (feasible ref) | 0.12 | 0.14 | 0.17 | 0.21 |
| MPC at 50 Hz (feasible ref) | 0.21 | 0.27 | 0.34 | 0.45 |
| PID+g | 0.16 | 0.25 | 0.29 | 0.39 |
| PID+g (feasible ref) | 0.16 | 0.27 | 0.32 | 0.45 |
| NMPC | 0.16 | 0.29 | 0.38 | 0.46 |
| PID+ModelFF | 0.17 | 0.31 | 0.42 | 0.53 |
| PID+ModelFF (feasible ref) | 0.18 | 0.31 | 0.43 | 0.54 |
| PID+ModelFF refined (feasible ref) | 0.16 | 0.30 | 0.43 | 0.57 |
| PPO | 3.98 | 4.94 | 5.42 | 6.58 |
| PPO (tracking reward) | 0.97 | 0.98 | 1.14 | 1.38 |
| PPO residual | 0.16 | 0.29 | 0.40 | 0.52 |
| SAC (tracking reward) | 5.03 | 5.90 | 7.36 | 10.38 |

## figure8: unmodeled +2 kg payload (out of distribution)

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| VelPID+FF | 0.32 | 0.43 | 0.56 | 0.93 |
| VelPID+FF (feasible ref) | 0.32 | 0.43 | 0.57 | 0.94 |
| MPC | 0.17 | 0.24 | 0.32 | 0.37 |
| MPC (feasible ref) | 0.18 | 0.25 | 0.31 | 0.36 |
| MPC at 50 Hz (feasible ref) | 0.35 | 0.46 | 0.59 | 0.81 |
| PID+g | 0.19 | 0.29 | 0.34 | 0.45 |
| PID+g (feasible ref) | 0.20 | 0.31 | 0.37 | 0.52 |
| NMPC | 0.18 | 0.30 | 0.37 | 0.44 |
| PID+ModelFF | 0.26 | 0.42 | 0.52 | 0.58 |
| PID+ModelFF (feasible ref) | FAIL | 0.42 | 0.51 | 0.57 |
| PID+ModelFF refined (feasible ref) | 0.19 | 0.30 | 0.41 | 0.53 |
| PPO | 4.50 | 5.93 | 6.55 | 9.00 |
| PPO (tracking reward) | 1.05 | 1.19 | 1.57 | 3.19 |
| PPO residual | 0.18 | 0.30 | 0.40 | 0.49 |
| SAC (tracking reward) | 4.95 | 5.83 | 7.70 | 10.21 |

## wrist: held-out randomized plants

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| VelPID+FF | 0.30 | 0.40 | FAIL | FAIL |
| VelPID+FF (feasible ref) | 0.31 | 0.42 | 2.07 | 4.00 |
| MPC | 0.41 | 0.64 | 4.70 | 15.42 |
| MPC (feasible ref) | 0.10 | 0.15 | 0.21 | 0.27 |
| PID+g | 0.56 | 0.56 | 7.78 | FAIL |
| PID+g (feasible ref) | 0.18 | 0.26 | 1.91 | 3.20 |
| NMPC | 0.12 | 0.17 | 0.25 | FAIL |
| PID+ModelFF | 0.67 | 0.66 | 7.64 | FAIL |
| PID+ModelFF (feasible ref) | 0.18 | 0.25 | 1.83 | 2.62 |

## wrist: unmodeled +2 kg payload (out of distribution)

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| VelPID+FF | FAIL | FAIL | FAIL | FAIL |
| VelPID+FF (feasible ref) | 0.83 | 1.04 | 2.85 | 4.80 |
| MPC | 0.84 | 1.16 | 5.08 | 15.71 |
| MPC (feasible ref) | 0.25 | 0.34 | 0.58 | 0.79 |
| PID+g | 1.21 | 1.19 | 8.05 | FAIL |
| PID+g (feasible ref) | 0.58 | 0.77 | 2.65 | 3.73 |
| NMPC | 0.24 | 0.32 | 0.38 | FAIL |
| PID+ModelFF | 1.40 | 1.37 | 7.95 | FAIL |
| PID+ModelFF (feasible ref) | 0.35 | 0.47 | 2.29 | 3.30 |

## wrist, pose cost: held-out randomized plants

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| VelPID+FF | 0.23 | 0.39 | FAIL | FAIL |
| VelPID+FF (feasible ref) | 0.36 | 0.49 | 2.28 | 4.40 |
| MPC | 0.40 | 0.64 | 4.70 | 15.41 |
| MPC (feasible ref) | 0.10 | 0.15 | 0.30 | 0.64 |
| PID+g | 0.50 | 0.56 | 7.80 | FAIL |
| PID+g (feasible ref) | 0.19 | 0.26 | 2.04 | 3.55 |
| NMPC | 0.09 | 0.14 | 0.30 | 0.62 |
| PID+ModelFF | 0.82 | 0.81 | 7.67 | FAIL |
| PID+ModelFF (feasible ref) | 0.22 | 0.31 | 1.92 | 2.77 |
| PID+ModelFF refined (feasible ref) | 0.22 | 0.26 | 1.75 | 2.57 |
| PPO | 27.54 | 28.11 | 29.02 | FAIL |
| PPO (tracking reward) | 5.09 | 5.39 | 7.48 | FAIL |
| PPO residual | 0.31 | 0.45 | 1.81 | 2.66 |
| SAC (tracking reward) | 6.80 | 7.68 | 7.66 | 14.17 |

## wrist, pose cost: unmodeled +2 kg payload (out of distribution)

| controller | 0.25x | 0.5x | 0.75x | 1x |
|---|---:|---:|---:|---:|
| VelPID+FF | FAIL | FAIL | FAIL | FAIL |
| VelPID+FF (feasible ref) | 0.99 | 1.29 | 3.21 | 5.35 |
| MPC | 0.83 | 1.15 | 5.08 | 15.71 |
| MPC (feasible ref) | 0.26 | 0.35 | 0.64 | 0.97 |
| PID+g | 1.05 | 1.15 | 8.09 | FAIL |
| PID+g (feasible ref) | 0.33 | 0.44 | 2.51 | 4.04 |
| NMPC | 0.20 | 0.28 | 0.41 | 0.73 |
| PID+ModelFF | 1.72 | 1.69 | 8.04 | FAIL |
| PID+ModelFF (feasible ref) | 0.67 | 0.73 | 2.60 | 3.70 |
| PID+ModelFF refined (feasible ref) | 0.46 | 0.53 | 2.13 | 3.13 |
| PPO | 37.51 | 41.47 | 42.50 | FAIL |
| PPO (tracking reward) | FAIL | 17.75 | FAIL | FAIL |
| PPO residual | 0.72 | 0.79 | 2.48 | 3.59 |
| SAC (tracking reward) | 10.51 | 9.59 | 8.55 | 18.29 |

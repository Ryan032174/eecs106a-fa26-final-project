# Robustness sweep (figure-8, 1x, velocity interface)

L2 position RMSE in mm: median over seeds of the mean over plants; FAIL if any episode failed.

## servo time constant (x nominal)

| Controller | 0.5 | 0.75 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| VelPID+FF (feasible ref) | 0.41 | 0.54 | 0.74 | 1.89 | 12.26 |
| PID+g (feasible ref) | 0.38 | 0.39 | 0.46 | 0.68 | 1.95 |
| PID+ModelFF (feasible ref) | 0.72 | 0.62 | 0.54 | FAIL | FAIL |
| PID+ModelFF refined (feasible ref) | 0.68 | 0.62 | 0.57 | 0.47 | 0.40 |
| MPC (feasible ref) | 0.23 | 0.15 | 0.23 | 0.43 | 0.71 |
| NMPC | 0.64 | 0.53 | 0.46 | 0.45 | 0.63 |
| PPO (tracking reward) | 1.71 | 1.34 | 1.39 | 4.40 | 8.96 |
| SAC (tracking reward) | FAIL | 10.68 | 10.31 | 10.26 | 15.03 |
| PPO residual | 0.63 | 0.56 | 0.51 | 0.56 | FAIL |

## servo delay (ms)

| Controller | 0 | 4 | 8 | 12 |
|---|---|---|---|---|
| VelPID+FF (feasible ref) | 0.62 | 0.74 | 0.91 | 16.24 |
| PID+g (feasible ref) | 0.41 | 0.46 | 0.49 | 0.57 |
| PID+ModelFF (feasible ref) | 0.60 | 0.54 | 0.50 | FAIL |
| PID+ModelFF refined (feasible ref) | 0.60 | 0.57 | 0.54 | 1.30 |
| MPC (feasible ref) | 0.20 | 0.23 | 0.28 | 3.19 |
| NMPC | 0.48 | 0.46 | 0.39 | 4.64 |
| PPO (tracking reward) | 1.36 | 1.39 | 1.74 | 2.51 |
| SAC (tracking reward) | 10.47 | 10.31 | 10.15 | 10.12 |
| PPO residual | 0.54 | 0.51 | 0.49 | 0.48 |

## link mass and inertia (x nominal)

| Controller | 0.8 | 0.9 | 1 | 1.1 | 1.2 |
|---|---|---|---|---|---|
| VelPID+FF (feasible ref) | 0.65 | 0.69 | 0.74 | 0.79 | 0.85 |
| PID+g (feasible ref) | 0.42 | 0.44 | 0.46 | 0.48 | 0.50 |
| PID+ModelFF (feasible ref) | 0.56 | 0.55 | 0.54 | 0.54 | 0.54 |
| PID+ModelFF refined (feasible ref) | 0.59 | 0.58 | 0.57 | 0.56 | 0.55 |
| MPC (feasible ref) | 0.15 | 0.19 | 0.23 | 0.27 | 0.32 |
| NMPC | 0.48 | 0.46 | 0.46 | 0.45 | 0.44 |
| PPO (tracking reward) | 1.56 | 1.38 | 1.39 | 1.72 | 2.41 |
| SAC (tracking reward) | 10.97 | 10.63 | 10.31 | 10.05 | 10.00 |
| PPO residual | 0.53 | 0.52 | 0.51 | 0.50 | 0.49 |

## unmodeled payload (kg)

| Controller | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| VelPID+FF (feasible ref) | 0.61 | 0.74 | 0.99 | 12.13 |
| PID+g (feasible ref) | 0.44 | 0.46 | 0.52 | 0.81 |
| PID+ModelFF (feasible ref) | 0.60 | 0.54 | 0.57 | FAIL |
| PID+ModelFF refined (feasible ref) | 0.61 | 0.57 | 0.53 | 0.50 |
| MPC (feasible ref) | 0.13 | 0.23 | 0.35 | 0.49 |
| NMPC | 0.52 | 0.46 | 0.43 | 0.44 |
| PPO (tracking reward) | 1.88 | 1.38 | 3.60 | 7.84 |
| SAC (tracking reward) | 11.08 | 10.29 | 10.21 | 13.42 |
| PPO residual | 0.55 | 0.51 | 0.49 | 0.62 |

## joint-sensor noise (x measured)

| Controller | 1 | 10 | 30 | 100 |
|---|---|---|---|---|
| VelPID+FF (feasible ref) | 0.74 | 0.74 | 0.76 | 0.97 |
| PID+g (feasible ref) | 0.46 | 0.46 | 0.57 | 1.25 |
| PID+ModelFF (feasible ref) | 0.54 | 0.55 | 0.58 | 0.82 |
| PID+ModelFF refined (feasible ref) | 0.57 | 0.57 | 0.58 | 0.64 |
| MPC (feasible ref) | 0.23 | 0.24 | 0.34 | 0.64 |
| NMPC | 0.46 | 0.46 | 0.50 | 0.79 |
| PPO (tracking reward) | 1.39 | 1.39 | 1.41 | 1.64 |
| SAC (tracking reward) | 10.31 | 10.31 | 10.30 | 10.26 |
| PPO residual | 0.51 | 0.52 | 0.55 | 0.82 |

## control rate (x tuned rate)

| Controller | 0.25 | 0.5 | 1 |
|---|---|---|---|
| VelPID+FF (feasible ref) | 0.89 | 0.78 | 0.74 |
| PID+g (feasible ref) | FAIL | 0.54 | 0.46 |
| PID+ModelFF (feasible ref) | 0.50 | 0.53 | 0.54 |
| PID+ModelFF refined (feasible ref) | 0.48 | 0.46 | 0.57 |
| MPC (feasible ref) | 1.08 | 0.51 | 0.23 |
| NMPC | 1.45 | 0.64 | 0.46 |
| PPO (tracking reward) |  |  | 1.39 |
| SAC (tracking reward) |  |  | 10.31 |
| PPO residual |  |  | 0.51 |

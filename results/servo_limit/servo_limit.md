# Plant-side acceleration limit, speed 1x, held-out plants

servo at limit = % of 2 ms steps in which the plant's servo clipped the acceleration (any joint); monitor = the benchmark's constraint count per run (observer-based). Median over seeds of the mean over plants. L2 position RMSE in mm. Solver failures: total over all runs (MPC/NMPC; 0 for controllers without a solver).


## figure8 (position cost)

| controller | servo at limit (% of steps) | monitor (violations/run) | L2 RMSE (mm) | solver failures |
|---|---|---|---|---|
| MPC (feasible ref) | 0.0 | 0.0 | 0.21 | 0 |
| NMPC | 0.0 | 0.0 | 0.46 | 0 |
| PID+g (feasible ref) | 0.0 | 0.0 | 0.45 | 0 |
| PID+ModelFF (feasible ref) | 0.0 | 0.0 | 0.54 | 0 |
| VelPID+FF (feasible ref) | 0.0 | 0.0 | 0.73 | 0 |
| MPC | 0.0 | 0.0 | 0.33 | 0 |
| PPO (tracking reward) | 0.0 | 0.0 | 1.38 | 0 |
| SAC (tracking reward) | 0.0 | 0.0 | 10.38 | 0 |
| PPO residual | 0.0 | 0.0 | 0.52 | 0 |

## wrist (pose cost)

| controller | servo at limit (% of steps) | monitor (violations/run) | L2 RMSE (mm) | solver failures |
|---|---|---|---|---|
| MPC (feasible ref) | 0.0 | 0.0 | 0.64 | 0 |
| NMPC | 0.0 | 0.0 | 0.62 | 0 |
| PID+g (feasible ref) | 0.1 | 0.0 | 3.55 | 0 |
| PID+ModelFF (feasible ref) | 0.7 | 0.0 | 2.77 | 0 |
| VelPID+FF (feasible ref) | 2.4 | 0.0 | 4.40 | 0 |
| MPC | 0.0 | 0.0 | 15.41 | 0 |
| PPO (tracking reward) | 0.0 | 71.0 | FAIL | 0 |
| SAC (tracking reward) | 0.4 | 104.2 | 14.17 | 0 |
| PPO residual | 0.8 | 0.0 | 2.66 | 0 |

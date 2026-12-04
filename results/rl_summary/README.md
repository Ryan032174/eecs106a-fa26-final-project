# RL models: measured results and remaining experiments

Fresh evaluation of the available saved models, using integration's simulator, references, controller factory, costs and failure guards. This evaluates frozen policies; it does not retrain them.

Benchmark commit: [`db1c4a752577`](https://github.com/Ryan032174/eecs106a-fa26-final-project/commit/db1c4a7525774cb225ba3e254cd31735775568cb). **640 episodes, 32 controller/model configurations, training/tuning seed 0.** Every configuration has 16 held-out episodes and 4 payload-OOD episodes.

## Main findings

- **Figure eight, full speed:** residual PPO (shaped) 0.510 mm, PPO with the 1 mm bonus 1.129 mm, and the available shaped SAC 47.547 mm, averaged across four held-out plants. This compares the available selected checkpoints and their different training rewards.
- **Near-singular wrist, full speed:** tracking PPO 4.919 mm, shaped residual PPO 3.203 mm, and feasible-reference MPC 0.635 mm. Position error alone misses orientation and raw-command constraint penalties; inspect those alongside completion.
- **Reward choice matters:** compare shaped, tracking and 1 mm-bonus PPO rows under the same evaluator. A completed training budget does not imply accurate tracking or constraint-free commands. The SAC result here does not establish the quality of a separately trained tracking SAC policy.
- **Residual learning needs a base ablation:** the paired table below shows the measured improvement or regression relative to the exact embedded controller. Much of residual PPO's accuracy may come from that controller; the comparison does not attribute the whole result to learning.
- **Generalization evidence is limited:** held-out dynamics, intermediate speeds and payload extrapolation are covered here. Training-seed uncertainty, unseen-path transfer and hardware accuracy remain open.

## Protocol and interpretation

- Velocity interface, 1 kHz physics and 500 Hz command stream; 50 Hz learned actors. Residual PPO holds its learned correction for 20 ms while its embedded PID+ModelFF base and final limiter update at 500 Hz. Classical controllers retain their tuned decision rates; rates are in episodes.csv.
- Evaluation speeds: 0.25, 0.5, 0.75 and 1.0. Four plants drawn with reserved RNG seed 9999, plus one otherwise-default plant with an unmodeled +2 kg payload. Joint noise: 1.5e-5 rad; noise seed equals plant index. This reproduces the frozen benchmark's noise convention, including its reuse of tuning-condition noise seeds; independent noise repetitions remain to do.
- TCP position uses L2 RMSE in millimeters. Pose cost additionally uses orientation angle with a 0.1 m lever arm. The shared stream cost adds weighted effort and torque-change terms (1e-9 and 1e-6). The shared augmented objective adds raw-command speed/acceleration penalties with weight 1000. It is not the training reward for tracking-reward models.
- Tables average each episode's RMSE across plants. Any failed episode makes that group's RMSE **FAIL**; partial failed trajectories never receive a successful headline score. CSV preserves failure reason, completion, transient/steady errors, peak errors, constraint counts, effort, saturation and compute time. Counts are monitored joint/decision violations before command clipping, not physical collisions.
- Policy and normalization checksums are verified. Integration's actual source files are hashed in inventory.json. Frozen policies were trained with earlier source versions; this is a fresh evaluation under the pinned newer harness. Policy inference is deterministic on CPU. Compute timings describe this machine and include controller decisions, not a verified hardware real-time budget. This was a shared workstation session including visualization; isolated controller profiling remains necessary for timing claims.
- Seed 0 gives a checkpoint comparison, not an algorithm-wide statistical claim. Different rewards, action authority (plain policies ±0.5 rad/s around feedforward versus residual ±0.05 rad/s), base knowledge and rates are material differences. Position-only figure8 training does not optimize orientation.

## Model inventory and training budgets

Selected step and training budget differ: current-interface checkpoints were selected by saved validation failures and then the shared objective. Legacy circle checkpoints instead use failures and then squared TCP RMSE. These held-out results were not used for selection. Original checkpoint/normalization pairs remain intact. The public residual figure8 200k snapshot is superseded here by its completed local 1M run.

| Task/cost | Model / reward | Run status | Recorded / requested | Selected step | Published pair |
|---|---|---|---|---|---|
| circle/position | PPO / tracking-v3 (legacy diagnostic) | complete | 1,500,000 / 1,500,000 | 1,200,000 | yes |
| figure8/position | PPO / shaped | interrupted | 1,428,000 / 3,000,000 | 1,000,000 | yes |
| figure8/position | PPO / tracking | complete | 1,000,000 / 1,000,000 | 700,000 | yes |
| figure8/position | PPO / tracking_1mm_bonus | complete | 1,000,000 / 1,000,000 | 1,000,000 | yes |
| wrist/pose | PPO / shaped | complete | 1,000,000 / 1,000,000 | 300,000 | yes |
| wrist/pose | PPO / tracking | complete | 1,000,000 / 1,000,000 | 800,000 | yes |
| circle/position | SAC / tracking-v3 (legacy diagnostic) | complete | 1,000,000 / 1,000,000 | 700,000 | yes |
| figure8/position | SAC / shaped | complete | 1,000,000 / 1,000,000 | 400,000 | yes |
| circle/position | Residual PPO / shaped | complete | 1,000,000 / 1,000,000 | 900,000 | yes |
| figure8/position | Residual PPO / shaped | complete | 1,000,000 / 1,000,000 | 800,000 | local completed run |
| figure8/position | Residual PPO / tracking | complete | 1,000,000 / 1,000,000 | 100,000 | local completed run |
| wrist/pose | Residual PPO / shaped | complete | 1,000,000 / 1,000,000 | 1,000,000 | local completed run |
| wrist/pose | Residual PPO / tracking | complete | 1,000,000 / 1,000,000 | 1,000,000 | local completed run |

[Published model setups](../../trained_models/README.md#experiment-documents). Exact source directories, hashes, configurations, validation selection and training wall times are in [inventory.json](inventory.json). Legacy circle PPO/SAC use tracking-v3 and a different action/observation mapping; their scores are diagnostic and are excluded from current-interface rankings.

## Published SAC models: performance and training audit

Both published pairs were fetched/verified on `origin/RL-models` and evaluated above. Each completed 1M training transitions. Execution settings below come from its saved configuration (figure8 used one environment; the older circle run used four). The following TCP RMSE values are measured with the pinned integration harness, averaged across four held-out plants; OOD is one +2 kg plant.

| Model | Selected step | Device / envs / Torch threads | Training + validation wall time | 0.25x [mm] | 0.5x [mm] | 0.75x [mm] | 1x [mm] | OOD 1x [mm] | Failures | Accel violations / 20 episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| circle / tracking-v3 | 700,000 | cpu / 4 / 1 | 4h 42m 48s | 2.505 | 2.245 | 2.153 | 2.942 | 2.989 | 0/20 | 95 |
| figure8 / shaped | 400,000 | cpu / 1 / 1 | 5h 21m 13s | 66.238 | 51.501 | 60.259 | 47.547 | 50.331 | 0/20 | 54 |

Figure8's 400k checkpoint was selected after about 2h 22m; the full run took about 5h 21m (5h 20m training plus 57 s validation). Its saved validation bank has 0/6 failures at 400k, 57.409 mm TCP RMSE, and shared objective 366.636. At 1M, 1/6 validation episodes failed; the logged 49.059 mm error includes an incomplete prefix and is not a successful full-episode score. Validation-bank values and held-out benchmark values measure different conditions.

The run used the full SAC update budget: 995,000 gradient updates after 5,000 warmup transitions. Its mean end-to-end throughput was about 52 transitions/s. A separate short CPU timing pilot measured 37.8 transitions/s for standard SAC and 77.0 for `fast`; `fast` uses one quarter as many updates. That pilot had other training active, excluded validation/checkpoint overhead, and did not establish retained accuracy. GPU throughput was not measured. [Timing evidence](../../sac/reports/throughput/benchmark.json).

The circle pair uses the older experimental tracking-v3 interface and is diagnostic. Integration's separate tracking-reward SAC figure8/wrist results remain archived context: their evaluated seeds and policy hashes are recorded, but those model binaries were not found in the fetched branches, pull-request heads or Git history. They must not replace the published shaped-model values by name alone.

## figure8 / position

### Held-out randomized plants

TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.

| Controller / model | 0.25x | 0.5x | 0.75x | 1x | Failures |
|---|---|---|---|---|---|
| PPO / shaped | 15.737 | 17.709 | 19.179 | 21.583 | 0/16 |
| PPO / tracking | 1.907 | 2.363 | 2.278 | 3.723 | 0/16 |
| PPO / tracking_1mm_bonus | 0.766 | 0.757 | 0.927 | 1.129 | 0/16 |
| SAC / shaped | 66.238 | 51.501 | 60.259 | 47.547 | 0/16 |
| Residual PPO / shaped | 0.163 | 0.283 | 0.393 | 0.510 | 0/16 |
| Residual PPO / tracking | 0.171 | 0.304 | 0.419 | 0.543 | 0/16 |
| VelPID+FF | 0.189 | 0.276 | 0.359 | 0.722 | 0/16 |
| VelPID+FF (feasible ref) | 0.190 | 0.278 | 0.367 | 0.727 | 0/16 |
| MPC | 0.157 | 0.272 | 0.346 | 0.396 | 0/16 |
| MPC (feasible ref) | 0.158 | 0.272 | 0.347 | 0.396 | 0/16 |
| PID+g | 0.160 | 0.255 | 0.291 | 0.390 | 0/16 |
| PID+g (feasible ref) | 0.182 | 0.276 | 0.316 | 0.498 | 0/16 |
| NMPC | 0.161 | 0.273 | 0.364 | 0.465 | 0/16 |
| PID+ModelFF | 0.175 | 0.309 | 0.422 | 0.527 | 0/16 |
| PID+ModelFF (feasible ref) | 0.181 | 0.312 | 0.428 | 0.553 | 0/16 |

### Unmodeled +2 kg payload (OOD)

TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.

| Controller / model | 0.25x | 0.5x | 0.75x | 1x | Failures |
|---|---|---|---|---|---|
| PPO / shaped | 17.549 | 19.609 | 21.942 | 25.397 | 0/4 |
| PPO / tracking | 2.858 | 3.585 | 3.787 | 5.888 | 0/4 |
| PPO / tracking_1mm_bonus | 1.165 | 1.229 | 1.421 | 2.137 | 0/4 |
| SAC / shaped | 78.778 | 59.898 | 59.761 | 50.331 | 0/4 |
| Residual PPO / shaped | 0.186 | 0.300 | 0.386 | 0.474 | 0/4 |
| Residual PPO / tracking | 0.208 | 0.334 | 0.428 | 0.512 | 0/4 |
| VelPID+FF | 0.320 | 0.429 | 0.562 | 0.968 | 0/4 |
| VelPID+FF (feasible ref) | 0.320 | 0.431 | 0.569 | 0.972 | 0/4 |
| MPC | 0.178 | 0.285 | 0.337 | 0.358 | 0/4 |
| MPC (feasible ref) | 0.179 | 0.285 | 0.339 | 0.360 | 0/4 |
| PID+g | 0.195 | 0.290 | 0.325 | 0.455 | 0/4 |
| PID+g (feasible ref) | 0.272 | 0.380 | 0.429 | 0.747 | 0/4 |
| NMPC | 0.179 | 0.283 | 0.375 | 0.488 | 0/4 |
| PID+ModelFF | 0.259 | 0.422 | 0.515 | 0.577 | 0/4 |
| PID+ModelFF (feasible ref) | 0.244 | 0.373 | 0.467 | 0.564 | 0/4 |

Full-speed held-out orientation, shared objective and constraint diagnostics:

| Model | Ori RMS [deg] | Shared objective | Speed / accel violations | Decision p99 [ms] |
|---|---|---|---|---|
| PPO / shaped | 13.276 | 4.853 | 0 / 0 | 1.340 |
| PPO / tracking | 8.391 | 0.281 | 0 / 0 | 0.992 |
| PPO / tracking_1mm_bonus | 4.476 | 0.136 | 0 / 0 | 1.024 |
| SAC / shaped | 6.579 | 9023.328 | 0 / 36 | 3.369 |
| Residual PPO / shaped | 0.064 | 0.005 | 0 / 0 | 0.651 |
| Residual PPO / tracking | 0.052 | 0.006 | 0 / 0 | 0.675 |
| VelPID+FF | 0.051 | 0.008 | 0 / 0 | 0.061 |
| VelPID+FF (feasible ref) | 0.070 | 0.008 | 0 / 0 | 0.158 |
| MPC | 0.025 | 0.016 | 0 / 0 | 8.139 |
| MPC (feasible ref) | 0.047 | 0.016 | 0 / 0 | 4.281 |
| PID+g | 0.027 | 0.040 | 0 / 0 | 0.092 |
| PID+g (feasible ref) | 0.055 | 0.041 | 0 / 0 | 0.096 |
| NMPC | 0.032 | 0.052 | 0 / 0 | 106.843 |
| PID+ModelFF | 0.030 | 0.005 | 0 / 0 | 0.290 |
| PID+ModelFF (feasible ref) | 0.052 | 0.006 | 0 / 0 | 0.088 |

## wrist / pose

### Held-out randomized plants

TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.

| Controller / model | 0.25x | 0.5x | 0.75x | 1x | Failures |
|---|---|---|---|---|---|
| PPO / shaped | 63.683 | 58.169 | 57.498 | 61.214 | 0/16 |
| PPO / tracking | 4.056 | 3.987 | 4.709 | 4.919 | 0/16 |
| Residual PPO / shaped | 0.749 | 0.768 | 2.026 | 3.203 | 0/16 |
| Residual PPO / tracking | 0.642 | 0.688 | 2.047 | 3.253 | 0/16 |
| VelPID+FF | 0.226 | 0.387 | 7.898 | FAIL | 4/16 |
| VelPID+FF (feasible ref) | 0.356 | 0.488 | 2.256 | 4.398 | 0/16 |
| MPC | 0.403 | 0.637 | 4.694 | 15.408 | 0/16 |
| MPC (feasible ref) | 0.100 | 0.148 | 0.297 | 0.635 | 0/16 |
| PID+g | 0.312 | 0.361 | 7.784 | FAIL | 4/16 |
| PID+g (feasible ref) | 0.190 | 0.256 | 2.040 | 3.548 | 0/16 |
| NMPC | 0.129 | 0.189 | 0.307 | 0.623 | 0/16 |
| PID+ModelFF | 0.821 | 0.810 | 7.665 | FAIL | 4/16 |
| PID+ModelFF (feasible ref) | 0.792 | 0.783 | 2.075 | 3.256 | 0/16 |

### Unmodeled +2 kg payload (OOD)

TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.

| Controller / model | 0.25x | 0.5x | 0.75x | 1x | Failures |
|---|---|---|---|---|---|
| PPO / shaped | FAIL | 69.078 | 80.070 | FAIL | 2/4 |
| PPO / tracking | 14.391 | 5.054 | 5.340 | 7.866 | 0/4 |
| Residual PPO / shaped | 1.568 | 1.567 | 3.032 | 4.221 | 0/4 |
| Residual PPO / tracking | 1.500 | 1.510 | 3.054 | 4.270 | 0/4 |
| VelPID+FF | 17.231 | 16.585 | 17.805 | FAIL | 1/4 |
| VelPID+FF (feasible ref) | 0.814 | 1.074 | 2.969 | 5.143 | 0/4 |
| MPC | 0.833 | 1.154 | 5.075 | 15.710 | 0/4 |
| MPC (feasible ref) | 0.273 | 0.362 | 0.646 | 0.974 | 0/4 |
| PID+g | 0.875 | 0.894 | 8.019 | FAIL | 1/4 |
| PID+g (feasible ref) | 0.332 | 0.437 | 2.508 | 4.036 | 0/4 |
| NMPC | 0.279 | 0.374 | 0.479 | 0.730 | 0/4 |
| PID+ModelFF | 1.724 | 1.687 | 8.041 | FAIL | 1/4 |
| PID+ModelFF (feasible ref) | 1.661 | 1.627 | 3.094 | 4.281 | 0/4 |

Full-speed held-out orientation, shared objective and constraint diagnostics:

| Model | Ori RMS [deg] | Shared objective | Speed / accel violations | Decision p99 [ms] |
|---|---|---|---|---|
| PPO / shaped | 13.525 | 88293.397 | 223 / 130 | 1.031 |
| PPO / tracking | 3.081 | 88000.546 | 222 / 130 | 1.171 |
| Residual PPO / shaped | 2.209 | 0.272 | 0 / 0 | 0.768 |
| Residual PPO / tracking | 2.215 | 0.276 | 0 / 0 | 0.659 |
| VelPID+FF | FAIL | 3825497.645 | 0 / 0 | FAIL |
| VelPID+FF (feasible ref) | 2.614 | 0.407 | 0 / 0 | 0.060 |
| MPC | 5.765 | 3.390 | 0 / 0 | 10.105 |
| MPC (feasible ref) | 1.437 | 0.070 | 0 / 0 | 8.164 |
| PID+g | FAIL | 3825497.668 | 0 / 0 | FAIL |
| PID+g (feasible ref) | 2.217 | 0.317 | 0 / 0 | 0.100 |
| NMPC | 1.268 | 0.070 | 0 / 0 | 4.834 |
| PID+ModelFF | FAIL | 3822797.141 | 0 / 0 | FAIL |
| PID+ModelFF (feasible ref) | 2.218 | 0.277 | 0 / 0 | 0.085 |

## circle / position

### Held-out randomized plants

TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.

| Controller / model | 0.25x | 0.5x | 0.75x | 1x | Failures |
|---|---|---|---|---|---|
| PPO / tracking-v3 [legacy] | 0.424 | 0.437 | 0.524 | 0.679 | 0/16 |
| SAC / tracking-v3 [legacy] | 2.505 | 2.245 | 2.153 | 2.942 | 0/16 |
| Residual PPO / shaped | 0.090 | 0.105 | 0.128 | 0.151 | 0/16 |
| Embedded circle base (fixed gains) | 0.104 | 0.154 | 0.190 | 0.220 | 0/16 |

### Unmodeled +2 kg payload (OOD)

TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.

| Controller / model | 0.25x | 0.5x | 0.75x | 1x | Failures |
|---|---|---|---|---|---|
| PPO / tracking-v3 [legacy] | 0.830 | 0.901 | 0.955 | 1.006 | 0/4 |
| SAC / tracking-v3 [legacy] | 2.958 | 2.407 | 2.513 | 2.989 | 0/4 |
| Residual PPO / shaped | 0.156 | 0.200 | 0.239 | 0.270 | 0/4 |
| Embedded circle base (fixed gains) | 0.194 | 0.275 | 0.331 | 0.378 | 0/4 |

Full-speed held-out orientation, shared objective and constraint diagnostics:

| Model | Ori RMS [deg] | Shared objective | Speed / accel violations | Decision p99 [ms] |
|---|---|---|---|---|
| PPO / tracking-v3 | 0.736 | 0.008 | 0 / 0 | 2.034 |
| SAC / tracking-v3 | 0.941 | 18250.617 | 0 / 73 | 1.061 |
| Residual PPO / shaped | 0.029 | 0.001 | 0 / 0 | 0.645 |
| Embedded circle base (fixed gains) | 0.031 | 0.001 | 0 / 0 | 0.093 |

## Does the residual improve its base?

Paired full-speed held-out tests use the exact embedded gains; no retuning. Positive change means lower TCP RMSE. Circle uses a fixed candidate base, which was not tuned on circle. Other bases use integration seed-0 gains.

| Task | Residual | Base [mm] | Residual [mm] | RMSE reduction |
|---|---|---|---|---|
| circle | Residual PPO / shaped | 0.220 | 0.151 | +31.37% |
| figure8 | Residual PPO / shaped | 0.553 | 0.510 | +7.89% |
| figure8 | Residual PPO / tracking | 0.553 | 0.543 | +1.83% |
| wrist | Residual PPO / shaped | 3.256 | 3.203 | +1.60% |
| wrist | Residual PPO / tracking | 3.256 | 3.253 | +0.07% |

## Figures

![Tracking versus speed](tracking_vs_speed.png)

![Orientation, objective and failures](orientation_objective_failures.png)

![Saved training validation curves](learning_curves.png)

### Published figure-eight SAC training history

![SAC training return, losses and validation](sac_figure8_training_curves.png)

The upper panels show episode return and actor/critic losses from the matching local training log. The lower panels use the validation history shipped with the model; every log validation record was checked against that history. Red crosses include failed episode prefixes and are diagnostic only. The published checkpoint is at 400k transitions, the only saved checkpoint with zero failures in all six validation episodes. Training completed 1M transitions; the final checkpoint failed 1/6 validation episodes. Recreate this figure with `python -m rl_results.sac_curves`. [Training values](sac_figure8_training.csv) · [Validation values](sac_figure8_validation.csv) · [Curve provenance](sac_figure8_curves_provenance.json)

## Three-model figure-eight simulation

The viewer synchronizes PPO, SAC and residual PPO in one MuJoCo scene on the **same held-out plant 0 at 0.25x speed**. Each robot has its own independent closed-loop plant rollout; the shared scene replays these measured joint states on the same clock. Visual offsets only separate the three copies. This is not a multi-robot collision experiment. The video and scene use actual error scale.

| Model | Reward | Selected step | TCP RMSE [mm] | Ori RMS [deg] | Failures |
|---|---|---|---|---|---|
| PPO | tracking_1mm_bonus | 1,000,000 | 0.821 | 6.447 | False |
| SAC | shaped | 400,000 | 76.459 | 12.700 | False |
| Residual PPO | shaped | 800,000 | 0.168 | 0.023 | False |

All three demo models completed 1M training transitions. Demo choices use saved validation only. The SAC model is the available benchmark-compatible shaped-reward checkpoint; it is not integration's archived tracking-reward SAC. Full 500 Hz joint positions, velocities and timestamps are saved locally in results/_tmp_rl_summary_rollouts/; [demo.json](demo.json) records their provenance.

![Three models in one scene](figure8_three_models.png)

![Measured paths and seconds](figure8_demo_traces.png)

Replay: `python -m rl_results.view --port 8768`, then open http://localhost:8768/. Record: `python -m rl_results.view --record`. The animation is local at `results/videos/rl_figure8_comparison.gif`.

## Existing integration results and generalization

Integration already contains [velocity tables](https://github.com/Ryan032174/eecs106a-fa26-final-project/blob/db1c4a7525774cb225ba3e254cd31735775568cb/results/figures/summary_velocity.md), [torque tables](https://github.com/Ryan032174/eecs106a-fa26-final-project/blob/db1c4a7525774cb225ba3e254cd31735775568cb/results/figures/summary_torque.md) and [robustness sweeps](https://github.com/Ryan032174/eecs106a-fa26-final-project/blob/db1c4a7525774cb225ba3e254cd31735775568cb/results/figures/robustness_sweep.md). These archived results use their own frozen policies and tuning seeds. They are useful context and are not pooled with this fresh seed-0 checkpoint comparison. In particular, archived tracking SAC and torque PPO rows are not measurements of the published shaped SAC / velocity PPO checkpoints scored here.

- Fresh generalization tests here: new draws of gripper mass, payload and friction; intermediate test speeds 0.5 and 0.75 absent from the discrete training speed set; and +2 kg payload beyond the 0–1.5 kg training range.
- Existing integration robustness sweeps cover servo time constant, transport delay, link mass/inertia, payload up to 3 kg, sensor noise and control rate. Their archived outcomes include failures under some shifts; robustness is not established merely by completing the nominal task.
- Separate circle-trained policies do not establish zero-shot transfer from figure8 to circle. The near-singular wrist task is a separate pose objective; raw joint references can be dynamically infeasible, which motivates the feasible-reference baselines.

## To do: experiments needed for complete result figures

| Priority | Experiment / deliverable | What is missing |
|---|---|---|
| 1 | Multiple training seeds | Recover archived multi-seed pairs where available; train missing seeds and evaluate at least 0, 1, 2 for each reward/task. Report seed uncertainty. Four plants are not four training seeds. |
| 1 | Residual SAC full training/evaluation | Runner, checkpoint loader, paired evaluation and source-pinned plan are in residual_sac/. Run benchmark-shaped and tracking variants on figure8/position and wrist/pose for full budgets; correctness smoke checks are not trained performance results. |
| 1 | SAC reward/task matrix | Score/publish integration's frozen tracking SAC pairs if recoverable; train/evaluate matched-budget shaped and tracking SAC on wrist/pose and current-interface circle. |
| 1 | Matched pure PPO/SAC circle runs | Current circle pure-policy assets are legacy tracking-v3 diagnostics; train current-interface policies before making a circle algorithm ranking. |
| 1 | Publish completed residual pairs | The four completed local 1M residual runs are measured here but not in the published catalog. Publish selected policy + matching VecNormalize + metadata; replace the old 200k figure8 snapshot. |
| 1 | Budget fairness | Figure8 shaped PPO requested 3M and stopped at 1.428M; run a documented matched 1M comparison. State transitions, wall time, seeds, tuning/selection budget and action/rate differences. |
| 1 | Rate and knowledge ablation | Compare residual vs exact base across seeds; compare 50 Hz classical baselines, residual amplitude 0, and matched authority/preview. Integration has an archived MPC-50Hz result; extend it to these checkpoints. |
| 2 | Robustness of these exact checkpoints | Repeat integration's servo-delay/bandwidth, mass/inertia, noise, payload and rate sweeps with the saved pairs used here; add independent sensor-noise repetitions and more plants. |
| 2 | Unseen path / workspace transfer | Freeze policies and test shifted/scaled/rotated figure8 paths, new orientations/frequencies and zero-shot circle. Separate interpolation, extrapolation and retraining. |
| 2 | Near-singularity analysis | Plot Jacobian singular values/condition number, orientation error, joint speed/acceleration and failure timing; sweep distance to singularity with identical guards. |
| 2 | Torque RL asset recovery/evaluation | Integration has archived torque PPO results; recover corresponding pairs before a fresh torque comparison. Torque SAC/residual availability and training remain unverified. |
| 3 | Hardware validation / calibration | Identify the lab velocity servo and pendant scaling, delay, TCP/payload/friction, then repeat guarded experiments with timestamped ROS logs. Simulator placeholder servo parameters do not establish real-arm accuracy. |

## Reproduce and inspect

Use the working MuJoCo + stable-baselines3 environment. From the repository root:

```bash
git worktree add --detach results/_tmp_rl_benchmark_integration db1c4a7525774cb225ba3e254cd31735775568cb
python -m rl_results.benchmark --benchmark-root results/_tmp_rl_benchmark_integration \
  --residual-models results/_tmp_residual_ppo_push/residual_ppo/models
python -m rl_results.report
python -m rl_results.view --record
python -m rl_results.view --port 8768
```

The residual source directory must contain the four completed selected pairs and manifests whose hashes are in inventory.json; a clean clone currently requires those local artifacts. Native Windows MuJoCo is blocked by application control on this machine; the run used the WSL Python environment. A rerun resumes matching episodes and refuses a changed checkpoint/protocol in the same output directory.

Validation: 13 targeted tests passed. An independent run of integration's official `scripts/evaluate_velocity.py` reproduced 20 selected-PPO episodes for TCP/orientation errors, shared costs, constraint counts and completion (wall-clock timings excluded). See [verification.json](verification.json) for maximum differences and recorded viewer checks.

[Episode CSV](episodes.csv) · [Grouped metrics](summary.json) · [Protocol and model inventory](inventory.json) · [Demo selection and metrics](demo.json)

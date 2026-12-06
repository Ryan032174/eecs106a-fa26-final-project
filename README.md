# UR7e benchmark: learned vs model-based control

[Published models and individual experiment setups](trained_models/README.md#experiment-documents)

[RL results, integration benchmark comparison, missing experiments and three-model figure-eight replay](results/rl_summary/README.md)

Shared simulation, references, controllers and metrics for the MECENG 206A project:
a fair comparison of a learned controller against properly tuned model-based
controllers for trajectory tracking on a UR7e, following Kunapuli et al.,
"Leveling the Playing Field" (arXiv 2506.17832).

Every controller runs through the same environment, plant, references, command
channel and metrics. Differences in information, action authority, decision
rates and training budgets are stated in the comparison protocol below.

## Start here (new team members)

```bash
git clone <repo url> && cd eecs106a-fa26-final-project
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell;  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
git config core.hooksPath .githooks   # once per clone: runs the commit check before every commit
pytest -q                            # about 3-4 min
```

PPO training also needs `pip install -r requirements-ppo.txt` (pulls in PyTorch, CPU is fine).
SAC uses that same runtime and the unchanged benchmark environment; see
[SAC training and evaluation](sac/README.md). The earlier `tracking-v3` SAC run is
experimental and excluded from the frozen tables; its provenance and diagnostic
scores are in the [integration audit](sac/reports/INTEGRATION_AUDIT.md).
For residual PPO with both benchmark-shaped and millimetre tracking rewards,
see [the separate residual PPO runner](residual_ppo/README.md), including prepared
figure-eight/position and near-singular wrist/pose runs.
For the same residual action path and rewards with SAC, see
[residual SAC training and paired benchmarking](residual_sac/README.md).
Training writes live TensorBoard events to `out-dir/tensorboard`; see the
[PPO protocol](docs/PPO_BENCHMARK.md#live-tensorboard-and-the-wsl-runtime) for the
dashboard command and the WSL runner for hosts that block native Windows DLLs.
Python 3.10+. Nothing here needs a GPU.

For model visualization when Windows blocks native MuJoCo imports, run
`python scripts/view_browser.py --open`. This serves the official MuJoCo Live
browser engine and a self-contained benchmark model on localhost (port 8765).
The first launch downloads official viewer assets, then caches them under
`results/_tmp_browser_viewer/`. The model bundle stays local. This standalone
viewer does not run the Python PPO controller; training still needs a working
native MuJoCo runtime. Ctrl+C stops the local viewer server.

**Current scope.** Two comparisons, each with every controller on the same interface:

* **Velocity interface** (`UREnv(mode="velocity")`, the hardware path): the lab arms run
  PolyScope 5.22, so on hardware every controller sends joint-velocity commands to UR's
  velocity servo (modelled in the simulator).
* **Torque interface** (`UREnv(mode="torque")`, simulation only, as the TA asked): every
  controller sends gravity-free joint torques, as UR's `direct_torque` does on PolyScope 5.23+.
  The robot's protective stop is modelled: a joint above its speed limit ends the episode.

## Layout

```
models/ur5e/                  UR5e meshes + Menagerie source XML (BSD-3, see LICENSE)
models/robotiq_hande/         supplied Hand-E MJCF + STL meshes (BSD-2, see LICENSE)
ur7e_bench/
  model.py                    nominal and plant models (gripper, payload, friction)
  references.py               tasks: figure8 and wrist (hard) -> IK -> q, qd, qdd (+ shared preview)
  env.py                      shared env, 1 kHz physics; modes torque / position / velocity
  randomization.py            single source of domain randomization (tuning AND RL use it)
  rl_env.py                   Gymnasium env for RL (v1: velocity actions at 50 Hz; t1/t2: torque actions at 100 Hz; 0.2 s preview)
  policy_interface.py         shared 90 observations and residual-action mapping
  constraints.py              MPC bounds, nominal offset observer and PPO penalties
  metrics.py                  tracking metrics (norms stated) and the shared episode cost
  controllers/base.py         controller interface + gravity-free nominal dynamics
  controllers/classical.py    CTC, PID+FF (torque); VelocityPIDFeedforward (velocity)
  controllers/mpc.py          linear joint-space MPC on the servo model (OSQP, offset-free)
  controllers/pid_gravity.py  PID+g: Lab 7 joint PID with bounded integral (velocity), PID+g+ID ff (torque)
  controllers/nmpc.py         task-space NMPC (real-time iteration)
  controllers/limiter.py      shared speed/servo-acceleration limiter (MPC's constraint box) for VelPID+FF, PID+g, PID+ModelFF (built in) and PPO residual; plain PPO/SAC are not limited (penalty only)
  controllers/model_ff.py     PID + model-based feedforward (delay preview, servo-lag inversion) on the velocity interface (Mihir)
  controllers/torque_mpc.py   torque-interface MPC and task-space NMPC (inverse-dynamics MPC, OSQP)
  controllers/learned.py      wraps a trained policy (plain or residual) as a controller
  controllers/numpy_policy.py runs an exported policy with NumPy only
  controllers/factory.py      builds controllers from tuned parameters; feasible-reference variants
  hardware.py                 ROS-free logic for the lab arm: joint reordering, step-test safety
scripts/
  tune.py                     Optuna tuning on the shared cost (same budget for everyone)
  evaluate_velocity.py        held-out plants + unmodeled +2 kg payload -> results/ (--mode torque too)
  evaluate.py                 old fixed-plant torque evaluation (superseded; not in reproduce.py)
  train_ppo.py                PPO with Stable-Baselines3 (CPU)
  servo_id.py                 plan and fit velocity step tests on the real arm
  hw_record.py                record /joint_states to CSV on the lab PC (read-only)
  hw_step_test.py             play a step plan on the lab arm (staff approval only) and log it
  view.py                     replay a controller run in the MuJoCo 3D viewer
  record.py                   render controller runs side by side to GIF/MP4 for slides
  make_figures.py             presentation figures + summary tables from results/
  make_heatmaps.py            heatmap summaries (results per interface, robustness sweep)
  make_rollout_figure.py      one rollout per controller: path vs reference, error over time
  make_clips.py               side-by-side presentation clips via record.py
  robustness_sweep.py         one-factor-at-a-time robustness sweep (evaluation only)
  servo_limit_check.py        plant-side check: how often the servo itself hits its acceleration limit
  summarize_checks.py         one table: each protocol check (rates, ranges, speed bound, noise) vs the frozen result
  find_policy_dir.py          print the folder holding trained PPO policies for a setup (queue scripts)
  export_policy.py            trained PPO policy -> NumPy .npz for the lab PC (no PyTorch there)
  hw_rehearse.py              the hardware node's code path against the simulator (predictions, no-motion check)
  tuck_demo.py                MPC, PID+g and PPO on the figure-8 around the tuck pose: twin numbers + side-by-side clip
  view_rollout.py             live MuJoCo viewer of one run: push the arm (Ctrl + right-drag) while it tracks
  reproduce.py                regenerate all of results/ with one command
  plot_convergence.py         tuning curves (best cost vs trial) for every controller and seed
  kinematics_check.py         compare the model's kinematics with tf2_echo poses from the real arm
  check_commit.py             commit check (big files, forbidden types, secrets); run by the hook
docs/                         lab-session checklists; PID_GRAVITY.md (PID+g equations)
ros2/pid_gravity_control/     ROS 2 node: runs any ur7e_bench velocity controller (and exported PPO policies) on the lab UR7e;
                              ROS-free parts in pid_gravity_control/build.py
tests/                        test_core.py (behaviour), test_files.py (every file is the right file), plus PPO/SAC/robustness/hardware-build tests
```

## Reproduce the results

One command regenerates the frozen Nov 26 results (tuned gains, metrics CSVs, plots); it does not rerun the later additions (tracking-reward PPO, PPO residual, SAC, torque PPO t1/t2, results/v2/, robustness sweep, figures/heatmaps):

```bash
python scripts/reproduce.py --jobs 7      # 6 tuning jobs + PPO training (3 seeds), then all evaluations (overnight)
python scripts/reproduce.py --only torque # only the torque-interface jobs (or: --only velocity, --only wrist)
python scripts/reproduce.py --eval-only   # keep the tuned gains, redo metrics and plots (~15 min)
# evaluations go to results/reproduced/ (the committed tables also hold PPO residual and wrist PPO rows
# this script does not regenerate); --out-dir results overwrites them
python scripts/reproduce.py --dry-run     # list the individual commands
```

Logs go to `results/logs/` (not committed). Tuning saves after each controller
(`results/*.partial.json`): if a run is interrupted, start the same command again and it
resumes where it stopped. Commit `results/` after a run so the team
sees the same numbers. Optuna is seeded, so reruns give the same gains; stable runs
match to the printed digits across machines, while runs that go unstable can differ
slightly (floating-point differences grow in an unstable loop).

The Nov 29 PPO additions are separate runs, evaluated into their own files so the frozen
ones are never overwritten (`make_figures.py` merges their PPO rows):

```bash
python scripts/train_ppo.py --task figure8 --cost position --reward tracking --seeds 0 1 2 --steps 1000000 --envs 6 --out-dir results/ppo_tracking_figure8
python scripts/train_ppo.py --task wrist --cost pose --reward tracking --seeds 0 1 2 --steps 1000000 --envs 6 --out-dir results/ppo_tracking_wrist_pose
# evaluate_velocity.py writes the frozen file names into --out-dir (default results/): use a
# separate --out-dir, then rename the outputs to *_tracking.* (see results/metrics_velocity_tracking.csv)
python scripts/evaluate_velocity.py --task figure8 --cost position --ppo 0 1 2 --ppo-dir results/ppo_tracking_figure8 --out-dir results/tracking_eval
```
(The figure-8 seed 0 in the committed results is the pilot run, `results/ppo_tracking_pilot`,
identical settings.)

## Watch a run

```bash
python scripts/view.py --controller NMPC --task wrist --cost pose --speed 1.0
python scripts/view.py --controller VelPID+FF --payload 2.0 --magnify 20 --slowmo 2
python scripts/view.py --mode torque --controller CTC --task wrist   # torque interface
```

Wrist-task PPO policies live in their own folder: add `--ppo-dir results/ppo_wrist_pose`.

## Figures and clips for slides

```bash
python scripts/make_figures.py      # results/figures/: headline, error vs speed, robustness, PPO training, summary tables
python scripts/record.py --controllers "MPC (feasible ref)" NMPC --task wrist --cost pose
python scripts/record.py --controllers MPC PPO --magnify 20          # side by side, error drawn x20
```

`record.py` writes `results/videos/*.gif` (and `.mp4` with `pip install imageio imageio-ffmpeg`); videos are not committed.

Green is the reference path, red the tool's actual path (`--magnify` exaggerates the
error, which is millimetres). The metrics print in the terminal.

## On the lab robot (lab PC, inside the ros2 container)

The `hw_*.py` step-test and recording scripts need only NumPy and ROS 2. Running the
benchmark controllers on the arm (the `pid_gravity_control` node and `hw_rehearse.py`) also
needs MuJoCo, SciPy and OSQP in the container: see `docs/HARDWARE_KIT.md`. Always with a partner, hand on the E-stop, and step tests
only with staff approval (see `docs/`).

```bash
python3 scripts/hw_record.py --out still.csv          # read-only, Ctrl+C to stop
python3 scripts/servo_id.py plan --joint 5 --amps 0.1 0.2 --out plan_j5.csv
python3 scripts/hw_step_test.py --plan plan_j5.csv --dry-run
python3 scripts/hw_step_test.py --plan plan_j5.csv --out step_j5.csv   # staff present
python3 scripts/servo_id.py fit step_j5.csv            # on a laptop (needs SciPy)
```

`hw_step_test.py` switches to `forward_velocity_controller` (as the course's Lab 7
code does), never commands more than 1 rad/s, aborts to zero if the joint leaves
+-0.5 rad or joint states stop for 0.1 s, and always switches back to
`scaled_joint_trajectory_controller`.

## Comparison protocol

| Rule | How |
|---|---|
| Same interface | per comparison, every controller outputs joint velocities through the same servo model, or joint torques through the same direct_torque model |
| Same safety limits | velocity commands are clipped at the speed limit (pi rad/s in the servo; the shared limiter, PID+ModelFF and the residual keep 0.95 pi, MPC/NMPC's QP pi, a small difference that favours MPC/NMPC on raw-reference wrist runs); in torque mode a joint over its speed limit is a protective stop, charged in the cost for every step not completed |
| Same information | same joint reference, same sensor noise, nominal model only, never the plant (but the velocity servo's bandwidth and delay are not randomized, so MPC's and PID+ModelFF's servo model is exact in tuning and testing; the robustness sweep varies them). Preview: PPO/SAC get 10 future joint positions (0.2 s); MPC/NMPC use future positions and velocities over the same 0.2 s; PID+ModelFF looks ahead by the servo delay; t1/t2 also get the reference's inverse-dynamics feedforward (known differences) |
| Same objective | PPO's objective for everyone: `metrics.ppo_episode_cost` = shared stream cost (`stream-cost-v1`, `--cost position` or `pose`) + failure surrogate + MPC-constraint penalty (weight 1000 for every controller, decided Nov 24); RL learns from a training reward instead: "shaped" (the same cost rescaled: per-decision x1e3 floored at -50, capped failure charge, normalized rewards), because the raw objective's failure terms are ~1e6x the tracking terms and PPO then learns only "don't fail" (Nov 24 run), or, for the headline PPO/SAC rows, the hand-designed "tracking" reward (joint, tool-position and joint-velocity tracking bonuses, not part of the shared cost); checkpoints are always selected, and scored, on the exact objective. Unlike Kunapuli et al. (classical tuned on RL's reward), here the classical tuner optimizes the true cost directly while RL learns from a proxy, a difference that disadvantages RL; see docs/PPO_BENCHMARK.md |
| Same failure rule | joint error > 0.5 rad (L-infinity over joints) from the tracked joint reference, a sample cost >= 0.05, a non-finite state, or (torque) a joint over its speed limit ends the episode for every controller; a failed episode scores infinity in the benchmark |
| Tuned as well as possible | Optuna TPE, 3 seeds, each run until converged (<1% gain over 30 trials, 40-200 trials; one wrist PID+g (feasible ref) seed stopped at the 200-trial cap); per-joint gains for VelPID+FF, joint-scaled gains for the torque PID/CTC, scalar kp/ki/kd for PID+g and PID+ModelFF; every MPC/NMPC picks its rate among those whose solve fits the step (velocity: MPC 50/100/250 Hz, NMPC 50/100 Hz; torque: 50/100 Hz; see the Decision rate row for the rates chosen); search ranges were widened when an optimum hit a bound during development, but some final optima still sit at an edge (e.g. PID+g kd 2.9-3.0 of [0, 3], PID+ModelFF wrist i_limit at its lower bound; tune.py prints these); RL hyperparameters were not searched (PPO: lr 3e-4, 256x256 network, as in `ppo/train.py`), which favours the classical side; convergence curves in `results/convergence_*.png` |
| Same data distribution | the same randomization (`randomization.py`): classical tuning uses 6 fixed draws per seed, RL samples a new plant and speed every episode (far more draws; see Budget) |
| Properly applied baselines | joint-space controllers also run on a feasible re-planned reference (`... (feasible ref)`), scored against the original task |
| Held-out testing | 4 plants from an unused seed, plus +2 kg payload outside the training range. The held-out runs reuse the sensor-noise sequences of tuning conditions 0-3 (`UREnv(seed=i)` in both); negligible at 1.5e-5 rad, but not independent noise |
| Decision rate (not equal) | velocity: PPO, SAC 50 Hz; PPO residual 50 Hz on a 500 Hz PID+ModelFF; PID+g 125 Hz; MPC 250 Hz (its tuner's pick; the raw-reference MPC picked 100 Hz on one wrist seed); NMPC 100 Hz (50 Hz on one wrist/pose seed); VelPID+FF, PID+ModelFF 500 Hz. torque: PPO t1/t2 100 Hz; MPC 100 Hz; NMPC 50-100 Hz; PID+FF, PID+g, CTC 500 Hz. Matched-rate check: MPC (feasible ref) re-tuned at 50 Hz (`results/tuned_gains_velocity_dr_matched50hz.json`) |
| Reference (not equal) | "(feasible ref)" rows track an offline re-planned joint reference within speed/acceleration limits; PPO, SAC, t1, t2 track the raw IK reference (wrist: 1.7x the speed limit at 1.0x) |
| Budget (not equal) | classical: Optuna 40-200 trials x 6 plants x 3 seeds, about 700-10,000 s of simulated time per seed (failing trials stop early); RL steps are decisions (50 Hz: 0.02 s each): PPO shaped 3M steps = 60,000 s (10M: 1 seed), PPO tracking and SAC 1M = 20,000 s, t1 3M and t2 1M at 100 Hz = 30,000 / 10,000 s per seed |
| Hardware rate | on the arm every controller runs in the node's 100 Hz loop with its simulation-tuned gains (PID+g tuned at 125 Hz, MPC 250 Hz, PID+ModelFF 500 Hz; the node warns); hardware runs are compared with `hw_rehearse.py` (same 100 Hz loop and safety layer), not with the simulation tables. The command the hardware session actually sends is fed back to the offset observers of MPC, the shared limiter, PID+ModelFF and the residual before each decision (`notify_sent`, Dec 3) |
| Limit violations (how counted) | the constraint penalty and the "violations per run" counts judge each command against the servo's speed/acceleration limit using an observer's estimate of the servo state: MPC/NMPC are judged with their own observer (`env.py`), every other controller with the monitor's (gain 0.2), so the counts are partly model-dependent. Plant-side check, the same for everyone: `scripts/servo_limit_check.py` measures how often the simulated servo itself hit its acceleration limit (also the `servo_acc_limit_pct` column of new evaluations). On the wrist at 1.0x MPC/NMPC never do (0 %), the feasible-ref PID-type controllers 0.1-2.4 % of steps although the monitor counts 0 for them (checked on tuning seed 0, one plant) |
| Action authority | PPO/SAC: qd_ref +/-0.5 rad/s around the reference, no limiter; PPO residual +/-0.05 rad/s inside the limiter; classical: full range behind the limiter or MPC's QP |

Label every result with its interface, decision rate, task and cost.

For PPO implementation, reward/termination details, checkpoint selection and
reproducible run commands, see [PPO benchmark protocol](docs/PPO_BENCHMARK.md).
The [PPO loss explanation](docs/PPO_LOSS.md) describes every reward and optimizer
term and includes commands for replaying the trained checkpoint in the browser.
For the circle penalty experiment, run `train_ppo.py --task circle --check-only` first
(the constraint penalty defaults to 1000 everywhere). Matched baseline tuning uses
`tune.py --mode velocity --task circle --dr 6 --rate-hz 50`, which writes
`results/tuned_gains_velocity_dr_circle_50hz.json`; `evaluate_velocity.py` reads the rate and
penalty from that gains file:
`python scripts/evaluate_velocity.py --task circle --gains results/tuned_gains_velocity_dr_circle_50hz.json --out-dir results/circle --ppo-dir <circle PPO folder> --ppo 0 1 2`.
The classical action range is broader than PPO's +/-0.5 rad/s residual range;
equal scoring and rate do not fully equalize this comparison.

## Tasks

| `--task` | What | Why |
|---|---|---|
| `circle` | 5 cm radius circle in world Y-Z, fixed orientation, two complete turns with smooth ramps | initial circle PPO experiment; shared IK and preview |
| `figure8` | figure-8 in the x-z plane, tool orientation fixed | joint reference always within limits |
| `wrist` | 10 cm sweep with the wrist near singular | at speed 1.0 the joint reference needs 1.7x the speed limit, so controllers must trade position, orientation and limits |

## Adding a controller (MPPI, RL policy, ...)

Subclass `controllers.base.Controller`, set `output = "velocity"` and return joint-velocity
commands (rad/s) from `act(obs, ref)`, or `output = "torque"` and return gravity-free joint
torques (Nm; the robot adds gravity). Use only `obs` (t, q, qd), the shared `Reference`
(`ref.at(t)`, `ref.preview(t, horizon=10, step=1/rate_hz)`, `ref.p`, `ref.R`) and the nominal
model. Then add the controller and its search space to `SPACES["velocity"]` (or `["torque"]`)
in `scripts/tune.py` and to `CLASSES`/`NAMES` (or `TORQUE_CLASSES`/`TORQUE_NAMES`) in
`ur7e_bench/controllers/factory.py`, and add the new file to `tests/test_files.py`.

## Metrics (norms explicit)

* `ee_rmse_mm`: sqrt(mean_k ||p_k - p_ref,k||_2^2); `ee_peak_mm`: max_k ||p_k - p_ref,k||_2 (L-infinity over time)
* `ori_rms_deg`, `ori_peak_deg`: RMS / max over time of the orientation error angle of R_k R_ref^T
* `joint_peak_rad`: max_k ||q_k - q_ref,k||_inf; effort, smoothness, saturation, compute time (median, p99)

Shared cost per step: ||p - p_ref||_2^2 + (L theta)^2 + small effort and smoothness terms,
with L = 0 m (`--cost position`) or 0.1 m (`--cost pose`, 1 deg counts like 1.75 mm).
PPO retains the exact shared stream cost, including torque effort and changes
across decisions, and now adds configurable large penalties for violating MPC's
speed/nominal-acceleration command constraints **before servo clipping**. The
default is -1000 per violating joint/constraint per 20 ms. Original benchmark
cost and augmented PPO cost are reported separately; `--constraint-penalty 0`
recovers completed returns of `-10000 * episode_cost`. All benchmark controllers
share failure guards; failure padding prevents avoiding future penalties by
ending an episode early. See the protocol for bounds, units and run commands.

## Current results (simulation, frozen Nov 26; RL additions Nov 29 - Dec 1; robustness sweep Nov 30)

Protocol: every controller tuned to convergence on the same 6 randomized plants per tuning
seed (3 seeds) under the shared objective (stream cost + MPC-constraint penalty 1000 + failure
rule); PPO trained on the same plant distribution and speeds. Reported: median over seeds of
the mean over held-out plants, **L2 RMSE of the tool position** (mm) and RMS orientation angle
(deg); FAIL = any held-out episode broke the shared failure rule. Full tables:
`results/figures/summary_velocity.md`, `summary_torque.md`; figures: `python scripts/make_figures.py`.

**Velocity interface (hardware path), speed 1.0x:**

| Controller | figure8 / position | wrist / pose |
|---|---|---|
| MPC (feasible ref) | **0.21** | **0.64 mm, 1.44 deg** |
| MPC (feasible ref) re-tuned at 50 Hz, PPO's decision rate (Dec 3, same tuner, plants and seeds) | 0.45 (+2 kg: 0.81) | not run |
| NMPC (task space) | 0.46 | 0.62 mm, 1.27 deg |
| MPC (raw IK reference) | 0.33 | 15.4 mm, 5.8 deg |
| PID+g (feasible ref) | 0.45 | 3.55 mm |
| PID+ModelFF (feasible ref) | 0.54 | 2.77 mm |
| PID+ModelFF refined (feasible ref): Mihir's anti-windup + disturbance feedforward, same tuner, protocol and held-out plants (`results/v2/`) | 0.57 (+2 kg: 0.53; fixes the frozen row's +2 kg FAIL at 0.25x) | 2.57 mm, 2.06 deg (+2 kg: 3.13 vs 3.70) |
| VelPID+FF (feasible ref) | 0.73 | 4.40 mm |
| PID-type, raw reference | 0.39-0.72 | FAIL |
| PPO residual on PID+ModelFF (feasible ref) | 0.52 | 2.66 mm |
| PPO, tracking reward (Nov 29, 1M steps) | 1.38 (+2 kg: 3.19, no failure) | FAIL (5.1-7.5 mm, 3.7-4.7 deg below full speed); breaks the speed/acceleration limits on all 3 seeds; +2 kg: FAIL at 3 of 4 speeds |
| SAC, tracking reward (Nov 30, 1M steps, 3 seeds) | 10.38 (+2 kg: 10.21, no failure); later checkpoints break the acceleration limit, so selection on the shared objective keeps early ones (200k steps), which still break it occasionally (about 1.3 per run held-out, 3.3 with +2 kg) | 14.17 mm, 5.3 deg (+2 kg: 18.29), no failure but about 62 joint-speed and 42 acceleration-limit violations per run at 1.0x (about 39 speed at 0.75x; none at 0.25x) |
| PPO, shaped reward (3M steps) | 6.58 (+2 kg: 9.00, no failure) | FAIL (27.5 mm at 0.25x) |
| PPO, shaped reward, 10M steps (1 seed, Nov 28) | | 17.4 mm, 7.9 deg, no failure but limit violations; +2 kg: FAIL at 3 of 4 speeds |

**Torque interface (simulation only), speed 1.0x:**

| Controller | figure8 / position | wrist / pose |
|---|---|---|
| MPC (feasible ref) | **0.22** | **0.62** |
| NMPC | 0.37 | 0.88 |
| PID+FF / PID+g / CTC (feasible ref) | 0.53-0.56 | 0.70-0.73 |
| PID+FF / PID+g / CTC (raw reference) | 0.49-0.54 | FAIL |
| PPO on torques (t1, Dec 1): torque = nominal inverse dynamics of the reference + learned correction (up to 30 / 5.6 N m); tracking reward, 3M steps, 3 seeds | 2.57 (+2 kg: 3.03, no failure) | FAIL from 0.75x (joint speed limit); 2.16 / 3.86 mm at 0.25 / 0.5x |
| PPO with PD-target actions (t2, Dec 1): fixed PD around the reference + the same feedforward, the policy shifts the PD target; partly model-based; 1M steps, 3 seeds | 1.23 (+2 kg: 2.16, no failure) | FAIL from 0.75x (joint speed limit); 2.10 / 3.04 mm at 0.25 / 0.5x |

**Robustness sweep (figure-8, 1.0x, velocity interface; no retuning or retraining; 3 held-out plants x 3 seeds):**
one factor changed at a time, everything else nominal. L2 position RMSE (mm); full table and figure:
`results/figures/robustness_sweep.md` / `.png` (`python scripts/robustness_sweep.py --plants 3`).

| Controller | nominal | servo time constant x2 | servo delay 12 ms (nominal 4) | link mass and inertia x1.2 | unmodeled payload 3 kg | sensor noise x100 | control rate x0.25 |
|---|---|---|---|---|---|---|---|
| MPC (feasible ref) | **0.23** | 0.71 | 3.19 | 0.32 | 0.49 | 0.64 | 1.08 |
| NMPC | 0.46 | 0.63 | 4.64 | 0.44 | 0.44 | 0.79 | 1.45 |
| PID+ModelFF refined (feasible ref) | 0.57 | **0.40** | 1.30 | 0.55 | 0.50 | 0.64 | 0.48 |
| PID+ModelFF (feasible ref), frozen | 0.54 | FAIL | FAIL | 0.54 | FAIL | 0.82 | 0.50 |
| PID+g (feasible ref) | 0.46 | 1.95 | **0.57** | 0.50 | 0.81 | 1.25 | FAIL |
| VelPID+FF (feasible ref) | 0.74 | 12.26 | 16.24 | 0.85 | 12.13 | 0.97 | 0.89 |
| PPO residual (on frozen PID+ModelFF) | 0.51 | FAIL | 0.48 | 0.49 | 0.62 | 0.82 | (trained rate only) |
| PPO, tracking reward | 1.39 | 8.96 | 2.51 | 2.41 | 7.84 | 1.64 | (trained rate only) |
| SAC, tracking reward | 10.31 | 15.03 (FAIL at x0.5) | 10.12 | 10.00 | 13.42 | 10.26 | (trained rate only) |

**Findings**

* **Properly applied model-based control wins.** On the hard task the best controllers are
  MPC on a feasible plan and NMPC (tied). The best plain PPO (tracking reward) is about 6x
  behind MPC on the figure-8 (1.38 vs 0.21 mm) and fails the wrist task at full speed.
  NMPC's earlier lead came from the infeasible reference the joint-space controllers were
  given, not from the controller.
* **Residual RL is a complement, not a replacement.** A PPO correction on top of PID+ModelFF
  improves it 5-13 % on the figure-8 and 4-6 % on the fast part of the wrist task, removes the
  base's one +2 kg failure, but adds error where the base is already accurate (+39-48 % on the
  slow wrist runs). It stays well behind MPC.
* **The RL reward matters more than the training budget.** 10M steps ended where 3M did
  (figure-8: about 3.9 mm validation; wrist/pose: no longer fails, but 13-17 mm with limit
  violations and FAIL with +2 kg); an integral-feature / 100 Hz interface (v2) was worse
  (13.3 mm). Marcos's tracking reward (`--reward tracking`: bonuses for joint, tool-position
  and joint-velocity tracking) took the figure-8 from 6.58 to 1.38 mm at 1.0x in 1M steps,
  3 seeds, with no failures, no limit violations and no failure with +2 kg. On the wrist task
  the same reward breaks the speed/acceleration limits on every seed and fails at full speed
  (5.1-7.5 mm below it; FAIL at 3 of 4 speeds with +2 kg): it only scales the
  reward down by ~10 % per violation and pulls toward the raw IK reference, which is
  infeasible there. A reward that works on one task did not transfer; the model-based
  controllers used the same setup on both.
* **The decision rate explains part of the gap, not all of it.** MPC chose 250 Hz in tuning while
  PPO and SAC decide at 50 Hz. Re-tuned at 50 Hz with the same protocol, MPC still gets 0.45 mm on the
  figure-8 at 1.0x (+2 kg: 0.81) against PPO's 1.38 (3.19): 3x instead of 6.5x. On the torque
  interface MPC, NMPC and both RL variants all decide at 100 Hz. The tuner put MPC's disturbance gain
  at the edge of its range (0.98-1.0 of [0.02, 1]) at 50 Hz; 1 is the largest value the observer allows
  (a full correction every step), so this is a physical bound, not an unexplored range.
* **Torque-level RL learns, but stays behind.** With the reference's inverse-dynamics feedforward
  given to it (as CTC has), PPO learns to close the loop on torques: 2.57 mm on the figure-8 at
  1.0x, no failures, also with +2 kg, with a 3M-step budget (short pilots still failed the
  path). Letting it move the target of a fixed PD instead gives 1.23 mm in 1M steps. Both stay
  behind the tuned torque controllers (MPC 0.22, NMPC 0.37, PID/CTC 0.53-0.56 mm). On the wrist
  task both fail from 0.75x on the joint speed limit: like velocity PPO they follow the raw joint
  reference (1.7x the speed limit at 1.0x), while MPC on a feasible plan stays at 0.62 mm
  and PID/CTC at 0.70-0.73 mm. SAC on the wrist task completes the path at 1.0x (14 mm) only by breaking the
  joint speed limit about 60 times per run (and the acceleration limit about 40 times).
* **Robustness depends on structure, not on learned vs model-based.** With the servo twice as
  slow, PPO's error grows 6x and the residual fails, while MPC, NMPC and the refined PID+ModelFF
  stay under 0.8 mm. Unmodeled delay hurts the predictive controllers a lot (MPC 0.23 -> 3.19 mm,
  NMPC 0.46 -> 4.64 mm at 12 ms; VelPID+FF degrades even more, 0.74 -> 16.24 mm) and PID+g least among the classical controllers (0.46 -> 0.57 mm); the PPO residual
  and SAC do not get worse (0.51 -> 0.48, 10.31 -> 10.12 mm). The frozen PID+ModelFF fails under
  servo lag, delay and 3 kg; with anti-windup (refined) it never fails, so that fragility was
  integrator windup. RL was trained with randomized payload, gripper and friction but not servo
  dynamics; the classical gains were tuned at the nominal servo, so neither side saw these changes.
* With an unmodeled +2 kg payload, MPC (feasible ref) stays under 1 mm everywhere. On the
  torque interface, CTC on the raw reference fails the +2 kg figure-8 on tuning seed 0 at every
  speed (joint speed limit; that seed has the smallest integral limit, 0.0024), and CTC
  (feasible ref) fails the +2 kg wrist/pose task on seed 2 (largest integral limit, 5.85);
  reported as found, the protocol was frozen before this test was looked at.

**How the baseline can be sabotaged (each measured in this repo):**

| Pitfall | Before | After |
|---|---|---|
| Infeasible joint reference (wrist, 1.7x the speed limit) | MPC 15.4 mm | 0.64 mm on a feasible plan |
| No constraint handling under the shared penalty | PID-type 20-80 mm (Nov 25) | 0.2-4.4 mm with the shared servo limiter |
| Placeholder sensor noise (1e-4 rad) | PID "unstable" on 2 of 3 seeds with +2 kg | stable with the measured 1.5e-5 rad |
| Badly scaled RL reward | PPO 114 mm, not learning | 4-6.6 mm with the shaped reward |
| Position-only RL reward | PPO 6.58 mm, joints drift (5.5 deg tilt in the hardware rehearsal, trips the joint guard) | 1.38 mm with the tracking reward (figure-8; fails the limits on the wrist task) |

The last row is the same effect in the other direction: fairness applies to the RL baseline too.

## Model parameters: measured vs placeholder

| item | where | value | status |
|---|---|---|---|
| kinematics | `model.py` | Menagerie UR5e | **checked**: within 1.7 mm (L2) / 0.0 deg of the course's UR7e model, and within 0.58 mm (L2, worst pose) / 0.18 deg of the lab arm's reported poses (Nov 23; `scripts/kinematics_check.py`) |
| joint sensor noise | `env.MEASURED_JOINT_NOISE_STD` | 1.5e-5 rad | **measured** on the lab arm (Nov 23, 62 s at rest) |
| gripper | `model.py`, `models/robotiq_hande/` | Robotiq Hand-E model (housing + fixed-open fingers), scaled to 1.07 kg | **seen** on the arm; mass from Robotiq's manual; housing inertia approximate; camera mount mass not included |
| TCP offset | `model.py` | 13.5 cm | fingertip site of the supplied Hand-E model (Lab 5 code uses 14 cm) |
| velocity servo: bandwidth, delay, accel limit | `env.py` | 50 rad/s, 4 ms, 40 rad/s^2 | **placeholder** until step tests (`hw_step_test.py`) |
| command path | `env.py` | 500 Hz, pi rad/s cap | **to change**: course code streams at ~100 Hz and caps 1 rad/s |
| residual friction | `model.PlantParams` | 0.5/0.1 Nm s/rad, 1.0/0.2 Nm | placeholder |

Lab arm facts (Nov 23): `/joint_states` at 499 Hz with rare gaps up to 60 ms; the driver
also offers `forward_effort_controller` and per-joint effort commands, which need
PolyScope 5.23+ (version on the pendant still to be checked).

## Open questions (keep this list current)

### For course staff / TA

| # | Question | Why it matters | Status |
|---|---|---|---|
| 1 | Which PolyScope version runs on the arm? | Torque control on hardware needs 5.23+ | assumed 5.22 (staff, Nov 19); `/dashboard_client/get_polyscope_version` would confirm |
| 2 | The speed slider reads 20%. Can it be 100% for supervised runs, and does it scale `forward_velocity_controller` commands? | At 20% the servo identification and all hardware tracking would be off | partly answered: up to 60-70 %, raised in small steps; whether it scales velocity commands is to be measured (step tests at two slider settings) |
| 3 | May we book a supervised slot for velocity step tests (one joint, up to 0.4 rad/s; later about 1.2 rad/s to identify the acceleration limit)? | Replaces the placeholder servo model | answered: no booking, go during a TA's office hours |
| 4 | May every hardware controller use `forward_velocity_controller` (as in Lab 7)? | Our whole hardware path assumes it | likely yes (Lab 7 uses it); confirm |
| 5 | Is 1 rad/s a class rule or only Lab 7's choice? | Our tasks need up to 2.1 rad/s (figure-8) and 5.3 rad/s (raw wrist reference) at full speed | answered: Lab 7's own choice (`max_speed = 1`), not a robot limit; we keep 1 rad/s until staff confirm otherwise |
| 6 | What does the wrist-camera mount weigh? | Missing tool mass in the model | open |
| 7 | Is a torque-mode comparison in simulation only enough, with velocity mode on hardware? | Scope | TA asked for torque in sim, also on the learned side (Nov 30): done, PPO on torques (t1, t2) above; hardware stays velocity |
| 8 | On the wrist task, is a feasible re-planned joint reference the right "properly applied" baseline for joint-space controllers? | Fairness of the headline NMPC result | implemented as extra controllers; confirm with TA |
| 9 | Is the wrist-singularity task the kind of "hard task" wanted, or also a contact or disturbance task? | Scope | open |
| 10 | Which controllers must run on hardware: all, or the best classical plus the best RL? | Lab time | open |
| 11 | What joint speed limit is set in the arm's safety configuration? | Torque-mode protective stop in the simulator assumes the rated 180 deg/s (`env.PROTECTIVE_STOP_SPEED`) | open |

### For the team

| # | Decision | Current default |
|---|---|---|
| 1 | The shared cost: position only or pose (orientation lever 0.1 or 0.15 m), and the effort/smoothness weights | both implemented (`--cost`); pose proposed |
| 2 | Tuning "as good as possible" | implemented Nov 23: tune to convergence, per-joint PID, MPC/NMPC rate tuned, feasible-reference baselines, widened ranges |
| 3 | Decision rate per controller in torque mode | PID+FF and CTC 500 Hz; MPC/NMPC tuned among 50/100 Hz (250 Hz solves too slowly) |
| 4 | RL action space in torque mode: raw torques or a correction on the shared inverse-dynamics feedforward | correction proposed |
| 5 | Owners: NMPC (Ryan also owns integration), the MJX/Brax GPU port, the second RL method | open |
| 6 | MPC-constraint penalty in every controller's tuning objective | decided Nov 24: weight 1000 for all (same as PPO) |
| 7 | Gripper model | decided Nov 24: supplied Hand-E model scaled to Robotiq's 1.07 kg, TCP 0.135 m |

### Known gaps (engineering)

* The simulator streams commands at 500 Hz with a pi rad/s cap; the course path is about 100 Hz from Python with a 1 rad/s cap.
* The velocity-servo model (50 rad/s, 4 ms, 40 rad/s^2) is a placeholder until step tests.
* The constraint penalty (1000 per violated joint limit per 20 ms) dominates the tracking cost; every classical velocity controller and the PPO residual therefore run behind the same servo limiter MPC enforces (`controllers/limiter.py`, decided Nov 25); plain PPO and SAC are only penalized.
* Tuck demo: `docs/TUCK_DEMO.md`, the figure-8 around the lab tuck pose (task `figure8_tuck`, no staged move), MPC / PID+g / PPO side by side with `scripts/tuck_demo.py`.
* Hardware: `docs/HARDWARE_KIT.md` (NumPy policy export, node support for every controller, `scripts/hw_rehearse.py`). Dry runs on the lab arm (Nov 29): node loop 10 ms median; no closed-loop tracking result is in the repo yet.
* Torque-mode RL (PPO `--interface t1` / `t2`) and SAC are trained and evaluated on the figure-8 and the wrist task (pose cost); SAC is velocity-only. RL follows the raw joint reference (no feasible re-planning for RL). The hardware node refuses torque policies.
* Units of `/joint_states` effort are unverified (probably motor current).
* `hw_record.py` and `hw_step_test.py` have not yet run on the real ROS setup: start with `--dry-run`.

The benchmark mounts the supplied Robotiq Hand-E at `attachment_site`, with
its fingers fixed open. Housing and finger inertias (1 kg in the supplied file) are scaled to
Robotiq's 1.07 kg; gripper mass randomization scales all three bodies and their inertias. The tracking interface
remains six arm joints and six torque motors. The standalone articulated
`models/robotiq_hande/hande.xml` and inspection `scene.xml` are preserved unchanged,
including the finger actuator and coupling. The supplied upstream README describes
additional example scripts that are not included here. The browser viewer bundles
both arm and gripper meshes and licenses.

Adding the Hand-E replaced the old cylinder inertia and 15 cm TCP estimate (decided Nov 24);
every result in the tables above (frozen Nov 26 and later) uses the Hand-E model.

## Rules for committing

* Never commit `.venv/`, PDFs (including course handouts), zips, model checkpoints, or anything
  with passwords or tokens. The hook (`check_commit.py`) blocks most of these; run
  `git add -A --dry-run` before committing anyway.
* Run `pytest -q` before pushing.
* Only add a reference below after opening it and checking it says what we cite it for.

## References

Every source below has been opened and checked against what we use it for
(two independent review rounds), and its title, authors and venue were checked
against the source itself; venues are given only where the source states them. Only add a reference here after the same check.

**Benchmarking method**
- Kunapuli, Welde, Jayaraman, Kumar, [Leveling the Playing Field: Carefully Comparing Classical and Learned Controllers for Quadrotor Trajectory Tracking](https://arxiv.org/abs/2506.17832) (RSS 2025; [project page](https://pratikkunapuli.github.io/rl-vs-gc)). Source of the fairness rules: same objective, same tuning data, same feedforward/preview. Geometric-controller gains tuned with Optuna on the RL reward; 10-waypoint preview for both controllers.
- Song et al., [Reaching the Limit in Autonomous Racing: Optimal Control versus Reinforcement Learning](https://arxiv.org/pdf/2310.10943) (Science Robotics, DOI 10.1126/scirobotics.adg1462). With the objective equalized on the nominal model, MPC and RL tied on lap time.
- Mahmood et al., [Benchmarking Reinforcement Learning Algorithms on Real-World Robots](https://ar5iv.labs.arxiv.org/html/1809.07731). On UR5, Dynamixel and Create 2 tasks, scripted controllers beat RL where a good script was easy to write.
- Henderson et al., [Deep Reinforcement Learning that Matters](https://ar5iv.labs.arxiv.org/html/1709.06560). Two groups of 5 identically configured TRPO runs differed significantly; motivates reporting several seeds (we use 3; more is future work).
- Agarwal et al., [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) (NeurIPS 2021 proceedings). Interquartile mean, stratified bootstrap CIs, probability of improvement (rliable).

**UR5e / UR7e robot**
- Universal Robots, [DH parameters for calculations of kinematics and dynamics](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/). One table for "UR5e/UR7e": identical DH parameters, link masses and centres of mass (inertias listed as zero for links 1-5).
- Universal Robots, [Max joint torques](https://www.universal-robots.com/articles/ur/robot-care-maintenance/max-joint-torques/). UR5/UR5e/UR7e: 150, 150, 150, 28, 28, 28 Nm.
- Universal Robots, [UR7e datasheet](https://www.universal-robots.com/manuals/latest/en/datasheets/ur7e/). 7.5 kg payload, 850 mm reach.
- Universal Robots, [Release note 5.23](https://www.universal-robots.com/articles/ur/release-notes/release-note-software-version-523x/). Direct torque control (500 Hz) first available in PolyScope 5.23, so not on the lab's 5.22 arms.
- Clochiatti et al., [Electro-mechanical modeling and identification of the UR5 e-series robot](https://www.cambridge.org/core/product/1AE5BAE866D9046F79C4B159BEA2B45F/core-reader) (Robotica 42(7), 2024). UR5e: 100:1 gearing, reflected motor inertia dominant, viscous + Coulomb friction.
- Google DeepMind, [MuJoCo Menagerie UR5e](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/universal_robots_ur5e/README.md). Source model (converted from the ROS-Industrial URDF; position actuators, which we replace with torque motors).

**Closest precedents and design evidence**
- Pane, Nageshrao, Kober, Babuska, [Reinforcement learning based compensation methods for robot manipulators](https://lirias.kuleuven.be/bitstream/123456789/676136/2/Pane2019ReinforcementLearningBased.pdf) (Engineering Applications of Artificial Intelligence; accepted manuscript (c) 2018). PD, MPC, ILC and RL compensators on a real UR5 at 125 Hz with velocity commands: the closest precedent to our velocity-interface comparison.
- Aljalbout et al., [On the Role of the Action Space in Robot Manipulation Learning and Sim-to-Real Transfer](https://arxiv.org/pdf/2312.03673). Over 250 PPO agents, 13 action spaces, real Franka Panda: torque actions transferred worst on reaching (64 +- 27 % real vs 100 % sim); velocity/delta actions best. Motivates our velocity-action RL.
- Zakka et al., [MuJoCo Playground](https://arxiv.org/html/2502.08844v1). GPU-parallel MJX training with sim-to-real transfer; planned GPU training stack.
- NVIDIA, [UR10e gear-insertion sim-to-real](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/). 60 Hz RL policy outputting joint-position steps into a 500 Hz URScript impedance controller; zero-shot transfer.
- Kleff et al., [High-frequency nonlinear model predictive control of a manipulator](https://mg.is.mpg.de/publications/kleff2021high) (ICRA 2021). DDP-based NMPC at 1 kHz on a torque-controlled 7-DoF arm; reference for the task-space NMPC extension.
- Howell et al., [Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo](https://arxiv.org/abs/2212.00541v2) (MuJoCo MPC). iLQG, gradient and predictive-sampling planners on the same MuJoCo model.

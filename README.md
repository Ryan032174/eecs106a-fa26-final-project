# UR7e benchmark: learned vs model-based control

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
pytest -q
```

PPO training also needs `pip install -r requirements-ppo.txt` (pulls in PyTorch, CPU is fine).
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

**Current scope.** The lab arms run PolyScope 5.22, which has no direct torque control, so
the comparison runs on the **velocity interface** (`UREnv(mode="velocity")`): every controller
outputs joint-velocity commands to a model of UR's velocity servo. The torque mode is kept for
reference but is not the main comparison.

## Layout

```
models/ur5e/                  UR5e meshes + Menagerie source XML (BSD-3, see LICENSE)
models/robotiq_hande/         supplied Hand-E MJCF + STL meshes (BSD-2, see LICENSE)
ur7e_bench/
  model.py                    nominal and plant models (gripper, payload, friction)
  references.py               tasks: figure8 and wrist (hard) -> IK -> q, qd, qdd (+ shared preview)
  env.py                      shared env, 1 kHz physics; modes torque / position / velocity
  randomization.py            single source of domain randomization (tuning AND RL use it)
  rl_env.py                   Gymnasium env for RL (velocity actions at 50 Hz, 10-step preview)
  policy_interface.py         shared 90 observations and residual-action mapping
  constraints.py              MPC bounds, nominal offset observer and PPO penalties
  metrics.py                  tracking metrics (norms stated) and the shared episode cost
  controllers/base.py         controller interface + gravity-free nominal dynamics
  controllers/classical.py    CTC, PID+FF (torque); VelocityPIDFeedforward (velocity)
  controllers/mpc.py          linear joint-space MPC on the servo model (OSQP, offset-free)
  controllers/nmpc.py         task-space NMPC (real-time iteration)
  controllers/learned.py      wraps a trained policy as a controller
scripts/
  tune.py                     Optuna tuning on the shared cost (same budget for everyone)
  evaluate_velocity.py        held-out plants + unmodeled +2 kg payload -> results/
  evaluate.py                 torque-mode evaluation (reference only)
  train_ppo.py                PPO with Stable-Baselines3 (CPU)
  servo_id.py                 plan and fit velocity step tests on the real arm
  kinematics_check.py         compare the model's kinematics with tf2_echo poses from the real arm
  check_commit.py             commit check (big files, forbidden types, secrets); run by the hook
docs/                         lab-session checklists
tests/                        test_core.py (behaviour), test_files.py (every file is the right file)
```

## Reproduce the results

```bash
python scripts/tune.py --mode velocity --dr 6                         # figure-8, position cost
python scripts/tune.py --mode velocity --dr 6 --task wrist --cost pose   # hard task, pose cost
python scripts/evaluate_velocity.py
python scripts/evaluate_velocity.py --task wrist --cost pose
```

Each `tune.py` run takes 10-20 min on a laptop CPU (3 controllers x 3 seeds x 30 trials x 6
randomized plants). Add `--only MPC NMPC` to re-tune a subset; results merge into the same file.
Output names: `results/tuned_gains_velocity_dr[_wrist][_pose].json`, and matching
`metrics_velocity*.csv` and `rmse_vs_speed_velocity*.png`.

## Comparison protocol

| Rule | How |
|---|---|
| Same interface | every controller outputs joint velocities through the same servo model |
| Information available | same references/noise; nominal model only. PPO consumes future positions; MPC/NMPC also consume future velocities |
| Scoring | shared `episode_cost`; PPO adds MPC constraint penalties. Pass the same `--constraint-penalty` to baseline tuning/evaluation for its augmented objective |
| Training distribution | shared `randomization.py`; classical tuning uses six fixed conditions per seed, PPO draws fresh episodes. Budgets are reported separately |
| Held-out testing | 4 plants from an unused seed, plus +2 kg payload outside the training range |

Label every result with its interface, decision rate, task and cost.

For PPO implementation, reward/termination details, checkpoint selection and
reproducible run commands, see [PPO benchmark protocol](docs/PPO_BENCHMARK.md).
The [PPO loss explanation](docs/PPO_LOSS.md) describes every reward and optimizer
term and includes commands for replaying the trained checkpoint in the browser.
Use `--task circle --constraint-penalty 1000` for the circle penalty experiment,
and run `train_ppo.py --task circle --constraint-penalty 1000 --check-only` first.
Matched baseline tuning uses `tune.py --mode velocity --task circle --dr 6
--rate-hz 50 --constraint-penalty 1000`; evaluation uses the same task/rate/penalty
and `--ppo-dir` pointing to the circle checkpoints.
The classical action range is broader than PPO's +/-0.5 rad/s residual range;
equal scoring and rate do not fully equalize this comparison. Historical gains
must be retuned under the current shared failure protocol before adding PPO.

## Tasks

| `--task` | What | Why |
|---|---|---|
| `circle` | 5 cm radius circle in world Y-Z, fixed orientation, two complete turns with smooth ramps | initial circle PPO experiment; shared IK and preview |
| `figure8` | figure-8 in the x-z plane, tool orientation fixed | joint reference always within limits |
| `wrist` | 10 cm sweep with the wrist near singular | at speed 1.0 the joint reference needs 1.7x the speed limit, so controllers must trade position, orientation and limits |

## Adding a controller (MPPI, RL policy, ...)

Subclass `controllers.base.Controller`, set `output = "velocity"`, and return joint-velocity
commands (rad/s) from `act(obs, ref)`. Use only `obs` (t, q, qd), the shared `Reference`
(`ref.at(t)`, `ref.preview(t, horizon=10, step=1/rate_hz)`, `ref.p`, `ref.R`) and the nominal
model. Then add the controller and its search space to `SPACES["velocity"]` in `scripts/tune.py`
and to `MAKERS` in `scripts/evaluate_velocity.py`, and add the new file to `tests/test_files.py`.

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

## Historical results (simulation, velocity interface, Nov 20)

Medians over 3 tuning seeds, held-out plants, speed 1.0x:

| Task / cost | PID+FF | MPC | NMPC |
|---|---|---|---|
| figure8 / position: position RMSE | 1.13 mm | 0.50 mm | 0.56 mm |
| wrist / pose: position RMSE, orientation RMS | 18.3 mm, 6.5 deg | 15.7 mm, 5.8 deg | 1.35 mm, 1.3 deg |

* With an unmodeled +2 kg payload, tuned PID goes unstable on 2 of 3 seeds, on both tasks.
* Tuned on position only, NMPC games the wrist task (0.5 mm but 8.6 deg tilt); that is why
  the pose cost exists.
* On the wrist task the joint-space controllers follow an infeasible joint reference; a
  time-scaled reference may be the fairer baseline (open question for the TA).
* The torque-mode results (`results/tuned_gains.json`, `metrics.csv`, `rmse_vs_speed.png`)
  predate a fix to parallel model building and should be re-run before anyone uses them.

## Placeholders to replace with measurements

| item | where | current value |
|---|---|---|
| velocity servo: bandwidth, delay, accel limit | `env.py` | 50 rad/s, 2 steps (4 ms), 40 rad/s^2 |
| Hand-E housing inertia, mounting and contact geometry | `models/robotiq_hande/hande.xml` | supplied approximations; confirm on hardware |
| TCP offset | `model.py` | 13.5 cm from flange, from supplied Hand-E model |
| residual friction | `model.PlantParams` | 0.5/0.1 Nm s/rad viscous, 1.0/0.2 Nm Coulomb |
| sensor noise | tuning and evaluation scripts | 1e-4 rad |

`servo_id.py` and `kinematics_check.py` replace the first rows once lab data exists.

The benchmark mounts the supplied Robotiq Hand-E at `attachment_site`, with
its fingers fixed open. Housing and finger inertias total 1 kg; gripper mass
randomization scales all three bodies and their inertias. The tracking interface
remains six arm joints and six torque motors. The standalone articulated
`models/robotiq_hande/hande.xml` and inspection `scene.xml` are preserved unchanged,
including the finger actuator and coupling. The supplied upstream README describes
additional example scripts that are not included here. The browser viewer bundles
both arm and gripper meshes and licenses.

Adding the Hand-E replaces the old cylinder inertia and 15 cm TCP estimate.
Retune controllers and retrain/re-evaluate policies for this model; historical
results and checkpoints were produced with the earlier tool approximation.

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
- Henderson et al., [Deep Reinforcement Learning that Matters](https://ar5iv.labs.arxiv.org/html/1709.06560). Two groups of 5 identically configured TRPO runs differed significantly; motivates our >= 10 seeds.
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

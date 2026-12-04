# PPO benchmark protocol

PPO supports circle, figure-eight and wrist tasks on the velocity interface (v1 50 Hz, v2 100 Hz) and, in simulation, the torque interface (t1/t2, 100 Hz).
The circle setup below uses the shared benchmark cost plus large negative rewards
for violating MPC's command constraints. Its original 90 observations, six
residual actions and 50 Hz decision rate are preserved. Matching the scoring
and rate does not equalize preview information, action authority or training
budgets; those differences are listed below.

## Policy and command interface

`policy_interface.py` is the shared definition, re-exported by `rl_env.py`.
The float32 observation order is:

| Slice | Feature |
|---|---|
| 0:6 | q_ref - q |
| 6:12 | qd_ref - qd |
| 12:18 | measured q |
| 18:24 | measured qd |
| 24:84 | ten future q_ref - current q, flattened in time order |
| 84:90 | previous clipped action (the residual action for PPO residual) |

Preview times are +20, +40, ..., +200 ms. The actor receives no hidden plant
parameters, TCP measurements, reference acceleration, future reference velocity
or explicit episode clock. Sensor noise is the measured 1.5e-5 rad on q and 1.5e-4 rad/s on qd (env.MEASURED_JOINT_NOISE_STD).
Unknown friction/payload and servo delay remain unobserved. Preserving this
observation also preserves its limited history and finite-horizon ambiguity.

The actor and critic each have two 256-unit hidden layers. The actor produces
six Gaussian actions, initially with log standard deviation -1. Actions are
clipped to [-1, 1] and mapped to `qd_cmd = qd_ref + 0.5 * action` rad/s.
The full command, including feedforward, is held between decisions in both
training and `PolicyController`. The common servo enforces command-speed,
acceleration-demand and total-torque limits. Physics runs at 1 kHz, the stream
at 500 Hz and the policy at 50 Hz.

Observation normalization uses VecNormalize's running statistics. Evaluation
uses a frozen copy and the same float64 calculation followed by a float32 cast.
With `--reward exact`, reward normalization is disabled and gamma = 1, so the reward is exactly
the benchmark cost below. The default `--reward shaped` and the `--reward tracking` used for the
headline results instead normalize rewards (VecNormalize) with gamma 0.98 at 50 Hz (0.99 above,
i.e. v2/t1/t2 at 100 Hz); every mode selects checkpoints and is scored on the exact objective.
The r100/r250 rate-check interfaces instead scale gamma and GAE lambda per decision
(0.98^(50/rate), 0.95^(50/rate)) to keep the same time horizon as at 50 Hz.
PPO uses its usual clipped policy surrogate and value regression.

## Benchmark cost and MPC constraint penalties

`metrics.stream_cost` is the single mathematical implementation:

```text
c_k = ||p_k - p_ref,k||_2² + (L * theta_k)²
      + 1e-9 * ||tau_k||_2² + 1e-6 * ||tau_k - tau_(k-1)||_2²      (all L2 norms)
J = sum(c_k) / N
```

Position is in metres, angle in radians and torque in Nm. `L=0` is position
cost; `L=0.1` is pose cost. Torque is exactly what `_stream_step` logs: commanded
or servo torque with nominal gravity removed, **before total-torque clipping**.
The first torque difference is zero; subsequent differences persist across
policy decisions. There is no action-change penalty.

`N = round(reference.duration * 500)`, matching `UREnv.run`. Each policy step
executes up to ten stream samples, including a shorter final interval:

```text
base_reward = -10000 * sum(interval stream costs) / N
constraint_reward = -weight * violation_count * held_duration_s / 0.02
reward = base_reward + constraint_reward
gamma = 1                                   (--reward exact)
sum(raw episode rewards) = -ppo_episode_cost
```

The base reward normalizes different-speed episodes to their individual mean
costs. With `--constraint-penalty 0`, a completed return is exactly `-10000 * J`.
The default constraint weight is **1000**: each violating joint and inequality
costs -1000 for a full 20 ms decision interval. Violating both inequalities on
one joint costs -2000. A shorter final interval is charged proportionally.
Constraint penalties accrue with duration rather than being episode-mean
normalized; log them separately from the original benchmark cost.

The actual QP constraints in `controllers/mpc.py`, also inherited by NMPC, are:

| Constraint | Default |
|---|---|
| abs(commanded joint velocity) <= velocity limit | pi rad/s on each joint |
| abs(bandwidth * (command + estimated_offset - measured_velocity)) <= acceleration limit | bandwidth 50 rad/s, limit 40 rad/s^2 |

`constraints.py` supplies the same bounds to MPC, the simulator and the PPO
penalty checker. Check the **requested full velocity command before speed or
acceleration clipping**; checking the clipped command would conceal violations.
PPO's nominal input-offset estimate uses only measured velocity and past
commands, with gain 0.2, matching the MPC observer equations. It is not added to
the 90 actor observations. Harness audits use MPC/NMPC's own offset estimate for
those controllers and the same default observer as PPO for learned policies.

Numerical margins are 1e-5 rad/s and 5e-4 rad/s^2, to accommodate OSQP's
absolute/relative solve residuals at active bounds. The check covers the current
command; PPO does not produce a future command sequence to constrain. Torque
limits and joint ranges are simulator limits, not additional inequalities in
this MPC QP. Penalties do not turn a learned policy into a hard-constrained QP.

Natural completion and failure both return `terminated=True, truncated=False`;
SB3 does not bootstrap a terminal value past the end of the reference. Rollout
buffer cuts within an unfinished episode retain normal value bootstrapping.
GAE lambda remains 0.95 (r100/r250: scaled per decision, above). Successful stream costs and rewards are not clipped.

## Failure handling

All benchmark controllers use the same checks at every stream sample:

- Invalid or nonfinite commands, states or costs are failures.
- Maximum absolute joint-reference error (L-infinity over joints) above 0.5 rad is a failure.
- Stream cost at or above 0.05 is a failure.

The cost guard bounds accepted episodes and is recorded as part of
`stream-cost-v1`. Failed or incomplete episodes score **infinity** in
`episode_cost`; tracking errors from their observed prefix remain diagnostic
and their failure reason/completion fraction are reported.

PPO needs a finite surrogate for failures. Its episode cost becomes:

```text
J_failure = (sum(observed surrogate costs) + 0.05 * missing_stream_samples) / N
            + 0.05
```

A nonfinite or over-limit failed sample contributes 0.05 to this surrogate.
Other observed samples retain their exact costs. Every failed surrogate is at
least 0.05, while every accepted completion costs less than 0.05, so ending
early cannot improve the score. The same surrogate is recomputed from harness
rollouts for validation. Benchmark cost and finite training cost are reported
separately. Checkpoints are ranked first by validation failure count, then by
mean augmented `ppo_episode_cost` (the negative raw return).

The failure reward also accounts for possible future constraint penalties.
Let `P_max = 12 * weight * episode_duration / 0.02`: there are at most twelve
violating joint/inequality pairs. On failure, additionally charge a whole
`P_max`, plus the worst penalty for the missing duration. This makes any failed
episode worse than every possible accepted completion, including completions
that violate command constraints throughout. PPO cannot escape large penalties
by deliberately ending early. Failed benchmark cost remains infinity.

Calibration tests can explicitly disable the tracking guard for step signals
that have no tracking reference. Benchmark tuning, validation and evaluation
always retain it; invalid commands and nonfinite states are always checked.

## Training and validation

The `circle` task uses the existing `scripts/trajectories.py` circle primitive,
with its missing external `ee_tracking` dependency replaced by the existing
SciPy rotation implementation. `references.CIRCLE_CONFIG` defines a **5 cm
radius, world Y-Z plane, two complete circles, 2 s cruise period at speed 1.0
and 1 s quintic speed ramps**. Orientation stays fixed. The shared IK pipeline
produces q/qd/qdd for training, validation and evaluation. The path closes and
starts/ends at rest; speed 1.0 lasts 5 s. Reference generation checks joint
velocity limits. Geometry and all parameters are recorded in the run manifest.

Training samples fresh plants/speeds from `randomization.py`: speeds
0.25/0.4/0.55/0.7/0.85/1.0, gripper mass x0.8-1.2 of 1.07 kg (0.86-1.28 kg), extra payload 0-1.5 kg and
per-joint viscous/Coulomb multipliers 0.5-1.5. Neither training nor validation
uses the +2 kg out-of-distribution payload test.

The six default validation conditions come from seed 20000 and stay identical
across PPO seeds/checkpoints. Their sensor-noise seeds are 30000 + condition
index and reset at each evaluation. Validation uses deterministic actions through
`UREnv.run` with frozen observation statistics. It never updates the training
normalizer. The held-out evaluation seed 9999 is reserved for the final report.

Validation runs before the first update, approximately every 100000 transitions
after completed PPO updates, and after the final update. Including the initial
policy makes deterioration visible. The best validation policy is saved as
`ppo_seedN.zip`; final weights are also archived as `ppo_seedN_final.zip`.

Defaults are eight subprocess environments, 1024 rollout steps per environment,
batch size 1024, ten epochs, learning rate 3e-4, clip range 0.2, target KL 0.02,
zero entropy coefficient and one CPU PyTorch thread. SB3 completes whole rollout
buffers: a request for 1000000 transitions uses 1007616 with these defaults.
Every seed receives the same requested budget; actual counts are recorded.

For exactly 1000000 transitions with eight environments, use
`--rollout-steps 1000 --batch-size 1000`: 125 full buffers of 8000 transitions.

## Live TensorBoard and the WSL runtime

Training writes TensorBoard events under `out-dir/tensorboard/ppo_seedN` by
default, alongside CSV/console logs. `--tensorboard-dir` changes the event root.
Metrics include `rollout/ep_rew_mean`, PPO losses/KL, `benchmark/*` costs,
`constraints/*` penalties/violation counts, `safety/failure_rate` and
`validation/*` checkpoint scores. Events flush at every rollout and validation.

When Windows blocks native MuJoCo imports, `scripts/train_ppo_wsl.sh` runs the
same code in Ubuntu using a Linux-native virtual environment. It defaults to
`$HOME/.venvs/eecs106a-fa26-final-project/bin/python`; `PPO_PYTHON` overrides that
path. Install `requirements-ppo.txt` in that environment. Keep the environment
and download cache on Linux's native filesystem if DrvFS renames fail. Outputs
stay in the repository, so Windows TensorBoard can read them directly.

The circle million-step run uses:

```powershell
wsl -d Ubuntu -- bash /mnt/c/<path-to>/eecs106a-fa26-final-project/scripts/train_ppo_wsl.sh --task circle --cost position --constraint-penalty 1000 --steps 1000000 --envs 8 --seed 0 --rollout-steps 1000 --batch-size 1000 --out-dir results/ppo_circle_1m
.venv/Scripts/python.exe -B -m tensorboard.main --logdir results/ppo_circle_1m/tensorboard --host 127.0.0.1 --port 6007 --load_fast=false
```

Open http://localhost:6007. Port 6006 may already belong to another dashboard.
The dashboard receives real training/validation events; it can be empty while
references and subprocesses initialize. The selected and final checkpoints
retain their separate matching normalization statistics.

## Other reproducible runs

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-ppo.txt

# Check dependencies, circle IK and zero-residual rollouts at all six training speeds.
# This command does not learn or save a policy.
.venv/Scripts/python.exe -B scripts/train_ppo.py --task circle --constraint-penalty 1000 --check-only

# Pilot, then three comparison seeds in a separate destination.
.venv/Scripts/python.exe -B scripts/train_ppo.py --task circle --constraint-penalty 1000 --steps 1000000 --envs 8 --seed 0 --out-dir results/ppo_circle_pilot
.venv/Scripts/python.exe -B scripts/train_ppo.py --task circle --constraint-penalty 1000 --steps 1000000 --envs 8 --seeds 0 1 2 --out-dir results/ppo_circle_comparison

# Retune all baselines at the matched rate and current failure protocol.
.venv/Scripts/python.exe -B scripts/tune.py --mode velocity --task circle --dr 6 --trials 30 --seeds 3 --rate-hz 50 --constraint-penalty 1000
# tune.py --rate-hz 50 writes results/tuned_gains_velocity_dr_circle_50hz.json
.venv/Scripts/python.exe -B scripts/evaluate_velocity.py --task circle --gains results/tuned_gains_velocity_dr_circle_50hz.json --out-dir results/circle --ppo-dir results/ppo_circle_comparison --ppo 0 1 2
```

Changing task/cost requires separate training and matching baseline tuning.
The tuner, PPO and SAC all default to the same penalty (1000, `constraints.DEFAULT_CONSTRAINT_PENALTY`),
so classical gains are tuned on the same augmented objective. The evaluator reads the rate and
penalty from the gains file (it has no `--rate-hz`/`--constraint-penalty` options) and rejects
mismatched penalty weights or constraint protocols rather than silently comparing different costs.
The loader checks task/cost/protocol metadata and hashes both policy and
normalization files before loading them. Old reward checkpoints cannot be
silently used in a current benchmark comparison.

## Artifacts and remaining comparison differences

Every periodic, selected, final or interrupted checkpoint has its own
`_vecnorm.pkl` and `_checkpoint.json` containing hashes and the configuration.
`_validation.csv` records checkpoint selection; `_manifest.json` records status,
selected step, constraint violations/penalty totals, requested/actual transitions, stream/physics steps, simulated
time, training/validation wall time and failure counts. Version pins, source
hashes/snapshot, Git revision and exact validation parameters are also saved.
The source snapshot includes files not yet committed. Outputs under
`results/ppo_*` and checkpoint extensions are ignored by Git.

Final evaluation uses the original four held-out plants, speeds
0.25/0.5/0.75/1.0 and the separate +2 kg payload case. CSVs report episode cost,
position/orientation RMS and peak errors, failure reason, effort, smoothness,
saturation, MPC constraint violations/penalties and median/p99 decision time.
The original `episode_cost` and augmented `ppo_episode_cost` are separate columns.
Failures are in the metrics CSV (`failed`, `failure_reason`) and counted at the end of the run.
A plot point is dropped and marked with an x when any seed or plant failed at that speed;
read plots together with the FAIL markers in the tables, never alone.

| Aspect | PPO | Classical baselines |
|---|---|---|
| Decisions in matched (circle) experiment | 50 Hz | All retuned at 50 Hz. The README's figure-8/wrist results are not rate-matched: PID+g 125, MPC 250, NMPC 100, VelPID+FF/PID+ModelFF 500 Hz (see the README's Decision rate row) |
| Preview consumed | Ten future joint positions | MPC/NMPC also consume ten future joint velocities; PID uses current reference |
| Action authority | Reference velocity +/-0.5 rad/s before speed clipping | PID/MPC/NMPC can request the full velocity range |
| History | Previous action; current feedforward/state errors | PID integrator; MPC/NMPC disturbance estimates and warm starts |
| Training conditions | Fresh draws per episode | Six fixed conditions per tuning seed |
| Budget | PPO transitions and validation evaluations | Optuna trials and simulated steps |

The matched experiment shares the plant/interface, scoring, failure rules,
decision rate and test set. It does not establish identical information,
control authority, datasets or training budgets. The near-singular wrist task
also uses an infeasible joint reference at high speeds; treat it as a separate
experiment. Hardware servo, friction, gripper and TCP estimates still require
calibration before interpreting simulation results as robot performance.

## Verification

```powershell
.venv/Scripts/python.exe -B -m pytest -q
# Numerical cost and real PPO checkpoint tests do not need MuJoCo:
.venv/Scripts/python.exe -B -m pytest tests/test_metrics.py tests/test_ppo_training.py tests/test_circle_constraints.py -q
```

The simulator checks in `test_ppo_benchmark.py` compare observations including
sensor noise, held commands, complete state/torque rollouts, final partial
intervals, cross-decision torque differences, raw returns and invalid-action
failures against the common harness. They require an approved working MuJoCo
native runtime. A Windows application-control import failure is an environment
block, not a passed simulator check or a completed training run.

The simulator-independent checks exercise actual MPC QP solutions against the
penalty constraints, the input-offset observer, circle closure/radius/ramps at
all training speeds, large pre-clipping penalties and the failure penalty bound.
Run `--check-only` successfully before starting the pilot; it catches dependency,
joint-reference or rollout failures without launching a training run.

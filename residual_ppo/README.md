# Residual PPO

This package trains a PPO correction on top of `PID+ModelFF (feasible ref)`
using the existing benchmark controller, simulator, references and scoring.
The prepared experiment contains four sequential runs: figure-eight/position
and near-singular wrist/pose, each with `shaped` and `tracking` rewards.
Each run requests exactly 1,000,000 transitions, four environments and seed 0.
Training is started explicitly; preparing or checking a plan does not train.

Install the repository's `requirements-ppo.txt`. In a working native Python
environment, run these commands from the repository root:

```bash
python -B residual_ppo/benchmark.py plan
python -B residual_ppo/benchmark.py check
python -B residual_ppo/benchmark.py run --dry-run
python -B residual_ppo/benchmark.py run
```

On this Windows host MuJoCo's native DLL is blocked by Application Control;
the launchers use the existing Ubuntu WSL Python runtime:

```powershell
.\residual_ppo\run_benchmark.ps1 -Action check
.\residual_ppo\run_benchmark.ps1 -Action run -DryRun
.\residual_ppo\run_benchmark.ps1 -Action run
```

Linux/WSL also supports `bash residual_ppo/run_benchmark.sh check` and
`bash residual_ppo/train_wsl.sh --task wrist --reward tracking --check-only`.
Set `PPO_PYTHON` to select another Linux virtual environment. All launchers
resolve paths from their own directory.

## Controller and benchmark contract

The actor observes the existing v1 90-feature vector with ten joint-position
preview samples and matching saved running observation statistics. Features
follow the feasible reference tracked by the base. PPO decides at 50 Hz;
the base updates at 500 Hz. For every base update:

```text
command = shared_servo_limiter(base_command + 0.05 rad/s * clip(action, -1, 1))
```

Training and evaluation both execute the existing `ResidualPolicyController`.
The full command goes through the benchmark's nominal speed/acceleration
limiter and its input-offset observer. The base observer receives the command
actually sent. The actor starts with zero mean and log standard deviation -2:
step-zero deterministic validation reproduces the base, while PPO samples
small residuals for learning. There is no pretrained policy or teacher loss.

Both rewards retain the shared 1 kHz physics, 500 Hz stream costs, measured
sensor noise, randomized training plants and six training speeds. Full episodes
start from rest. Failure guards and physical tracking metrics use the shared
benchmark behavior, including the feasible-reference joint guard. Position,
orientation, effort and torque-change costs are evaluated against the original
task. `wrist --cost pose` uses the benchmark's 0.1 m orientation lever.

Validation uses the same separate seeded bank as standard PPO. Checkpoints are
selected by failure count, then exact `ppo_episode_cost`, for either reward.
Selected/final checkpoints each have matching VecNormalize snapshots and
checksums and load with the existing `ur7e_bench.controllers.learned.load_ppo`.
The official evaluator accepts them through `--residual` / `--residual-dir`.

## Two learning rewards

`--reward shaped` preserves the shared benchmark-shaped training reward:

```text
r = max(-1000 * mean_shared_stream_cost, -50) - violation_count
failure: subtract 50 * (remaining_decisions_rounded_up + 1)
```

`--reward tracking` adds the versioned `residual-shared-cost-mm-v1` reward in
`rewards.py`. Let `c` be the same mean shared stream cost, `v` the requested
residual in rad/s, `v_prev` its previous value (zero on reset), `n` the number of
violating joint/inequality pairs over the interval's base updates, and `dt` the
executed interval in seconds:

```text
C = min(30,
        min(25, log(1 + c / 0.001^2))
        + 0.002 * sum((v / 0.02)^2)
        + 0.01 * sum(((v - v_prev) / 0.02)^2)
        + 5 * n)
r = -C * dt / 0.02
failure: subtract 30 * missing_stream_steps / 10 + 100
```

This retains a millimetre-scale tracking signal and explicitly regularizes
correction size and change. `c` includes pose orientation when requested,
effort and torque changes. It is an equivalent shared-cost scale, rather than
a TCP-only tolerance. No raw joint/velocity tracking bonus is added: the fast
wrist reference is infeasible. Failure padding charges the maximum missing
tail so early termination cannot avoid future negative costs. Short final
intervals are duration-weighted. `--reward exact` is also available to audit
that the summed negative return equals the exact benchmark objective.

Tracking reward components are logged under `residual_reward/` in TensorBoard.
Learning returns differ between rewards; compare validation failure counts,
exact objective and physical errors.

## Base parameters and tuning

The checked-in `results/tuned_gains_velocity_dr*.json` files predate the current
cost/constraint protocol and lack `PID+ModelFF (feasible ref)`. They are rejected
as tuned residual bases. The prepared runs therefore use an explicitly fixed
candidate: Kp=30, Ki=500, Kd=1, integral limit=0.05, base rate=500 Hz and
`plan_w_ori=0.01`. These values also appear in the repository's existing residual
controller parity test. They have not been tuned for these experiments.
Manifests and evaluation descriptors preserve that distinction; results do not
establish a comparison against the frozen table's tuned controller.
The short pipeline check reproduced failures of this fixed base on fast
held-out/OOD wrist episodes. Use newly tuned base gains for meaningful wrist
training and comparisons; a passing nominal preflight establishes execution
parity, not randomized-plant robustness.

To tune the base on the current objective before training, write new files:

```bash
python scripts/tune.py --mode velocity --task figure8 --cost position --dr 6 --seeds 3 --only "PID+ModelFF (feasible ref)" --constraint-penalty 1000 --out residual_ppo/models/base/figure8.json
python scripts/tune.py --mode velocity --task wrist --cost pose --dr 6 --seeds 3 --only "PID+ModelFF (feasible ref)" --constraint-penalty 1000 --out residual_ppo/models/base/wrist.json
python -B residual_ppo/benchmark.py plan --figure8-base-gains residual_ppo/models/base/figure8.json --wrist-base-gains residual_ppo/models/base/wrist.json
```

`train.py --base-gains PATH` embeds the selected controller parameters, tuning
seed and source-file checksum. Task, cost, velocity interface, cost/constraint
protocols and penalty weight must match. The base must run at 500 Hz for this
runner. `--seeds 0 1 2` when preparing a plan expands to twelve runs. Requested
transitions must be divisible by `envs * rollout-steps`.

## Preflight, outputs and evaluation

`check` executes full nominal zero-residual episodes at all six training speeds
for each job and verifies finite observations/rewards, completion, final-state
parity and exact-cost parity with the public base controller harness. The tests
also replay nonzero actions on identical noisy plants and check every sample,
observation and torque, plus short final intervals and invalid-action failures.

Models, manifests, source snapshots, validation curves and TensorBoard events
stay under `residual_ppo/models/<task>_<cost>_<reward>/`. Progress and console
logs live under `residual_ppo/logs/`. Completed compatible training jobs can be
skipped on rerun. An incomplete run is preserved for inspection; this runner
does not resume optimizer state automatically.

`run` scores each selected policy and its embedded base using
`scripts/evaluate_velocity.py`: sixteen held-out randomized episodes plus four
unmodeled +2 kg payload episodes per controller, at 0.25, 0.5, 0.75 and 1.0 speed.
Reports, physical metrics and checkpoint provenance go to the separate
`residual_ppo/reports/<task>_<cost>_<reward>_seed<N>/` directories. Frozen results
are preserved. To evaluate one run separately:

```bash
python -B residual_ppo/evaluate.py --models-dir residual_ppo/models/wrist_pose_tracking --out-dir residual_ppo/reports/wrist_pose_tracking_seed0
tensorboard --logdir residual_ppo/models
pytest -q tests/test_residual_ppo.py
```

`run_plan.json` pins source hashes. Regenerate it after source changes. One
training seed is a prepared pilot, not an estimate of training variability;
simulation preflight and short PPO smoke checks are not full training results.
The checked-in `reports/preflight.json` and `reports/smoke_checks.json` record
the nominal checks and short pipeline checks, including those wrist failures.

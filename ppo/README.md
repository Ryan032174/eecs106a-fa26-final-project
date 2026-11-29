# PPO trajectory tracking

PPO training and visualization live in this folder. The trainer uses integration's
unchanged shared environment, measured noise, 1.07 kg Hand-E, shaped/exact reward
modes and exact-objective checkpoint selection. Shared implementation stays in
`ur7e_bench/`; the `scripts/` entry points remain compatibility wrappers.

- `train.py`: PPO trainer, validation, and checkpoint saving.
- `precision.py`: opt-in clipped PPO optimizer with smaller actor updates and independent critic fitting.
- `view.py`: deterministic policy trajectory replay.
- `train_wsl.sh` and `view_wsl.sh`: Linux runtime entry points.
- `models/`: existing trained runs and future checkpoints.

Train from the repository root:

```powershell
.venv/Scripts/python.exe -B ppo/train.py --task circle --steps 1500000 --out-dir ppo/models/new_circle_run
```

For the precision optimizer, add `--ppo-profile precision`. This uses actor
learning rate 1e-4 decaying linearly to 3e-5, critic learning rate 3e-4, policy
clip range 0.1, KL target 0.01 and initial log standard deviation -2. Actor KL
stopping leaves the critic fitting for all ten epochs on the current rollout.
No replay buffer, teacher or classical controller is added. The shared reward,
plant, observations, action mapping and validation scoring remain unchanged.
The standard profile retains the previous defaults. Checkpoints record the
profile and both learning rates and load through the existing benchmark loader.

One seed with exactly one million transitions uses:

```powershell
.venv/Scripts/python.exe -B ppo/train.py --ppo-profile precision --task figure8 --cost position --seed 0 --steps 1000000 --envs 4 --rollout-steps 1000 --batch-size 1000 --out-dir ppo/models/precision_figure8_position_1m_seed0
```

The optional `--reward tracking` mode is a separate reward experiment. The default
remains `shaped`. Tracking mode uses the mean shared stream cost `c` during each
decision window:

```text
r = [exp(-c / 0.02^2) + 0.5 exp(-c / 0.003^2)]
    * exp(-0.1 * constraint_violations) * executed_duration / 0.02
```

Failed steps receive -5. Successful 20 ms rewards are in [0, 1.5]. This borrows
the circle reward's broad/fine scales and bounded failure reward, using the
shared stream cost so orientation (for pose), effort and smoothness are retained.
It adds no joint-position/velocity bonus against the potentially infeasible
wrist IK reference. The transformed learning reward does not have the same
episode ordering as the exact cost; selection/scoring remain failure-first and
use exact `ppo_episode_cost`. Frozen result files are not replaced.

The first tracking pilot uses standard PPO settings, figure8/position, seed 0,
one million transitions, and a separate model directory. Optimizer settings are
kept identical to the original run to isolate the reward change. Expansion to
more seeds/tasks requires a clear validation improvement and a wrist/pose audit.

## Wrist/pose comparison of both rewards

`reward_experiments.py` schedules exactly two wrist/pose experiments: `shaped`
then `tracking`, seed 0, one million transitions each. Both use standard PPO,
v1 observations/actions at 50 Hz, four workers, and identical optimizer settings.
The active figure-eight pilot finishes training and evaluation first; only one
trainer runs at a time. No additional seeds or SAC jobs are started.

```powershell
.venv/Scripts/python.exe -B ppo/reward_experiments.py plan
# Run the queue using the working Linux simulator runtime.
wsl -d Ubuntu -- bash /mnt/c/Users/marco/CODE/eecs106a-fa26-final-project/ppo/logs/wrist_reward_comparison/run.sh
.venv/Scripts/python.exe -B ppo/reward_experiments.py status
```

Models and their final/periodic checkpoints are kept separately under
`ppo/models/wrist_pose_shaped_1m_seed0/` and
`ppo/models/wrist_pose_tracking_1m_seed0/`. Queue state, training/evaluation logs
and TensorBoard events are under `ppo/logs/wrist_reward_comparison/`.
`ppo/reports/wrist_reward_comparison/registry.json` and `experiments.csv` track
both figure-eight runs and the two wrist runs, including actual steps, selected
checkpoints, hashes, settings, status and validation scores.

Validation logs include TCP RMSE and orientation RMS in degrees. Each selected
model is evaluated with the unchanged `scripts/evaluate_velocity.py`: 16 held-out
and four OOD episodes, scored against the exact pose objective. Per-speed reports
include failures and constraint counts; failed prefixes do not count as successful
tracking. Results and the reward comparison are saved in this report directory,
without overwriting frozen tables. A reference feasibility audit records which
wrist speeds exceed raw-IK joint velocity limits; neither reward adds raw-joint
tracking bonuses or changes that reference.

View the selected successful circle model:

```powershell
wsl -d Ubuntu -- bash /mnt/c/Users/marco/CODE/eecs106a-fa26-final-project/ppo/view_wsl.sh
```

The viewer defaults to `ppo/models/ppo_pure_circle_1p5m_seed0`.
That is an archived experimental `tracking-v3` run, not a frozen-benchmark result.
`experimental_interface.py` and `experimental_controller.py` preserve its original
observation/action semantics without modifying the shared benchmark interface.
The older `scripts/train_ppo.py`, `scripts/view_ppo.py`, and shell entry points
remain compatibility wrappers. Archived manifests and source snapshots retain
their original paths as experiment provenance; new runs record current paths.

The frozen protocol is in [PPO benchmark protocol](../docs/PPO_BENCHMARK.md).
The earlier experiment is in [the historical reward report](../docs/CURRENT_PPO_REWARDS.md).

## PPO benchmark queue

`benchmark.py` runs figure-eight/position and wrist/pose for seeds 0/1/2,
3000000 transitions each: six sequential PPO runs and 18000000 transitions total.
Four workers with 1000 rollout steps and minibatches of 1000 make the requested
budget exact. Training otherwise uses the frozen PPO v1/shaped configuration,
without a residual base controller or an early-stopping rule.

```powershell
.venv/Scripts/python.exe -B ppo/benchmark.py plan
& ./ppo/schedule_benchmark.ps1
.venv/Scripts/python.exe -B ppo/benchmark.py status
```

Models are saved under `ppo/models/frozen/<task>_<cost>/`, with one checkpoint
and normalization pair per seed. Logs, TensorBoard events, and queue status are
under `ppo/logs/frozen_benchmark/`. The task is `EECS106A-PPO-Frozen-Benchmark`.
It uses the existing AC-power condition and can be controlled in Windows Task
Scheduler. The SAC task is separate and must stay disabled when only PPO is wanted.

After training, all three seeds are scored with `scripts/evaluate_velocity.py --ppo`.
New results and a comparison table go to `ppo/reports/frozen/`. Existing frozen
baseline files are preserved. Source/gains checksums prevent silent protocol
changes; incomplete runs are protected from overwrite and require review.

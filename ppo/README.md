# PPO trajectory tracking

PPO training and visualization live in this folder. The trainer uses integration's
unchanged shared environment, measured noise, 1.07 kg Hand-E, shaped/exact reward
modes and exact-objective checkpoint selection. Shared implementation stays in
`ur7e_bench/`; the `scripts/` entry points remain compatibility wrappers.

- `train.py`: PPO trainer, validation, and checkpoint saving.
- `view.py`: deterministic policy trajectory replay.
- `train_wsl.sh` and `view_wsl.sh`: Linux runtime entry points.
- `models/`: existing trained runs and future checkpoints.

Train from the repository root:

```powershell
.venv/Scripts/python.exe -B ppo/train.py --task circle --steps 1500000 --out-dir ppo/models/new_circle_run
```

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

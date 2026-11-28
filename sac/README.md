# SAC on the integration benchmark

SAC uses integration's existing environment, reward modes, plants, measured sensor
noise, and exact-objective checkpoint selection. The shared benchmark files and
previous results are unchanged. See [the integration audit](reports/INTEGRATION_AUDIT.md)
for the older experiment and its diagnostic scores.

## Architecture and protocol

The actor has two 128-unit Tanh hidden layers and a squashed Gaussian output.
Two 128-unit Tanh Q critics take observations plus actions, with target copies,
a replay buffer and automatic entropy tuning. Weights start fresh; no PPO policy
or classical controller supplies supervised actions.

The environment is the existing `URTrackingEnv`, v1 interface: 90 original
features at 50 Hz and command `qd_ref + 0.5 * action`. Training starts at rest and
runs full references. Noise is the measured 1.5e-5 rad position / 1.5e-4 rad/s
velocity noise, and the supplied Hand-E is scaled to 1.07 kg. The default
`shaped` reward, reward normalization and observation normalization match PPO;
`--reward exact` selects the existing exact reward. Both are selected and scored
using the exact shared `ppo_episode_cost`, including constraint penalty 1000.

SAC defaults: replay capacity 300000, batch size 256, 5000 uniform warmup
transitions, gamma 0.98 for shaped reward (1.0 for exact), tau 0.005, entropy
`auto_0.01`, target entropy -6, and learning rate 3e-4 decreasing to 3e-5.
Four environments and `gradient_steps=-1` give one gradient update per collected
transition. The actual Gaussian log-std head starts at -1.8 after warmup.
These are initial SAC hyperparameters, not a claim of tuned benchmark results.

## Train and save

```powershell
.venv/Scripts/python.exe -B sac/train.py --task figure8 --cost position --steps 1000000
```

The existing Linux runtime is supported:

```powershell
wsl -d Ubuntu -- bash /mnt/c/Users/marco/CODE/eecs106a-fa26-final-project/sac/train_wsl.sh --task figure8 --cost position --steps 1000000
```

Use `--task wrist --cost pose` for the wrist/pose task. `--check-only` runs the
shared reference/servo preflight. Dependencies: `sac/requirements.txt` (the same
Stable-Baselines3 installation as PPO).

Checkpoints are stored under `sac/models/frozen/<task>_<cost>_seed<seed>/`:

- `sac_seed0.zip`: best exact-objective validation checkpoint.
- `sac_seed0_final.zip`: final-update checkpoint.
- Each has matching `_vecnorm.pkl` and `_checkpoint.json` companions and checksums.
- `_manifest.json`, `_validation.csv`, source snapshots and periodic checkpoints
  preserve the run's configuration, budget and provenance.

Logs are under `sac/logs/`, including `tensorboard/`. Existing runs are protected
unless `--overwrite` is explicit. Replay buffers are not saved, so checkpoint
loading supports inference, not exact training continuation. No replacement
benchmark training run was launched during integration.

## Load and score

```python
from sac.controller import load_sac
controller = load_sac(task="figure8", cost="position")
```

Use the same scorer as PPO and the classical controllers:

```bash
python scripts/evaluate_velocity.py --task figure8 --cost position --sac 0 \
  --sac-dir sac/models/frozen --out-dir sac/logs/evaluation_figure8
```

The default gains file supplies the existing classical controllers and penalty;
no retuning is needed to add SAC evaluation. `--ppo` and `--residual` remain
available. Deterministic SAC policies are scored on the same held-out plants,
noise streams, references, failure guards and metric functions.

## Scheduled benchmark queue

`benchmark.py` plans six runs: figure-eight/position and wrist/pose, seeds 0/1/2,
3000000 transitions per seed (the budget in `scripts/reproduce.py`). Total:
18000000 transitions. The queue is sequential, waits for the existing circle
experiment to finish, and requires at least 4 GiB available WSL memory before
starting a training process.

```powershell
.venv/Scripts/python.exe -B sac/benchmark.py plan
& ./sac/schedule_benchmark.ps1
.venv/Scripts/python.exe -B sac/benchmark.py status
```

Windows Task Scheduler runs the hidden WSL queue and starts it again at logon.
`plan.json` and `status.json` are in `sac/logs/frozen_benchmark/`, with one log per
training run. Completed runs are reused only if their budget, task, seed, and
source hashes match the plan. An interrupted individual run is protected from
overwrite and marked `needs_attention`; replay-buffer resume is not supported.

After all six runs complete, the queue scores all seeds through the shared
evaluator and writes raw CSVs, plots, and `COMPARISON.md` under
`sac/reports/frozen/`. The comparison preserves the existing README headline
values and adds SAC with the same mean-over-plants, median-over-seeds aggregation
and failure rule. Source and gains hashes are checked before each run and before
scoring. The original frozen result files are not overwritten.

## Earlier experimental models

`sac/models/circle_seed0` contains the earlier `tracking-v3` experiment. It used
placeholder noise, a 1.0 kg gripper, direct velocity actions, different features,
random-phase fragments, and RMSE selection. Its recorded HEAD does not include
the Nov 24 integration merge. It is not a frozen-benchmark training run.

The benchmark loader rejects these models unless diagnostic use is explicit.
Replaying one is still supported and labelled experimental:

```powershell
wsl -d Ubuntu -- bash /mnt/c/Users/marco/CODE/eecs106a-fa26-final-project/sac/view_wsl.sh --models-dir sac/models --experimental
```

The audit pins and scores step 400000 through `scripts/evaluate_velocity.py` with
`--sac-experimental`; those results are kept out of the frozen tables. Fresh
training on the shared protocol is required for a comparable SAC benchmark.

SAC implementation reference: [Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html).

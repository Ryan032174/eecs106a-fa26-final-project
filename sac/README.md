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
`--reward tracking` retains integration's joint/TCP/velocity reward used for the benchmark results
(checkpoints in `sac/models/tracking` and `sac/models/tracking_wrist`);
`--reward tracking_shared_cost` selects the separate 20 mm / 3 mm shared-cost
option without raw joint/velocity bonuses. `--reward exact` selects the existing
exact reward. All modes are selected and scored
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
wsl -d Ubuntu -- bash /mnt/c/<path-to>/eecs106a-fa26-final-project/sac/train_wsl.sh --task figure8 --cost position --steps 1000000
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
loading supports inference, not exact training continuation. The benchmark runs
(tracking reward, Nov 30) were trained after integration with `sac/train.py --reward tracking`.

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

## Earlier experimental models

`sac/models/circle_seed0` contains the earlier `tracking-v3` experiment. It used
placeholder noise, a 1.0 kg gripper, direct velocity actions, different features,
random-phase fragments, and RMSE selection. Its recorded HEAD does not include
the Nov 24 integration merge. It is not a frozen-benchmark training run.

The benchmark loader rejects these models unless diagnostic use is explicit.
Replaying one is still supported and labelled experimental:

```powershell
wsl -d Ubuntu -- bash /mnt/c/<path-to>/eecs106a-fa26-final-project/sac/view_wsl.sh --models-dir sac/models --experimental
```

The audit pins and scores step 400000 through `scripts/evaluate_velocity.py` with
`--sac-experimental`; those results are kept out of the frozen tables. The comparable
SAC results in the README come from fresh tracking-reward runs on the shared protocol (Nov 30).

SAC implementation reference: [Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html).

## Sequential benchmark queue and machine budget

`benchmark.py` plans figure-eight/position and wrist/pose for seeds 0/1/2,
3,000,000 transitions each, matching the existing `PPO_STEPS` budget in
`scripts/reproduce.py`. This is **6 sequential runs, 18 million transitions**,
using the unchanged default shaped reward. At **5 hours per million**, budget
about **90 hours**; at 7 hours per million, about **126 hours**, plus evaluation.
These are estimates, not a throughput guarantee. A 1M single-seed pilot is a
separate experiment and does not satisfy this full benchmark budget.

Create the plan **on the intended training machine**. The plan records its host
name and estimated runtime; the scheduler and runner reject another machine
or a legacy plan without a host assignment. Windows and WSL host names are
compared case-insensitively without the DNS suffix or underscores (for example,
Windows `Marcos_GV` and WSL `MarcosGV` identify the same host). Review an existing plan
before recreating it; completed models are protected from overwrite.

```powershell
python -B sac/benchmark.py plan
python -B sac/benchmark.py status
# Explicitly register/start on the machine where the plan was created:
& ./sac/schedule_benchmark.ps1
```

The Windows task is `EECS106A-SAC-Frozen-Benchmark`, using local WSL Ubuntu.
It is not a remote cluster or a lab workstation submission. `run_benchmark.sh`
uses `SAC_PYTHON`, then the legacy `PPO_PYTHON` override, then
`$HOME/.venvs/eecs106a-fa26-final-project/bin/python`. On a Linux training
machine, create the plan there with that environment's Python and run
`SAC_PYTHON=/path/to/python bash sac/run_benchmark.sh` directly.

The queue needs at least 4 GiB available WSL memory before starting a run.
Logs/plan/status go under `sac/logs/frozen_benchmark/`; checkpoints and paired
normalization under `sac/models/frozen/<task>_<cost>_seed<seed>/`; and new reports
under `sac/reports/frozen/`. Source/gain hashes, an exclusive queue lock and
exact-budget completion checks prevent silent changes or duplicate runs.
After all six runs, `scripts/evaluate_velocity.py` scores the same held-out/OOD
plants, costs and constraints as PPO. Existing frozen result files are preserved.
Merging these scripts does not create a task or launch training.

## Faster SAC training

Choose a labelled SAC training profile; all use the existing environment,
network architecture, action interface, rewards and exact-objective validation.

| Profile | Default environments | Collection steps per environment | Gradient updates per transition | Default model root |
|---|---:|---:|---:|---|
| `standard` | 4 | 1 | 1 | `sac/models/frozen` |
| `batched` | 1 | 4 | 1 | `sac/models/batched` |
| `fast` | 1 | 4 | 0.25 | `sac/models/fast` |

`batched` groups collection/update calls without reducing the number of gradient
updates. It is a timing comparison; batching alone may be slower on a CPU.
`fast` reduces the
update budget to one quarter: approximately 248,750 updates after 5,000 warmup
transitions in a 1M run, compared with 995,000 for standard SAC. This can change
learning quality; compare the unchanged validation objective and held-out
evaluation before choosing it for the final benchmark. It remains standalone SAC.
The original profile is the default and retains the existing hyperparameters.

```bash
python -B sac/train.py --sac-profile fast --envs 1 --steps 1000000 \
  --task figure8 --cost position --reward shaped
python -B sac/benchmark_speed.py --profiles standard batched fast
```

Timing uses the real shared simulator with live replay/gradient updates after
warmup; it saves no benchmark model and does not establish tracking accuracy.
It writes `sac/reports/throughput/benchmark.json`. Actual speed depends on the
host and background load; full-run validation and checkpoint I/O add overhead.

Measured on this laptop's CPU with other training active, using 512 warmup
transitions and a 2,048-transition timing window:

| Configuration | Transitions/s | Gradient updates in window | Relative throughput |
|---|---:|---:|---:|
| Standard, 1 environment | 37.8 | 2,048 | 1.00x |
| Fast, 1 environment | 77.0 | 512 | 2.04x |
| Fast, 2 subprocess environments | 41.1 | 512 | 1.09x |

The one-environment fast run spent 6.04 seconds in optimization versus 24.42
seconds for standard SAC. These are short-window timings, not completed 1M
runs or accuracy results. Extra subprocesses were slower on this host, so one
environment is the faster profile's default. Details and source hashes are in
`sac/reports/throughput/`.

`--train-freq`, `--gradient-steps`, `--torch-threads`, `--vec-env` and `--device`
allow explicit tuning. For multiple environments, fast's default gradient count
scales with the environment count so its update ratio remains 0.25. The step
budget must divide exactly by `envs * train_freq` to prevent collection overshoot.
CUDA is optional and requires a CUDA-capable PyTorch runtime; CPU is the default.
Profile, configured/actual update counts, execution settings and source hashes
are saved in each run. Fast/batched logs have separate directories under
`sac/logs/<profile>/`, so their TensorBoard/CSV histories do not overwrite baseline.

`sac/reward_experiments.py plan` plans the two tasks with shaped/shared-cost
tracking rewards under the same fast profile (1M, seed 0 each). This is a
separate ablation under `sac/{models,logs,reports}/reward_comparison_fast_1m_seed0`.
The full frozen six-run queue retains the original standard profile. Changing
an existing run's profile is not supported: checkpoints omit the replay buffer.
The stop-after-current helper and read-only diagnostic/analysis scripts preserve
existing runs and evaluate them through the shared scorer.

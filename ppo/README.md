# PPO trajectory tracking

PPO training and visualization live in this folder. The trainer uses integration's
unchanged shared environment, measured noise, 1.07 kg Hand-E, shaped/exact/tracking reward
modes (`--reward tracking` for the headline results) and exact-objective checkpoint selection. Shared implementation stays in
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
wsl -d Ubuntu -- bash /mnt/c/<path-to>/eecs106a-fa26-final-project/ppo/view_wsl.sh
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

## Sequential benchmark queue

`benchmark.py` plans figure-eight/position and wrist/pose for seeds 0/1/2,
3,000,000 transitions each: six sequential runs and 18,000,000 transitions.
It uses the existing v1 interface, default shaped reward and exact-objective
checkpoint selection. Four environments with 1,000 rollout steps make the
transition budget exact. Creating a plan does not start training.

```powershell
python -B ppo/benchmark.py plan
python -B ppo/benchmark.py status
# Explicitly register and start the queue on this Windows/WSL machine:
& ./ppo/schedule_benchmark.ps1
```

The Windows task is `EECS106A-PPO-Frozen-Benchmark`. Its logs and pinned plan
are under `ppo/logs/frozen_benchmark/`, models under
`ppo/models/frozen/<task>_<cost>/`, and new evaluation reports under
`ppo/reports/frozen/`. Source/gain checksums, an exclusive queue lock, exact
completion checks and overwrite protection guard each run. Policies and
normalization files stay in the ignored model directory. The original result
tables are preserved; evaluation uses `scripts/evaluate_velocity.py` and the
existing mean-over-plants, median-over-three-seeds failure rule.

The queue uses `PPO_PYTHON` or `$HOME/.venvs/eecs106a-fa26-final-project/bin/python`
in WSL Ubuntu. Scheduling runs on the machine executing the PowerShell script;
there is no remote training service. Registering a task is an explicit action,
independent of installing or merging these scripts.

## Additional reward studies and diagnostics

Integration's existing `--reward tracking` retains its original joint/TCP/velocity
bonuses. The local shared-cost study uses the distinct `--reward tracking_shared_cost`
mode: 20 mm and 3 mm exponential bonuses on the shared stream cost, without raw
joint/velocity bonuses. The default remains `shaped`, and selection/scoring use
the exact shared objective for every mode. Historical local study artifacts
called the shared-cost variant `tracking`; their source snapshots and
`shared-cost-multiscale-v1` profile distinguish them from integration's results.

`train_reward_variant.py --reward tracking_1mm_bonus` adds a separately balanced
1 mm bonus, with 0.75/0.5/0.25 broad/mid/fine weights and bounded effort/smoothness
regularization. It reuses standard PPO updates and the original simulator;
`reward_catalog.py` records all three study definitions and signal checks.
`figure8_reward_study.py` records the single-seed 1M pilot and scores selected
checkpoints through `score_reward_variant.py` / `scripts/evaluate_velocity.py`.
Study results remain separate from the frozen tables, with failures, constraints,
normalization pairs and selected/final checkpoints retained.

`--ppo-profile precision` is an additional PPO-only optimizer option with a
smaller actor learning rate and an independent critic update. Standard PPO
remains the default. Its reward, observations, action mapping, failure guards
and exact checkpoint selection are unchanged; the profile is recorded for
comparison. These scripts do not launch a training queue on import or merge.

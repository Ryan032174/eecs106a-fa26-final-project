# Residual SAC: benchmark-shaped and tracking rewards

Residual SAC learns a bounded velocity correction to the same tuned controller
used by residual PPO. It reuses `residual_ppo.env.ResidualTrackingEnv` and
`ResidualPolicyController`; the simulator, reference generation, observations,
command limiter and failure guards are shared. There is no SAC-specific plant.

Two primary versions are prepared:

| CLI reward | Learning signal | Shared evaluation/selection |
|---|---|---|
| `benchmark` or `shaped` | The existing benchmark-shaped proxy used by residual PPO and ordinary shaped SAC | Exact `ppo_episode_cost`, failures first |
| `tracking` | Residual PPO's `residual-shared-cost-mm-v1`: logarithmic millimetre-sensitive shared cost plus residual/change regularization | The same exact cost and failure rule |

`benchmark` aliases `shaped`; it does **not** mean the learning return is the exact
benchmark cost. Tracking includes orientation on pose tasks and avoids bonuses
for the near-singular raw joint reference. Learning returns across reward modes
are not comparable. Both versions have identical observations, actions, base
gains, discount, normalization, validation bank and shared evaluation objective.

## Comparable configuration

| Property | Residual SAC |
|---|---|
| Main tasks | `figure8` / position; `wrist` / pose, the near-singularity stress task |
| Physics / command stream | 1 kHz / 500 Hz, the shared `UREnv` |
| Learned actor | 50 Hz; 90-dimensional normalized v1 observation; 0.2 s preview |
| Residual authority | +/-0.05 rad/s per joint; held for 20 ms |
| Base | `PID+ModelFF (feasible ref)`, 500 Hz; current-protocol tuned gains |
| Gains selection | Same helper as residual PPO: training seed modulo tuning runs; exact parameters/hash embedded |
| Limiter / guards | Same final servo limiter, tracking-error and stream-cost guards as residual PPO |
| Networks | SAC actor and twin critics, 128 x 128 Tanh, matching ordinary SAC |
| Actor initialization | Deterministic mean correction zero; initial validation reproduces the base |
| Exploration | SAC entropy tuning; 5,000 uniform warmup transitions within the same bounded residual action space |
| Optimizer | Ordinary SAC defaults: batch 256, replay 300,000, gamma 0.98, tau 0.005, LR 3e-4 -> 3e-5 |
| Update budget | `standard`: one gradient update per collected transition after warmup; 995,000 updates for 1M steps |
| Default run | 1M transitions, one CPU environment, one PyTorch thread, seed 0 |
| Validation | Same six conditions, seed 20000; noise seeds 30000 onward; every 100k transitions |
| Best checkpoint | Fewest validation failures, then lowest exact shared objective |

Plain PPO/SAC use a different action authority and reference information:
`qd_ref + 0.5 * actor_action` at 50 Hz. Residual methods add their smaller correction
to a model-based controller at 500 Hz and observe its feasible reference. These
differences must remain visible in comparisons. Residual PPO's actor has a
different architecture/optimizer; residual SAC retains ordinary SAC's architecture.

The optional `fast` SAC profile reduces update counts and is an ablation. The
prepared comparison plan always uses `standard`. GPU execution is optional via
`--device cuda` with a CUDA-capable PyTorch installation; GPU speed is unmeasured.

## Preflight and train

Use the same Python environment as PPO/SAC (`requirements-ppo.txt`). On this
machine, use WSL because native Windows MuJoCo loading is blocked:

```powershell
wsl -d Ubuntu -- /home/marco/.venvs/eecs106a-fa26-final-project/bin/python -m residual_sac.train --task figure8 --reward benchmark --check-only
```

In a working Linux/WSL shell, from the repository root:

```bash
python -m residual_sac.train --task figure8 --reward benchmark --steps 1000000
python -m residual_sac.train --task figure8 --reward tracking --steps 1000000
python -m residual_sac.train --task wrist --reward benchmark --steps 1000000
python -m residual_sac.train --task wrist --reward tracking --steps 1000000
```

`--check-only` runs complete zero-correction episodes at every training speed and
checks final joint states and exact cost against the embedded base in `UREnv.run`.
Base gains must match task, cost, velocity mode and current cost/constraint
protocols. Both rewards retain the same constraint penalty of 1000.

Models go to `residual_sac/models/<shaped|tracking>/<task>_<cost>_seed<N>/`;
logs go to separate reward roots in `residual_sac/logs/`. `--models-dir` and
`--logs-dir` choose parent roots; the runner appends the reward. Existing runs are
protected unless `--overwrite` is explicitly supplied. Step budgets must divide
the collection block exactly; the runner also checks actual completion.

Selected/final policies each have matching `_vecnorm.pkl` and `_checkpoint.json`
companions. Manifests record transitions, failures, simulated time, wall time,
validation, update counts, source hashes, selected gains and reward parameters.
Source snapshots are saved with each run. Replay buffers are not saved; this
runner starts fresh runs and does not claim exact checkpoint resumption.

## Evaluate through the integration benchmark

The evaluator restores the recorded base and selected policy, then runs 20
episodes for each: four held-out plant draws from RNG seed 9999 at speeds
0.25/0.5/0.75/1.0, plus a default plant with +2 kg payload at those speeds. Noise
seed equals plant index, matching the frozen benchmark convention. The exact
same plants, references, noise, costs and guards are applied to the policy and
its base. Any failed episode makes that group's headline RMSE `FAIL`/null.

```bash
python -m residual_sac.evaluate --models-dir residual_sac/models/shaped \
  --task figure8 --out-dir residual_sac/reports/figure8_position_shaped_seed0 \
  --benchmark-root results/_tmp_rl_benchmark_integration
```

`--benchmark-root` imports the actual simulator/controller/metric code from that
checkout in a fresh process. The comparison summary used integration commit
`db1c4a7525774cb225ba3e254cd31735775568cb`; prepare that detached worktree as
described in [the RL summary](../results/rl_summary/README.md#reproduce-and-inspect).
Omitting the option uses this checkout's shared harness. Every report records
the evaluator commit and core source hashes. It preserves the frozen tables.

To add all four completed **1M seed-0** residual SAC cases to the existing model
comparison, use a new output directory:

```bash
python -m rl_results.benchmark --benchmark-root results/_tmp_rl_benchmark_integration \
  --residual-sac-models residual_sac/models --out-dir results/rl_summary_with_residual_sac
python -m rl_results.report --results results/rl_summary_with_residual_sac
```

This adds 80 episodes to the original 640-episode comparison, labels residual
SAC separately, and plots its paired base ablation. It requires the original
local residual PPO pairs as well, as documented in the summary. The three-model
demo remains PPO/SAC/residual PPO.
Progress/replay caches are bound to checkpoint and benchmark hashes so a new
policy cannot silently reuse another policy's measured results. Custom embedded
base gains receive a separate paired baseline when they differ from the frozen gains.

## Prepare a sequential matrix

```bash
python -m residual_sac.benchmark plan --seeds 0 --steps 1000000 \
  --benchmark-root results/_tmp_rl_benchmark_integration
python -m residual_sac.benchmark run --dry-run
python -m residual_sac.benchmark check
python -m residual_sac.benchmark run
```

Seed 0 prepares four sequential runs, totaling 4M transitions. `--seeds 0 1 2`
prepares twelve runs, totaling 12M. Planning and dry runs do not start training.
The plan pins training/evaluation sources, gains and optimizer settings; changes
stop execution until the plan is regenerated. Completed runs are reused only
when their configuration, sources and exact budget match.

Full residual SAC performance experiments remain **to do**. Short gradient and
checkpoint smoke checks establish correctness, not tracking quality after 1M
steps. Keep those results separate from the published trained-model benchmark.

[Verification evidence](reports/verification.json): 60 distinct regression/helper
tests passed, all four configurations passed 24 complete training-speed
preflight episodes, and four 64-step CLI smoke runs completed real SAC updates.
The paired evaluator completed 80 episodes on the pinned integration harness;
its 40 baseline episodes exactly reproduce the corresponding published benchmark
measurements. Smoke checkpoints and raw logs remain local.

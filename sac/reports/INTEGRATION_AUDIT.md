# SAC integration and training provenance

Audited November 27, 2026, on branch `RL-models`. The PR target is `integration`,
not `main`. Integration base: `bfc65e7`; the November 24 RL merge is `6ea42a5`.

The existing SAC experiment is **not a frozen-benchmark training run**. It can
be scored diagnostically by the shared evaluator, but its numbers must not be
inserted into the frozen November 26 result tables. A new training run using
the integrated trainer is required for that comparison.

## Existing experiment

The saved training HEAD is `43a42ce71cd3289414454f42552414adb1bbf6a6`, with source
hashes and a working-tree source snapshot saved beside the checkpoint. Training
started November 26 at 23:13:28 UTC, or 15:13:28 Pacific. Although that date is
after November 24, the saved HEAD does **not** contain merge `6ea42a5` in its
ancestry. It does not contain the measured-noise and 1.07 kg integration setup.

| Property | Existing experimental SAC | Integrated benchmark SAC |
|---|---|---|
| Task and cost | Circle, position | Figure-eight/position by default; circle and wrist/pose also supported |
| Requested budget | 1,000,000 transitions, seed 0, four environments | Explicit CLI budget; no replacement long run started by this integration |
| Evaluated checkpoint | 400,000 transitions | No trained benchmark checkpoint claimed |
| Joint-position noise std | 1e-4 rad | Measured 1.5e-5 rad, inherited from integration |
| Joint-velocity noise std | 1e-3 rad/s | 1.5e-4 rad/s, inherited from integration |
| Hand-E model | Supplied geometry, scaled to 1.0 kg | Same supplied geometry, scaled to 1.07 kg |
| Training reward | Positive exponential `tracking-v3` kernels | Existing shared `shaped` reward by default, or existing `exact` reward |
| Action mapping | Full velocity = 1.0 times policy action | Existing PPO interface: reference velocity + 0.5 times action |
| Features | Fixed physical scales, different velocity/preview features | Original v1 90 features and VecNormalize statistics |
| Reset distribution | 80% random phases, perturbations, up to 128 decisions | Full references from rest, unchanged shared environment |
| Checkpoint selection | Fewest failures, then position MSE | Fewest failures, then exact `ppo_episode_cost` |

The original run was incomplete when this audit began. At 400,000 transitions,
its validation CSV recorded 6,295.36 s elapsed wall time, about 1 h 45 min. This
is a checkpoint timestamp, not a completion time for one million steps. Later
progress includes an overnight host pause, so total elapsed wall time should not
be interpreted as uninterrupted compute time.

The original validation at that checkpoint was 3.508 mm mean TCP RMSE over six
conditions, with no failed episodes and three acceleration-constraint violations.
It was selected by the old RMSE rule, not the frozen exact-objective rule.

## Integration changes

`ur7e_bench/rl_env.py`, `env.py`, `policy_interface.py`, `model.py`, `metrics.py`,
`constraints.py`, `randomization.py`, `references.py`, and
`controllers/learned.py` match `integration`. The model assets and existing result
files also remain unchanged relative to integration.

The SAC trainer and loader are in `sac/`. The trainer directly uses the shared
environment and PPO validation/checkpoint helpers. Both observation and reward
normalization follow integration's settings. SAC retains its 128 by 128 Tanh
actor and twin critics, replay buffer, target critics, and automatic entropy
tuning; the algorithm-specific optimizer does not alter the physical protocol.

The PPO folder organization is retained with compatibility entry points under
`scripts/`. Earlier direct-action policies use `ppo/experimental_interface.py`
and `experimental_controller.py`. The historical reward module is not imported
by the benchmark environment. This branch therefore includes the prior PPO
organization as well as SAC; it is not an add-files-only SAC patch.

The only evaluator behavior added is SAC loading, provenance metadata, an
explicit diagnostic opt-in, and an optional output directory. Existing plant
sampling, references, cost equations, safety guards, held-out seeds, and summary
calculations are reused. Experimental policies receive the controller label
`SAC experimental`; the normal SAC loader rejects them.

## Shared evaluator results

The 400,000-step checkpoint was copied from its immutable periodic archive into
`sac/models/audit_step400000/circle_seed0/`, and its policy/statistics checksums
were verified. Evaluation used `scripts/evaluate_velocity.py` on the integrated
code, with the measured noise, 1.07 kg nominal gripper, held-out seed 9999,
speeds 0.25/0.5/0.75/1.0, and constraint penalty 1000.

This circle experiment has no associated frozen classical gains table. The
provided gains descriptor deliberately contains no classical controllers: it
requests SAC-only scoring, without retuning or changing any baseline.

| Scenario | Episodes | Mean TCP RMSE | Worst TCP peak | Failures | Speed violations | Acceleration violations | Mean exact objective |
|---|---:|---:|---:|---:|---:|---:|---:|
| Held-out randomized plants | 16 | 3.455 mm | 12.290 mm | 0 | 0 | 46 | 2875.350 |
| Unmodeled +2 kg payload | 4 | 3.685 mm | 13.245 mm | 0 | 0 | 15 | 3750.352 |

Each violation carries the shared penalty, so millimetre RMSE alone hides a
substantial cost. These numbers measure transfer of an experimental policy into
the frozen evaluator. They do not establish performance after training on the
frozen environment, and no superiority over the frozen PPO/classical results
is claimed.

Artifacts: [episode rows](experimental_step400000/metrics_velocity_circle_sac_experimental_step400000.csv),
[summary](experimental_step400000/summary.csv),
[evaluator metadata](experimental_step400000/evaluation_velocity_circle_sac_experimental_step400000.json),
[provenance audit](experimental_step400000/audit.json), and
[plot](experimental_step400000/rmse_vs_speed_velocity_circle_sac_experimental_step400000.png).
Model archives remain local under `sac/models/`, as required by repository policy.

Reproduce this diagnostic with the same checkpoint files available locally:

```bash
python scripts/evaluate_velocity.py --task circle --cost position \
  --gains sac/reports/experimental_step400000/tuned_gains_velocity_dr_circle_sac_experimental_step400000.json \
  --sac 0 --sac-dir sac/models/audit_step400000 --sac-experimental \
  --out-dir sac/logs/evaluation_step400000
```

## Tests and remaining benchmark work

The SAC-focused integration tests passed: `61 passed in 33.52s`. They include
actual SAC updates in the shared simulator, normalized inference parity,
checkpoint integrity, task/cost/reward settings, and rejection of experimental
checkpoints by the frozen loader.

The complete branch test result is:

```text
$ python -m pytest -q
152 passed in 183.99s (0:03:03)
```

Tests ran in the existing WSL environment because Windows Application Control
blocked a bundled MuJoCo DLL during collection. The [captured console output](pytest.txt)
is retained with this audit.

For a benchmark SAC result, train fresh checkpoints with the shared trainer on
the agreed task/cost, budgets, and training seeds, then evaluate with `--sac`
without `--sac-experimental`. Keep the current experimental run separate. The
integration itself does not modify or regenerate the already frozen tables.

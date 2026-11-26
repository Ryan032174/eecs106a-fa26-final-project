# SAC trajectory tracking

Standalone Soft Actor-Critic using the successful PPO tracking task, without
transferring PPO weights. The existing PPO code and checkpoints remain available.

The actor receives the same 90 physically scaled features, ten-step preview,
previous action, and noisy joint measurements. Its six outputs supply the complete
joint velocity command at 50 Hz. Circle actions scale to +/-1 rad/s. The same
`tracking-v3` reward, randomized plants, random-phase resets, 128-decision
fragments, and full-trajectory validation bank are reused.

## Architecture

```text
90 observations -> 128 Tanh -> 128 Tanh -> mean and log std (6 each)
                -> sampled Gaussian -> tanh -> 6 velocity actions

90 observations + 6 actions -> 128 Tanh -> 128 Tanh -> Q1
90 observations + 6 actions -> 128 Tanh -> 128 Tanh -> Q2
```

The hidden widths and activations match PPO. SAC replaces PPO's state-value
critic with two action-value critics and target copies. It uses replay and a
learned entropy coefficient, rather than PPO rollout buffers and clipped ratios.
The direct-interface compatibility identifier remains `pure_ppo` in saved
metadata; the actual model and recorded algorithm are SAC.

Defaults: replay capacity 300000 transitions, minibatch 256, warmup 5000 uniform
random transitions, gamma 0.98, target update tau 0.005, entropy `auto_0.01`,
target entropy -6, and learning rate decreasing from 3e-4 to 3e-5. After warmup,
`gradient_steps=-1` gives one gradient update per collected transition. Four
parallel environments are the default. The actual Gaussian log-std head starts
at -1.8; this does not apply during the uniform warmup.

SAC uses the raw bounded tracking reward without running reward normalization.
This keeps its Q targets and entropy coefficient in a fixed reward scale. The
physical reward equation is unchanged; PPO's reward normalization is not copied.
These are initial SAC settings, not a claim of tuned tracking performance.

## Train

Dependencies are already provided by Stable-Baselines3:

```powershell
uv pip install --python .venv/Scripts/python.exe -r sac/requirements.txt
.venv/Scripts/python.exe -B sac/train.py --steps 1500000
```

Or use the existing Linux runtime:

```powershell
wsl -d Ubuntu -- bash /mnt/c/Users/marco/CODE/eecs106a-fa26-final-project/sac/train_wsl.sh --steps 1500000
```

Training starts fresh; no PPO or classical controller supplies actions. The
1.5 million-step budget is a CLI default, not an automatically launched run.

## Saved models and logs

Default checkpoints are under **`sac/models/circle_seed0/`**:

- `sac_seed0.zip`: best full-trajectory validation policy.
- `sac_seed0_final.zip`: final policy.
- Each policy has matching `_vecnorm.pkl` and `_checkpoint.json` files with checksums.
- `_checkpoints/`: periodic checkpoints.
- `_manifest.json` and `_validation.csv`: status, transition budget, and validation results.
- `_source.json` and `_source_assets/`: source and physical model snapshots.

Use `--models-dir` for a different model root. Existing runs are protected from
accidental overwrite. Replay buffers are not saved: these checkpoints support
inference and inspection, not exact training continuation.

TensorBoard and training CSV logs are under `sac/logs/`:

```powershell
.venv/Scripts/python.exe -m tensorboard.main --logdir sac/logs/tensorboard --port 6009
```

## Load and evaluate

```python
from sac.controller import load_sac
from ur7e_bench.env import UREnv
from ur7e_bench.references import circle
from ur7e_bench.metrics import tracking_metrics

controller = load_sac()  # selected circle/seed0 policy under sac/models
rollout = UREnv(mode="velocity").run(controller, circle(speed=1.0))
print(tracking_metrics(rollout))
```

Selection minimizes validation failures first, then mean squared TCP RMSE.
Evaluate on independent plants with deterministic actions before comparing with
PPO. Actor loss, Q loss, entropy, and episode return are not physical tracking
error. Soft constraint rewards do not guarantee constraint satisfaction.

The implementation uses [Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html).

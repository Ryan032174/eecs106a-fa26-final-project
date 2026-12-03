# Published trained policies

This folder contains the selected local PPO, SAC and residual PPO checkpoints
explicitly requested for sharing in Git. `catalog.json` records each task, cost,
reward, training status, selected step, recorded training budget and SHA-256.
All available models here use training seed 0.

| Algorithm | Task | Reward | Selected step | Run status |
|---|---|---|---:|---|
| PPO | circle/position | experimental tracking-v3 | 1,200,000 | complete at 1.5M |
| PPO | figure8/position | shaped | 1,000,000 | interrupted at 1.428M of 3M |
| PPO | figure8/position | tracking | 700,000 | complete at 1M |
| PPO | figure8/position | tracking_1mm_bonus | 1,000,000 | complete at 1M |
| PPO | wrist/pose | shaped | 300,000 | complete at 1M |
| PPO | wrist/pose | tracking | 800,000 | complete at 1M |
| SAC | circle/position | experimental tracking-v3 | 700,000 | complete at 1M |
| SAC | figure8/position | shaped | 400,000 | complete at 1M |
| Residual PPO | figure8/position | shaped | 200,000 | snapshot of active 1M run |

No trained SAC wrist policy or other new residual PPO task/reward checkpoints
were available locally at publication. Queued jobs are not represented as
completed models. The historical circle experiments use a different control
and reward profile from the integration benchmark; do not combine their scores
with current benchmark results.

Each model directory includes its policy (`.zip`), matching VecNormalize
statistics (`_vecnorm.pkl`), checkpoint metadata (`_checkpoint.json`) and run
manifest. Keep the policy and statistics together. Selection can choose a step
earlier than the final training step. Only the selected policy is published;
optimizer-resume snapshots, replay buffers, duplicate final policies, videos,
TensorBoard logs and per-validation checkpoint archives are excluded.

For current PPO and residual PPO policies, pass the model directory to
`ur7e_bench.controllers.learned.load_ppo(seed=0, results_dir=...)`, with the
expected task/cost. The existing viewer can replay these models:

```bash
python ppo/view.py --results-dir trained_models/residual_ppo/figure8_position_shaped
python ppo/view.py --results-dir trained_models/ppo/wrist_pose_tracking
```

SAC's loader expects a parent directory containing its task/seed subdirectory.
For figure8, use `sac.controller.load_sac(models_dir="trained_models/sac/figure8_position_shaped",
seed=0, task="figure8", cost="position")`. The experimental circle SAC requires
`models_dir="trained_models/sac/circle_position_experimental"`, `task="circle"`
and `allow_experimental=True`. The experimental circle PPO uses
`ppo.experimental_controller.load_ppo`; the PPO viewer selects this adapter
from checkpoint metadata automatically.

Checkpoint archives are allowed only under this folder when their names,
sizes and checksums match the catalog. The ordinary forbidden-file and maximum
file-size checks remain enabled elsewhere. Update the catalog when publishing
a replacement. The active residual training output remains separate from this
immutable publication snapshot.


## Experiment documents

Each published checkpoint has its own README beside its policy files. These documents describe the saved snapshot, not automatically updated live training.

| Algorithm | Task | Reward | Run status at publication | Setup |
|---|---|---|---|---|
| PPO | circle/position | tracking-v3 | complete | [Experiment setup](ppo/circle_position_experimental/README.md) |
| PPO | figure8/position | shaped | interrupted | [Experiment setup](ppo/figure8_position_shaped/README.md) |
| PPO | figure8/position | tracking | complete | [Experiment setup](ppo/figure8_position_tracking/README.md) |
| PPO | figure8/position | tracking_1mm_bonus | complete | [Experiment setup](ppo/figure8_position_tracking_1mm_bonus/README.md) |
| PPO | wrist/pose | shaped | complete | [Experiment setup](ppo/wrist_pose_shaped/README.md) |
| PPO | wrist/pose | tracking | complete | [Experiment setup](ppo/wrist_pose_tracking/README.md) |
| SAC | circle/position | tracking-v3 | complete | [Experiment setup](sac/circle_position_experimental/circle_seed0/README.md) |
| SAC | figure8/position | shaped | complete | [Experiment setup](sac/figure8_position_shaped/figure8_position_seed0/README.md) |
| Residual PPO | figure8/position | shaped | in_progress_snapshot | [Experiment setup](residual_ppo/figure8_position_shaped/README.md) |

## Additional residual experiments observed December 3, 2026

The published residual figure8/shaped policy remains the earlier 200k snapshot; its local run has now completed 1M transitions. These other local runs have separate setup documents but no published model bundle yet.

| Algorithm | Task | Reward | Observed status | Setup |
|---|---|---|---|---|
| Residual PPO | figure8/position | tracking | complete | [Experiment setup](../docs/experiments/residual_ppo_figure8_position_tracking.md) |
| Residual PPO | wrist/pose | shaped | complete | [Experiment setup](../docs/experiments/residual_ppo_wrist_pose_shaped.md) |
| Residual PPO | wrist/pose | tracking | running | [Experiment setup](../docs/experiments/residual_ppo_wrist_pose_tracking.md) |

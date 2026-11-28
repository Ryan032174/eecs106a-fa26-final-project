# PPO trajectory tracking

PPO training and visualization now live in this folder. Shared robot physics,
tracking rewards, and controller adapters remain in `ur7e_bench/` so SAC uses the
same task implementation.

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
The older `scripts/train_ppo.py`, `scripts/view_ppo.py`, and shell entry points
remain compatibility wrappers. Archived manifests and source snapshots retain
their original paths as experiment provenance; new runs record current paths.

Reward details are in [the reward report](../docs/CURRENT_PPO_REWARDS.md).

#!/usr/bin/env bash
# Run the same benchmark in the isolated Linux environment when Windows blocks native DLLs.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
ppo_python="${PPO_PYTHON:-$HOME/.venvs/eecs106a-fa26-final-project/bin/python}"
if [ ! -x "$ppo_python" ]; then
  printf 'Missing PPO environment: %s\nInstall requirements-ppo.txt in a Linux virtual environment.\n' "$ppo_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$ppo_python" -B scripts/train_ppo.py "$@"

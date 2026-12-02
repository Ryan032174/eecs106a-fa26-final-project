#!/usr/bin/env bash
# Use the repository's existing Linux PPO runtime when Windows blocks MuJoCo.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
residual_python="${PPO_PYTHON:-$HOME/.venvs/eecs106a-fa26-final-project/bin/python}"
if [ ! -x "$residual_python" ]; then
  printf 'Missing Python runtime: %s\nInstall requirements-ppo.txt first.\n' "$residual_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$residual_python" -B residual_ppo/train.py "$@"

#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "${SAC_PYTHON:-${PPO_PYTHON:-$HOME/.venvs/eecs106a-fa26-final-project/bin/python}}" -B sac/train.py "$@"

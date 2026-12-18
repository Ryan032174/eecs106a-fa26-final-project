#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "${PPO_PYTHON:-$HOME/.venvs/eecs106a-fa26-final-project/bin/python}" -B ppo/benchmark.py run

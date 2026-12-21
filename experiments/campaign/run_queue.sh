#!/usr/bin/env bash
# Run from the worktree root with local caches and the shared pilot runtime.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root="$PWD/logs/campaign"
interpreter=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
mkdir -p "$root/cache/tmp"

export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/cache/tmp"
export NUMBA_CACHE_DIR="$root/cache/numba" MPLCONFIGDIR="$root/cache/mpl"
export GS_CACHE_FILE_PATH="$root/cache/genesis" CUDA_CACHE_PATH="$root/cache/cuda"
export QD_OFFLINE_CACHE_FILE_PATH="$root/cache/quadrants"
export TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions"
export WANDB_MODE=disabled GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset MLFLOW_TRACKING_URI DRG_MLFLOW

exec "$interpreter" -u -m experiments.campaign.queue "$@"

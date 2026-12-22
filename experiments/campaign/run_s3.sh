#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root="$PWD/logs/s3"
python=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
mkdir -p "$root/cache/tmp"

export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/cache/tmp"
export NUMBA_CACHE_DIR="$root/cache/numba" MPLCONFIGDIR="$root/cache/mpl"
export GS_CACHE_FILE_PATH="$root/cache/genesis" CUDA_CACHE_PATH="$root/cache/cuda"
export QD_OFFLINE_CACHE_FILE_PATH="$root/cache/quadrants"
export TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions"
export WANDB_MODE=disabled GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYOPENGL_PLATFORM=egl
export MESA_SHADER_CACHE_DIR="$root/cache/mesa"
unset MLFLOW_TRACKING_URI DRG_MLFLOW

if [[ "${1:-}" == --cpu ]]; then
    shift
    export CUDA_VISIBLE_DEVICES=-1 LIBGL_ALWAYS_SOFTWARE=1
    exec "$python" -u "$@"
fi

# An exclusive Linux flock works on a read-only descriptor. Never create or
# truncate the S2e lockfile. The queue and its workers inherit descriptor 9.
exec 9< /home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock
printf "%s\n" "$$" > "$root/queue.pid"
printf '%s waiting for the campaign GPU lock\n' "$(date -Is)"
flock -x 9
printf '%s acquired the campaign GPU lock\n' "$(date -Is)"
exec "$python" -u -m experiments.campaign.s3_queue "$@"

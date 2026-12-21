#!/usr/bin/env bash
# Sequential, local GPU jobs for the exploratory sight-speed pilot.
set -euo pipefail

pilot_dir="$PWD/runs/exploratory_sight_speed"
studies=/home/lunav0/.SecretProjects/deepracer-studies
interpreter=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
mkdir -p "$pilot_dir/cache"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$pilot_dir/cache"
export NUMBA_CACHE_DIR="$pilot_dir/cache/numba" MPLCONFIGDIR="$pilot_dir/cache/mpl"
export WANDB_MODE=disabled
unset MLFLOW_TRACKING_URI DRG_MLFLOW
# GPU caches are written only under this worktree.
export CUDA_CACHE_PATH="$pilot_dir/cache/cuda"
export QD_OFFLINE_CACHE_FILE_PATH="$pilot_dir/cache/quadrants"

exec 9>"$pilot_dir/job.lock"
flock -n 9
mode=${1:?Expected smoke or pilot}
{
    date -Iseconds
    nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
    git rev-parse HEAD
    git status --short
    git -C "$studies" rev-parse HEAD
    git -C "$studies" status --short
    sha256sum experiments/sight_speed_features.py experiments/sight_speed_pilot.py
} > "$pilot_dir/$mode.provenance.log"

job_pid=
trap 'if [[ -n "$job_pid" ]]; then kill -TERM "$job_pid" 2>/dev/null || true; fi' EXIT
trap 'exit 124' TERM INT

run_cell() {
    local label=$1
    shift
    local mem max_used=0 status=0
    printf '%s %s started\n' "$(date -Iseconds)" "$label" | tee -a "$pilot_dir/$mode.ledger"
    printf '%q ' "$interpreter" -u -m experiments.sight_speed_pilot "$@" > "$pilot_dir/$label.log"
    printf '\n' >> "$pilot_dir/$label.log"
    "$interpreter" -u -m experiments.sight_speed_pilot "$@" >> "$pilot_dir/$label.log" 2>&1 &
    job_pid=$!
    while kill -0 "$job_pid" 2>/dev/null; do
        mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
        if ((mem > max_used)); then
            max_used=$mem
        fi
        if ((mem >= 7500)); then
            printf 'Stopped at %s MiB total VRAM.\n' "$mem" >> "$pilot_dir/$label.log"
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
        sleep 2
    done
    wait "$job_pid" || status=$?
    job_pid=
    printf '%s %s exit=%d peak_sampled_total_vram_mib=%d\n' \
        "$(date -Iseconds)" "$label" "$status" "$max_used" | tee -a "$pilot_dir/$mode.ledger"
    return "$status"
}

if [[ $mode == smoke ]]; then
    run_cell smoke 0.5 4 0 "${2:?Expected smoke rollout count}" --smoke
elif [[ $mode == pilot ]]; then
    iterations=${2:?Expected pilot rollout count}
    failures=0
    for seed in 0 1 2; do
        for cell in '0.5 4' '3 4' '3 1' '0.5 1'; do
            read -r sight cap <<< "$cell"
            run_cell "d${sight}_cap${cap}_seed${seed}" "$sight" "$cap" "$seed" "$iterations" ||
                failures=$((failures + 1))
        done
    done
    exit "$failures"
else
    exit 2
fi

#!/usr/bin/env bash
# Run isolated waypoint-policy cells sequentially and publish only complete cells.
set -euo pipefail

if [[ $# != 1 || ( $1 != pilot && $1 != smoke ) ]]; then
    printf 'Usage: %s {pilot|smoke}\n' "$0" >&2
    exit 2
fi
mode=$1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$PWD/logs/waypoint_policy_pilot/$mode"
studies=/home/lunav0/.SecretProjects/deepracer-studies
interpreter=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
time_limit=12m
mkdir -p "$root/cache/tmp"

export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/cache/tmp"
export NUMBA_CACHE_DIR="$root/cache/numba" MPLCONFIGDIR="$root/cache/mpl"
export GS_CACHE_FILE_PATH="$root/cache/genesis"
export CUDA_CACHE_PATH="$root/cache/cuda"
export QD_OFFLINE_CACHE_FILE_PATH="$root/cache/quadrants"
export TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions"
export WANDB_MODE=disabled GIT_OPTIONAL_LOCKS=0
unset MLFLOW_TRACKING_URI DRG_MLFLOW

exec 9>"$root/job.lock"
if ! flock -n 9; then
    printf 'Another %s runner holds %s/job.lock\n' "$mode" "$root" >&2
    exit 1
fi

gpu_guard() {
    # XML includes graphics and compute clients. Fail closed on query errors or
    # unknown usage for a listed client. NVIDIA reports binary MiB.
    timeout 10s nvidia-smi -i 0 -q -x | "$interpreter" -c '
from sys import stdin
from xml.etree.ElementTree import ParseError
from xml.etree.ElementTree import parse

try:
    gpus = parse(stdin).getroot().findall("gpu")
except ParseError as error:
    raise SystemExit(f"Cannot read GPU process accounting: {error}") from error
if len(gpus) != 1:
    raise SystemExit("Expected one queried GPU")
gpu = gpus[0]
uuid = gpu.findtext("uuid")
processes = gpu.find("processes")
if not uuid or not uuid.startswith("GPU-") or processes is None:
    raise SystemExit("GPU UUID or process accounting is unavailable")
if processes.text and processes.text.strip() and not len(processes):
    raise SystemExit("GPU process accounting is unavailable")
for process in processes.findall("process_info"):
    usage = (process.findtext("used_memory") or "").split()
    pid = process.findtext("pid")
    if len(usage) != 2 or not usage[0].isdigit() or usage[1] != "MiB":
        raise SystemExit(f"Cannot verify memory use of GPU process {pid}")
    if int(usage[0]) * 1024**2 > 1_000_000_000:
        raise SystemExit(f"GPU busy: process {pid} uses {usage[0]} MiB")
print(uuid)
'
}

seeds=(503057950 2015481703 1717718458)
analysis_flags=()
if [[ $mode == smoke ]]; then
    seeds=(503057950)
    analysis_flags=(--smoke)
    export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
else
    CUDA_VISIBLE_DEVICES=$(gpu_guard)
    export CUDA_VISIBLE_DEVICES
fi

# Freeze the executable inputs across resumes, including dirty source and the
# shared runtime. Status and device information are logged for each invocation.
manifest=$(mktemp "$root/inputs.XXXXXX")
{
    git rev-parse HEAD
    git diff --binary HEAD -- deepracer_genesis pyproject.toml uv.lock | sha256sum
    git -C "$studies" rev-parse HEAD
    sha256sum "$studies"/experiments/corner_kappa_policy/{constants,runner}.py
    sha256sum DESIGN.md experiments/sight_speed_{features,pilot}.py \
        experiments/*waypoint_policy*.py experiments/run_waypoint_policy_pilot.sh
    "$interpreter" -c '
from importlib.metadata import distributions
from sys import executable, version
print(executable, version)
for package in sorted((d.name, d.version) for d in distributions()):
    print(*package)
'
    printf 'mode=%s device=%s time_limit=%s\n' "$mode" "$CUDA_VISIBLE_DEVICES" "$time_limit"
} > "$manifest"
if [[ -e $root/inputs.sha256 ]]; then
    if ! cmp -s "$root/inputs.sha256" "$manifest"; then
        printf 'Pilot inputs changed. Compare %s with %s/inputs.sha256.\n' \
            "$manifest" "$root" >&2
        exit 1
    fi
    unlink "$manifest"
else
    mv -T "$manifest" "$root/inputs.sha256"
fi
{
    date -Iseconds
    printf 'mode=%s interpreter=%s device=%s limit=%s\n' \
        "$mode" "$interpreter" "$CUDA_VISIBLE_DEVICES" "$time_limit"
    git status --short
    git -C "$studies" status --short
    if [[ $mode == pilot ]]; then
        timeout 10s nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
            --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
    fi
} >> "$root/$mode.provenance.log"

ledger="$root/$mode.ledger"
job_pid=
job_label=
stop() {
    if [[ -n $job_pid ]]; then
        kill -TERM "$job_pid" 2>/dev/null || true
        wait "$job_pid" 2>/dev/null || true
        printf '%s %s interrupted\n' "$(date -Iseconds)" "$job_label" >> "$ledger"
    fi
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

failures=0
run_cell() {
    local arm=$1 seed_index=$2 label attempt status=0 gpu
    label="${arm}_${seeds[seed_index]}"
    if [[ -d $root/$label ]]; then
        printf '%s %s reused\n' "$(date -Iseconds)" "$label" | tee -a "$ledger"
        return
    fi
    if [[ $mode == pilot ]]; then
        if ! gpu=$(gpu_guard) || [[ $gpu != "$CUDA_VISIBLE_DEVICES" ]]; then
            printf '%s %s refused GPU start\n' "$(date -Iseconds)" "$label" | tee -a "$ledger"
            exit 1
        fi
    fi
    attempt=$(mktemp -d "$root/.$label.XXXXXX")
    local command=(timeout --kill-after=20s "$time_limit"
        "$interpreter" -u -m experiments.waypoint_policy_pilot
        "$arm" "$seed_index" "$attempt" "${analysis_flags[@]}")
    printf '%s %s started log=%s\n' "$(date -Iseconds)" "$label" "$attempt/run.log" \
        | tee -a "$ledger"
    printf '%q ' "${command[@]}" > "$attempt/run.log"
    printf '\n' >> "$attempt/run.log"
    job_label=$label
    "${command[@]}" >> "$attempt/run.log" 2>&1 &
    job_pid=$!
    wait "$job_pid" || status=$?
    job_pid=
    if (( status == 0 )); then
        if [[ -s $attempt/first_laps.json && -s $attempt/model.pt ]]; then
            mv -T "$attempt" "$root/$label"
            attempt="$root/$label"
        else
            status=1
        fi
    fi
    printf '%s %s exit=%d log=%s\n' "$(date -Iseconds)" "$label" "$status" \
        "$attempt/run.log" | tee -a "$ledger"
    if (( status != 0 )); then
        failures=$((failures + 1))
    fi
}

for seed_index in "${!seeds[@]}"; do
    for arm in A2 A4 A8 A6 A10; do
        run_cell "$arm" "$seed_index"
    done
done
if (( failures != 0 )); then
    exit 1
fi
"$interpreter" -m experiments.analyze_waypoint_policy_pilot "$root" "${analysis_flags[@]}"

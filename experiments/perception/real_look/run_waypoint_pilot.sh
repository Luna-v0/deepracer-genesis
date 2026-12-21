#!/usr/bin/env bash
# Run from the worktree root. Smoke and full runs use separate logs and outputs.
set -euo pipefail
stage=${1:?Choose smoke or full}
root="$PWD/runs/waypoints"
python=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
mkdir -p "$root"
if [[ "$stage" == full && "${2:-}" != worker ]]; then
  nohup setsid bash "$0" full worker </dev/null >> "$root/launcher.log" 2>&1 &
  exit
fi

case "$stage" in
  smoke)
    duration=58
    data="$root/smoke-data"
    extra=(--smoke)
    ;;
  full)
    data="$root/data"
    extra=()
    for arm in W4 W8 W6 ST; do
      test -f "$root/smoke/${arm}_s0/run.json"
    done
    ;;
  *) exit 2 ;;
esac

mkdir -p "$root/cache/tmp" "$root/cache/cuda"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$root/cache" CUDA_CACHE_PATH="$root/cache/cuda"
export TMPDIR="$root/cache/tmp" TRITON_CACHE_DIR="$root/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor" TORCHINDUCTOR_COMPILE_THREADS=4
exec 9>"$root/gpu.lock"
flock -n 9
if [[ "$stage" == full ]]; then
  if [[ ! -f "$root/full.started" ]]; then
    date +%s > "$root/full.started"
  fi
  duration=$((3538 - ($(date +%s) - $(cat "$root/full.started"))))
  (( duration > 0 ))
fi

status=0
timeout --kill-after=2s "${duration}s" "$python" -u \
  -m experiments.perception.real_look.waypoint_train \
  --data "$data" --out "$root/$stage" "${extra[@]}" >> "$root/$stage.log" 2>&1 ||
  status=$?
printf '%d\n' "$status" > "$root/$stage.exit"
exit "$status"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root="$PWD/logs/s3"
python=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
mkdir -p "$root/cache/tmp"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/cache/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

camera_pid="$(<"$root/queue.pid")"
if [[ ! "$camera_pid" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Could not read the camera queue PID from %s\n' "$root/queue.pid" >&2
    exit 4
fi

# The pending S4Q wrapper owns stdout before run_s4q.sh writes its worker PID.
s4q_waiters=()
for fd in /proc/[0-9]*/fd/1; do
    if [[ "$(readlink "$fd" 2>/dev/null)" == "$root/s4q-queue.log" ]]; then
        process="${fd#/proc/}"
        s4q_waiters+=("${process%%/*}")
    fi
done
if [[ "${#s4q_waiters[@]}" == 0 && -f "$root/s4q-queue.log" ]]; then
    last="$(tail -n 1 "$root/s4q-queue.log")"
    if [[ "$last" == *"waiting for"* ]]; then
        printf 'S4Q is marked as waiting, but its live PID could not be verified.\n' >&2
        exit 4
    fi
fi

printf '%s\n' "$$" > "$root/s4all.pid"
CUDA_VISIBLE_DEVICES=-1 "$python" -u -m experiments.perception.real_look.real_bend_check \
    --follow-pid "$$" >>"$root/s4all-offline.log" 2>&1 &

for pid in "$camera_pid" "${s4q_waiters[@]}"; do
    printf '%s waiting for predecessor PID %s to exit\n' "$(date -Is)" "$pid"
    tail --pid="$pid" --sleep-interval=1 -f /dev/null
done
exec 9< /home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock
printf '%s waiting for the campaign GPU lock\n' "$(date -Is)"
flock -x 9
printf '%s acquired the campaign GPU lock\n' "$(date -Is)"
exec "$python" -u -m experiments.campaign.s3_queue s4all

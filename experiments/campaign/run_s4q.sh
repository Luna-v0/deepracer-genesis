#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root="$PWD/logs/s3"
python=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
mkdir -p "$root/cache/tmp"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/cache/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

exec 9< /home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock
printf '%s\n' "$$" > "$root/s4q.pid"
printf '%s waiting for the campaign GPU lock\n' "$(date -Is)"
flock -x 9
printf '%s acquired the campaign GPU lock\n' "$(date -Is)"
exec "$python" -u -m experiments.campaign.s3_queue s4q

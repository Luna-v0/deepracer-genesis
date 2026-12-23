#!/usr/bin/env bash
# Real-look arms (jitter, border, real). Usage: run_s4look.sh PREDECESSOR_PID
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root="$PWD/logs/s3"
python=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/cache/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
tail --pid="$1" --sleep-interval=1 -f /dev/null
exec 9< /home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock
flock -x 9
exec "$python" -u -m experiments.campaign.s3_queue s4look

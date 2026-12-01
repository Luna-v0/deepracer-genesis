#!/usr/bin/env bash
# Paired multi-seed quantisation study.
#
# For every (policy, track, seed) cell this runs the continuous-vs-quantised
# comparison on one CRN scenario bank, once per action table, and writes one
# JSON per cell. Aggregation is a separate step (scripts/quantise_study.py).
set -u
cd "$(dirname "$0")/.." || exit 1
PY="env -u PYTHONPATH .venv/bin/python"
OUT="runs/quantise/study"
mkdir -p "$OUT"

POLICIES=(
  "none0:runs/pid_overnight/pid_overnight/none-0-7dc82464b93e"
  "bigrun:runs/big_run/default/run-0-0b2ec4a0e7c9"
)
TRACKS=(reinvent_base donut_track Bowtie_track)
SEEDS=(0 1 2 3 4)

run_cell() {  # $1 policy-tag $2 run-dir $3 track $4 seed $5 tag $6 bins $7 speeds...
  local tag="$1" dir="$2" track="$3" seed="$4" tname="$5" bins="$6"
  shift 6
  local out="$OUT/${tag}__${track}__s${seed}__${tname}.json"
  [ -s "$out" ] && { echo "skip $out"; return 0; }
  $PY scripts/quantise_eval.py \
    --run-dir "$dir" --track "$track" --seed "$seed" \
    --steer-bins "$bins" --speeds "$@" \
    --num-envs 24 --steps 1200 --episodes 128 --out "$out" \
    >"$OUT/${tag}__${track}__s${seed}__${tname}.log" 2>&1 \
    && echo "ok   $out" || echo "FAIL $out"
}

for pol in "${POLICIES[@]}"; do
  tag="${pol%%:*}"; dir="${pol#*:}"
  for track in "${TRACKS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_cell "$tag" "$dir" "$track" "$seed" t06 3 1.5 1.85
      run_cell "$tag" "$dir" "$track" "$seed" t15 5 1.5 1.7 1.85
      # A 25-action table needs five speeds inside the reachable band. With the
      # DeepRacer deadband (0.35) at throttle_scale 0.45 only roughly 1.5-1.85
      # m/s is drivable, so five speeds are not expressible for every policy;
      # the validator refuses them rather than shipping a table the car cannot
      # track. Only run it where the band allows it.
      if [ "$tag" = "bigrun" ]; then
        run_cell "$tag" "$dir" "$track" "$seed" t25 5 1.5 1.7 1.85 2.0 2.15
      fi
    done
  done
done
echo "DONE $(date -Is)"

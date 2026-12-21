#!/usr/bin/env bash
# Trains every look with three seeds, one run at a time; finished runs are skipped.
# usage: run_pilot.sh PYTHON CORPUS RUNS   (from the repository root)
set -euo pipefail
for seed in 0 1 2; do
  for look in standard real border; do
    [[ -f "$3/${look}_s${seed}/run.json" ]] && continue
    "$1" -m experiments.perception.real_look.train \
      --corpus "$2" --out "$3" --look "$look" --seed "$seed"
  done
done

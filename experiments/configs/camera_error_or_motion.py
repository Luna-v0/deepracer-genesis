"""Random cars with a long delay: is the loss from camera errors or from missing motion?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr10")
SEEDS = range(5)
PARALLEL = 4

# No errors; full errors plus true motion; half the errors.
ARMS = ("F-cam", "F-cam-noisy+motion", "F-cam-half-noise")

RUNS = [MindrRun(arm, CAR, seed, OUT, entropy=0.001) for arm in ARMS for seed in SEEDS]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

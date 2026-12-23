"""Can the last seven decisions replace a motion sensor? Random cars, long delay."""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr13")
PARALLEL = 4

# Ten seeds: the runs without motion differ too much for five.
PAST_STEPS = [MindrRun("F-cam-noisy+steps", CAR, seed, OUT, entropy=0.001) for seed in range(10)]
TURN_RATE = [MindrRun("F-cam-noisy+yaw", CAR, seed, OUT, entropy=0.001) for seed in range(5)]

if __name__ == "__main__":
    run_batch(PAST_STEPS + TURN_RATE, PARALLEL)

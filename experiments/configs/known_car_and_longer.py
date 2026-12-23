"""Random cars with a long delay: does knowing the car, or training twice as long, help?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
SEEDS = range(5)
PARALLEL = 4

KNOWN_CAR = [
    MindrRun("F-cam-noisy+car", CAR, seed, Path("logs/mindr9/known_car"), entropy=0.001)
    for seed in SEEDS
]
LONGER = [
    MindrRun("F-cam-noisy", CAR, seed, Path("logs/mindr9/longer"), iterations=720, entropy=0.001)
    for seed in SEEDS
]

if __name__ == "__main__":
    run_batch(KNOWN_CAR + LONGER, PARALLEL)

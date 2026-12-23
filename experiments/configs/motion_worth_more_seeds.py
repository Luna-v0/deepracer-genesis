"""How much is a speed reading worth, with ten seeds each, and does the base model use it?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr15")
RANDOM_CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
TESTS = ("held_fresh", "train_fresh", "held_full_dr_fresh")  # own car twice, then no delay
PARALLEL = 10
EXTRA_SEEDS = range(5, 10)

# Seeds 0-4 of these two at 1.5 m/s run on the GPU (logs/mindr12).
FASTER = [
    MindrRun(arm, RANDOM_CAR, seed, OUT, speed=1.5, entropy=0.001, tests=TESTS)
    for seed in EXTRA_SEEDS
    for arm in ("F-cam-speed", "F-cam-noisy")
]
# Upper limit of any motion reading. Seeds 0-4 already ran (logs/mindr10).
TRUE_MOTION = [
    MindrRun("F-cam-noisy+motion", RANDOM_CAR, seed, OUT, entropy=0.001, tests=TESTS)
    for seed in EXTRA_SEEDS
]
# The base model with the inputs the real car would have: camera errors and imperfect speed.
BASE = [
    MindrRun("F-cam-speed", "fixed", seed, OUT / "base", iterations=720, entropy=0.001)
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(FASTER + TRUE_MOTION + BASE, PARALLEL)

"""Does a less random start (action spread 0.5, not 1.0) help the base and the weak runs?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr11")
RANDOM_CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
PARALLEL = 10

# The base model: no random car, camera-like inputs without errors, long training.
BASE = [
    MindrRun("F-cam", "fixed", seed, OUT / "base", iterations=720, entropy=0.001, init_std=0.5)
    for seed in range(5)
]
SPREAD_HALF = [
    MindrRun("F-cam-noisy", RANDOM_CAR, seed, OUT / "spread_0.5", entropy=0.001, init_std=0.5)
    for seed in range(10)
]
# Seeds 0-4 of this one already ran on the other computer (logs/mindr8).
SPREAD_ONE = [
    MindrRun("F-cam-noisy", RANDOM_CAR, seed, OUT / "spread_1.0", entropy=0.001)
    for seed in range(5, 10)
]

if __name__ == "__main__":
    run_batch(BASE + SPREAD_HALF + SPREAD_ONE, PARALLEL)

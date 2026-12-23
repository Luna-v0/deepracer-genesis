"""Seeds 5-9 of the policies trained with lasting errors, with and without the blind spot."""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr26")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 10

# Seeds 0-4: logs/mindr24 (F-cam-lasting) and logs/mindr25 (F-cam-blind).
RUNS = [
    MindrRun(arm, CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS, true_critic=True)
    for speed in (1.5, 1.0)
    for arm in ("F-cam-blind", "F-cam-lasting")
    for seed in range(5, 10)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

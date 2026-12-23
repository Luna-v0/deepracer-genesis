"""Does the critic that sees the truth lift the base model, and does this computer change scores?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr17")
RANDOM_CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 5

# Same settings and seeds as LCC's logs/mindr15: the scores should agree.
SAME_AS_LCC = [
    MindrRun("F-cam-noisy", RANDOM_CAR, seed, OUT / "same_as_lcc", speed=1.5, entropy=0.001,
             tests=TESTS)
    for seed in range(5, 10)
]
# The base model: no random car, inputs without errors, long training. Goal: 99 % in every seed.
BASE = [
    MindrRun("F-cam", "fixed", seed, OUT / "base", iterations=720, entropy=0.001, true_critic=True)
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(SAME_AS_LCC + BASE, PARALLEL)

"""At 1.0 m/s, does training twice as long lift the policies of the truth-seeing critic?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr21")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 1  # one GPU

# Partner with 360 iterations: logs/mindr14.
RUNS = [
    MindrRun("F-cam-noisy", CAR, seed, OUT, iterations=720, entropy=0.001, tests=TESTS,
             backend="gpu", true_critic=True)
    for seed in range(10)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

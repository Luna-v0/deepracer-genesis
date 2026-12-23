"""Does the critic that sees the truth in training avoid weak policies at 1.5 m/s too?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr16")
TESTS = ("held_fresh", "train_fresh", "held_full_dr_fresh")  # own car twice, then no delay
PARALLEL = 4

# Same runs with the normal critic, on LCC: logs/mindr12 (seeds 0-4), logs/mindr15 (5-9).
RUNS = [
    MindrRun(arm, CAR, seed, OUT, speed=1.5, entropy=0.001, tests=TESTS, true_critic=True)
    for seed in range(10)
    for arm in ("F-cam-noisy", "F-cam-speed")
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

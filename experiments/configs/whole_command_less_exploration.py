"""Control: does learning the whole command do as well with the correction's small exploration?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr35")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 5
# A correction of size 0.2 starts with this spread on the commands; the usual one is 1.0.
INIT_STD = 0.2

# Partners: whole command with spread 1.0 in logs/mindr24, correction 0.2 in logs/mindr32.
RUNS = [
    MindrRun("F-cam-lasting", CAR, seed, OUT, speed=speed, entropy=0.001, init_std=INIT_STD,
             tests=TESTS, true_critic=True)
    for speed in (1.5, 1.0)
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

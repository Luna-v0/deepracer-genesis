"""What costs the laps at 1.5 and 2.0 m/s: the speed itself, the pull, or the command delay?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr23")
TESTS = ("held_fresh", "train_fresh")  # on the kind of car it trained with
PARALLEL = 5

# "fixed" has no random property. Partners at 1.0 m/s: logs/mindr20.
RUNS = [
    MindrRun("F-cam-noisy", piece, seed, OUT / f"{speed}", speed=speed, entropy=0.001,
             tests=TESTS, true_critic=True)
    for speed in (1.5, 2.0)
    for piece in ("fixed", "widedelayDR", "pullDR")
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

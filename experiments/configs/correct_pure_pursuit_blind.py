"""The correction to pure pursuit, trained with lasting camera errors and the blind spot."""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr30")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 5
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit_finer.
BASE = {1.5: PurePursuit(waypoint=1, gain=1.25), 1.0: PurePursuit(waypoint=1, gain=1.5)}

# Partners that learn the whole command with the same errors: logs/mindr25 and logs/mindr26 (F-cam-blind).
RUNS = [
    MindrRun("F-cam-blind", CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True, base=base)
    for speed, base in BASE.items()
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

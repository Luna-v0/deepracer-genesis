"""Does learning only a correction to pure pursuit beat learning the whole command?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr27")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 10
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit.
BASE = {1.5: PurePursuit(waypoint=1, gain=1.0), 1.0: PurePursuit(waypoint=1, gain=1.5)}

# Partners that learn the whole command: logs/mindr14 (1.0 m/s) and logs/mindr16 (1.5 m/s).
RUNS = [
    MindrRun("F-cam-noisy", CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True, base=base)
    for speed, base in BASE.items()
    for seed in range(10)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

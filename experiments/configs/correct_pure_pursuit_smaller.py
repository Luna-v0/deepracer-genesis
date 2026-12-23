"""Does a smaller correction keep pure pursuit's strength at 1.0 m/s (lasting camera errors)?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr32")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 5
CORRECTION_SIZE = 0.2  # a policy output of 1 moves a command by this much of its -1..1 range
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit_finer.
BASE = {1.0: PurePursuit(waypoint=1, gain=1.5), 1.5: PurePursuit(waypoint=1, gain=1.25)}

# Partners with a correction size of 0.5: logs/mindr28.
RUNS = [
    MindrRun("F-cam-lasting", CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True, base=base, correction_size=CORRECTION_SIZE)
    for speed, base in BASE.items()
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

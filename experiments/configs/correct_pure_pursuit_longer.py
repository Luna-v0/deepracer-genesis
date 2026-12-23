"""Does training twice as long lift the correction to pure pursuit (lasting camera errors)?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr29")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 1  # one GPU
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit_finer.
BASE = {1.5: PurePursuit(waypoint=1, gain=1.25), 1.0: PurePursuit(waypoint=1, gain=1.5)}

# Partners with 360 iterations: logs/mindr28.
RUNS = [
    MindrRun("F-cam-lasting", CAR, seed, OUT, speed=speed, iterations=720, entropy=0.001,
             tests=TESTS, backend="gpu", true_critic=True, base=base)
    for speed, base in BASE.items()
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

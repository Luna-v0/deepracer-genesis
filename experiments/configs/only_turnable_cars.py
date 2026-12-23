"""Does training without cars that cannot make the turn help the cars that can?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr22")
TESTS = ("held_fresh", "train_fresh")  # with every car, as before
MAX_RADIUS_M = 1.0  # the tightest track needs about 0.9-1.0 m; our car turns in about 0.7 m
PARALLEL = 10

# Partners that trained with every car: logs/mindr14 (1.0 m/s) and logs/mindr16 (1.5 m/s).
RUNS = [
    MindrRun("F-cam-noisy", CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True, max_radius_m=MAX_RADIUS_M)
    for speed in (1.0, 1.5)
    for seed in range(10)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

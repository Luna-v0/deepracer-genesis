"""Is an even smaller correction to pure pursuit better still (lasting camera errors)?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr33")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 5
CORRECTION_SIZE = 0.1  # a policy output of 1 moves a command by this much of its -1..1 range
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit_finer.
BASE = {1.5: PurePursuit(waypoint=1, gain=1.25), 1.0: PurePursuit(waypoint=1, gain=1.5)}

# Partners: size 0.5 in logs/mindr28, size 0.2 in logs/mindr32.
RUNS = [
    MindrRun("F-cam-lasting", CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True, base=base, correction_size=CORRECTION_SIZE)
    for speed, base in BASE.items()
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

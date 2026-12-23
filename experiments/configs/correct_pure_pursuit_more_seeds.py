"""Seeds 5-9 of the correction to pure pursuit, trained with the camera's kind of errors."""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr31")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 10
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit_finer.
BASE = {1.5: PurePursuit(waypoint=1, gain=1.25), 1.0: PurePursuit(waypoint=1, gain=1.5)}

# Seeds 0-4: logs/mindr28 (F-cam-lasting) and logs/mindr30 (F-cam-blind).
RUNS = [
    MindrRun(arm, CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True, base=base)
    for speed, base in BASE.items()
    for arm in ("F-cam-lasting", "F-cam-blind")
    for seed in range(5, 10)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

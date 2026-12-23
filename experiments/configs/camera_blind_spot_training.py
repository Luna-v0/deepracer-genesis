"""Does a policy that trains with the camera's blind spot keep away from the outer edge?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr25")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 10

# The old policies meet the blind spot. With the camera network they scored 92.8 at 1.0 m/s
# and 86.3 at 1.5 m/s; close numbers here mean that the blind spot explains the loss.
CHECK = [
    MindrRun("F-cam-blind", CAR, seed, OUT / "old_policies", speed=speed, entropy=0.001,
             tests=("held_fresh",), true_critic=True,
             load=Path(f"logs/old_policies/{speed}_s{seed}.pt"))
    for speed in (1.0, 1.5)
    for seed in range(5)
]
# Partner without the blind spot: logs/mindr24. The fair score comes from the camera chain.
TRAIN = [
    MindrRun("F-cam-blind", CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
             true_critic=True)
    for speed in (1.5, 1.0)
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(CHECK + TRAIN, PARALLEL)

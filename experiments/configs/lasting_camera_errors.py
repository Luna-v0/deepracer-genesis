"""Do training errors that last, like the camera network's, give better driving from pictures?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr24")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 5
OLD_POLICIES = {1.0: Path("logs/mindr14"), 1.5: Path("logs/mindr16")}

# Old policies meet the lasting errors. If these explain the loss with the camera network,
# the scores drop as they did there: 92.8 at 1.0 m/s and 86.3 at 1.5 m/s.
CHECK = [
    MindrRun("F-cam-lasting", CAR, seed, OUT / "old_policies", speed=speed, entropy=0.001,
             tests=("held_fresh",), true_critic=True,
             load=folder / f"F-cam-noisy_allDRwidedelay_{speed}_s{seed}" / "model.pt")
    for speed, folder in OLD_POLICIES.items()
    for seed in range(5)
]
# The fair score of these comes from the camera chain: each one here meets its own errors.
TRAIN = [
    MindrRun(arm, CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS, true_critic=True)
    for speed in (1.5, 1.0)
    for arm in ("F-cam-lasting", "F-cam-lasting-x2")
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(CHECK + TRAIN, PARALLEL)

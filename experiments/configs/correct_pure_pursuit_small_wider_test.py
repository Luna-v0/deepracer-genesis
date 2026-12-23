"""The small correction to pure pursuit: more seeds, the blind spot, and 2.0 m/s."""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr34")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 10
CORRECTION_SIZE = 0.2  # a policy output of 1 moves a command by this much of its -1..1 range
# Speed cap in m/s -> pure pursuit as tuned on the training tracks in logs/pure_pursuit_finer.
BASE = {
    1.0: PurePursuit(waypoint=1, gain=1.5),
    1.5: PurePursuit(waypoint=1, gain=1.25),
    2.0: PurePursuit(waypoint=2, gain=1.375),
}
# Input set, speed cap, training seeds. Seeds 0-4 of the first two rows: logs/mindr32.
GROUPS = [
    ("F-cam-lasting", 1.5, range(5, 10)),
    ("F-cam-lasting", 1.0, range(5, 10)),
    ("F-cam-blind", 1.5, range(5)),
    ("F-cam-blind", 1.0, range(5)),
    ("F-cam-lasting", 2.0, range(5)),
]
RUNS = [
    MindrRun(arm, CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS, true_critic=True,
             base=BASE[speed], correction_size=CORRECTION_SIZE)
    for arm, speed, seeds in GROUPS
    for seed in seeds
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

"""Does a finer choice of settings help pure pursuit, and where does it break with speed?"""

from __future__ import annotations

from itertools import product
from pathlib import Path

from experiments.pure_pursuit import PurePursuit
from experiments.pure_pursuit import tune_and_test

OUT = Path("logs/pure_pursuit_finer")
# Aim points at 1.0 and 1.5 m; the ones at 0.5 and 2.0 m lost in logs/pure_pursuit.
DRIVERS = [
    PurePursuit(point, gain)
    for point, gain in product((1, 2), (1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75))
]
CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
CASES = [("F-cam-noisy", CAR, speed) for speed in (1.0, 1.5, 2.0)]
PARALLEL = 3

if __name__ == "__main__":
    tune_and_test(CASES, DRIVERS, OUT, PARALLEL)

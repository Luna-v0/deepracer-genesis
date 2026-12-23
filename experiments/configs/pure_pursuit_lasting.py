"""Pure pursuit with the camera's kind of errors: lasting ones, with and without the blind spot."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from experiments.pure_pursuit import PurePursuit
from experiments.pure_pursuit import tune_and_test

OUT = Path("logs/pure_pursuit_lasting")
# Around the best settings of logs/pure_pursuit_finer.
DRIVERS = [
    PurePursuit(point, gain) for point, gain in product((1, 2), (1.0, 1.25, 1.5, 1.625))
]
CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
CASES = [(arm, CAR, speed) for arm in ("F-cam-lasting", "F-cam-blind") for speed in (1.0, 1.5)]
PARALLEL = 4

if __name__ == "__main__":
    tune_and_test(CASES, DRIVERS, OUT, PARALLEL)

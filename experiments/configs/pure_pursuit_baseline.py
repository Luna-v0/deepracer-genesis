"""How far does pure pursuit get with the same inputs, tuned on the training tracks only?"""

from __future__ import annotations

from itertools import product
from pathlib import Path

from experiments.pure_pursuit import PurePursuit
from experiments.pure_pursuit import tune_and_test

OUT = Path("logs/pure_pursuit")
DRIVERS = [PurePursuit(point, gain) for point, gain in product(range(4), (0.75, 1.0, 1.5, 2.0))]
# Input set, random car properties, speed cap in m/s.
CASES = [
    ("F-cam-noisy", "fixed", 1.0),
    ("F-cam-noisy", "allDRwidedelay", 1.0),
    ("F-cam-noisy", "allDRwidedelay", 1.5),
    ("F-cam", "allDRwidedelay", 1.0),
]
PARALLEL = 4


if __name__ == "__main__":
    tune_and_test(CASES, DRIVERS, OUT, PARALLEL)

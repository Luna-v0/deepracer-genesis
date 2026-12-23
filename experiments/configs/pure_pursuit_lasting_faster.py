"""Pure pursuit at 2.0 m/s with lasting camera errors, the partner of logs/mindr39."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from experiments.pure_pursuit import PurePursuit
from experiments.pure_pursuit import tune_and_test

OUT = Path("logs/pure_pursuit_lasting")
DRIVERS = [
    PurePursuit(point, gain) for point, gain in product((1, 2), (1.0, 1.125, 1.25, 1.375, 1.5))
]
CASES = [("F-cam-lasting", "allDRwidedelay", 2.0)]

if __name__ == "__main__":
    tune_and_test(CASES, DRIVERS, OUT, parallel=1)

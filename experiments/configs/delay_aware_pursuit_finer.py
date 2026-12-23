"""Finer settings of the delay-aware rule: the first search ended at the edge of its range."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

from experiments.configs.delay_aware_pursuit import ARM
from experiments.configs.delay_aware_pursuit import CAR
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.pure_pursuit import run_case

SPEEDS = (1.0, 1.5, 2.0)
DELAYS_S = (0.09, 0.12, 0.15, 0.18)  # the car itself also answers late, so longer may be better
GAINS = (1.25, 1.5, 1.75)
WAYPOINT = 1  # clearly better than 2 in logs/delay_aware_pursuit
OUT = Path("logs/delay_aware_pursuit_finer")


def drivers(speed: float) -> list[DelayAwarePursuit]:
    """Lists the settings to try at one speed cap in m/s."""
    return [
        DelayAwarePursuit(WAYPOINT, gain, speed, delay) for gain, delay in product(GAINS, DELAYS_S)
    ]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(SPEEDS), get_context("spawn")) as pool:
        cases = [
            pool.submit(run_case, (ARM, CAR, speed), drivers(speed), OUT) for speed in SPEEDS
        ]
        for case in cases:
            print(case.result(), flush=True)

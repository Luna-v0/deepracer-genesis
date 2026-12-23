"""Is the gain of learning only that it handles the delay? The simple rule gets that skill too."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.pure_pursuit import run_case

ARM, CAR = "F-cam-lasting-sent4", "allDRwidedelay"
SPEEDS = (1.0, 1.5, 2.0)
DELAY_S = 0.12  # the middle of the random 60-180 ms
WAYPOINTS = (1, 2)
GAINS = (1.0, 1.125, 1.25, 1.375, 1.5)
OUT = Path("logs/delay_aware_pursuit")


def drivers(speed: float) -> list[DelayAwarePursuit]:
    """Lists the settings to try at one speed cap in m/s."""
    return [DelayAwarePursuit(*choice, speed, DELAY_S) for choice in product(WAYPOINTS, GAINS)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(SPEEDS), get_context("spawn")) as pool:
        cases = [
            pool.submit(run_case, (ARM, CAR, speed), drivers(speed), OUT) for speed in SPEEDS
        ]
        for case in cases:
            print(case.result(), flush=True)

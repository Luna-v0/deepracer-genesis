"""The finer search again ended at its edge, 180 ms: try delays up to all four sent commands."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

from experiments.configs.delay_aware_pursuit import ARM
from experiments.configs.delay_aware_pursuit import CAR
from experiments.configs.delay_aware_pursuit_finer import WAYPOINT
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.pure_pursuit import run_case

SPEEDS = (1.5, 2.0)
DELAYS_S = (0.18, 0.21, 0.24, 0.28)  # four commands cover 280 ms
GAINS = (1.25, 1.5, 1.75)
OUT = Path("logs/delay_aware_pursuit_longer_delay")


def run_gain(speed: float, gain: float) -> str:
    """Tunes the delay for one speed cap in m/s and one gain, in its own folder."""
    out = OUT / f"gain_{gain}"
    out.mkdir(parents=True, exist_ok=True)
    drivers = [DelayAwarePursuit(WAYPOINT, gain, speed, delay) for delay in DELAYS_S]
    return run_case((ARM, CAR, speed), drivers, out)


if __name__ == "__main__":
    choices = list(product(SPEEDS, GAINS))
    with ProcessPoolExecutor(len(choices), get_context("spawn")) as pool:
        for line in pool.map(run_gain, *zip(*choices, strict=True)):
            print(line, flush=True)

"""Does training with random steering motors help when the real motor is faster than today's?

Partner of ``correct_delay_aware``: only the motor in training differs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.correct_delay_aware import run
from experiments.mindr_train import MindrRun
from experiments.shared_training import train_then_test

MOTORS = (1.0, 10.0)  # about 0.2 s to 0.02 s
SEEDS = range(5)
SPEEDS = (2.0, 1.5)
OUT = Path("logs/mindr46")


def runs(speed: float) -> list[MindrRun]:
    """Lists one training per seed at a speed cap in m/s; they can share a simulator."""
    return [replace(run(speed, seed), out=OUT, steering_motor=MOTORS) for seed in SEEDS]


if __name__ == "__main__":
    for speed in SPEEDS:
        train_then_test(runs(speed))
    print("ALL END", flush=True)

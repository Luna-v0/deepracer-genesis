"""Does learning still help when the rule already steers against a lasting sideways offset?

Partner of ``correct_delay_aware``: only the base driver differs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.correct_delay_aware import RULES
from experiments.configs.correct_delay_aware import run
from experiments.mindr_train import MindrRun
from experiments.pull_estimate import OffsetIntegralPursuit
from experiments.shared_training import train_then_test

RATE = 2.0  # degrees learned per half road width and second
LIMIT_DEG = 6.0
SEEDS = range(5)
SPEEDS = (2.0, 1.5)
OUT = Path("logs/mindr47")


def runs(speed: float) -> list[MindrRun]:
    """Lists one training per seed at a speed cap in m/s; they can share a simulator."""
    base = OffsetIntegralPursuit(RULES[speed], RATE, LIMIT_DEG)
    return [replace(run(speed, seed), out=OUT, base=base) for seed in SEEDS]


if __name__ == "__main__":
    for speed in SPEEDS:
        train_then_test(runs(speed))
    print("ALL END", flush=True)

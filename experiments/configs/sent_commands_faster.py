"""At 2.0 m/s: the small correction against the whole command, with two or four sent commands."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from experiments.configs.retrain_sent_commands import SMALL
from experiments.configs.retrain_sent_commands import run
from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

SPEED = 2.0
RULE = PurePursuit(waypoint=2, gain=1.375)  # tuned on the training tracks, logs/pure_pursuit_finer
OUT = Path("logs/mindr39")
PARALLEL = 6


def pair(seed: int) -> tuple[MindrRun, MindrRun]:
    """Describes both ways to learn, with two remembered commands.

    Args:
        seed: Training seed, 0 to 9.
    """
    return (
        run("correction_0.2", SPEED, seed, base=RULE, correction_size=SMALL),
        run("whole_less_exploration", SPEED, seed, init_std=SMALL),
    )


def runs(seeds: Iterable[int]) -> list[MindrRun]:
    """Lists both ways to learn, with four and with two remembered commands."""
    return [
        replace(entry, arm=arm, out=OUT / entry.out.name)
        for arm in ("F-cam-lasting-sent4", "F-cam-lasting-sent")
        for seed in seeds
        for entry in pair(seed)
    ]


if __name__ == "__main__":
    run_batch(runs(range(5)), PARALLEL)

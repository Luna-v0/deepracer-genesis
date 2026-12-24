"""Does learning help the offset-learning rule when the critic sees what the rule has learned?

Partner of ``correct_offset_less_noise`` (quiet) and ``correct_offset_small_steps`` (careful);
only the critic's inputs differ.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from experiments.configs.correct_offset_less_noise import quiet_runs
from experiments.configs.correct_offset_small_steps import NOISE
from experiments.configs.correct_offset_small_steps import SPEED
from experiments.configs.correct_offset_small_steps import careful_runs
from experiments.mindr_train import MindrRun
from experiments.shared_training import train_then_test

OUT = Path("logs/mindr50")


def opened(name: str, runs: Sequence[MindrRun]) -> list[MindrRun]:
    """Lets the critic of some trainings see the rule's commands and memory.

    Args:
        name: Folder of the new results.
        runs: The trainings to repeat; they can share a simulator.
    """
    return [replace(run, out=OUT / name, open_base=True) for run in runs]


if __name__ == "__main__":
    train_then_test(opened("quiet", quiet_runs(SPEED, NOISE)))
    train_then_test(opened("careful", careful_runs()))
    print("ALL END", flush=True)

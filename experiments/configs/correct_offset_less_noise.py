"""Does the learned correction help the offset-learning rule when it trains with less random steering?

Partner of ``correct_offset_learning``, which starts with a noise of 1; nothing else differs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.correct_offset_learning import SPEEDS
from experiments.configs.correct_offset_learning import runs
from experiments.mindr_train import MindrRun
from experiments.shared_training import train_then_test

NOISES = (0.2, 0.5)  # spread of the policy's output at the start of training
OUT = Path("logs/mindr48")


def quiet_runs(speed: float, noise: float) -> list[MindrRun]:
    """Lists one training per seed; they can share a simulator.

    Args:
        speed: Speed cap in m/s, one of ``SPEEDS``.
        noise: Spread of the policy's output at the start of training, one of ``NOISES``.
    """
    out = OUT / f"noise_{noise}"
    return [replace(run, out=out, init_std=noise) for run in runs(speed)]


if __name__ == "__main__":
    for speed in SPEEDS:
        for noise in NOISES:
            train_then_test(quiet_runs(speed, noise))
    print("ALL END", flush=True)

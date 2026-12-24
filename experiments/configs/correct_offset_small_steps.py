"""Can the learned correction beat the offset-learning rule with smaller and more learning steps?

Partner of ``correct_offset_less_noise``: the quietest training there, but every update changes the
policy ten times less and there are three times as many updates.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.correct_offset_less_noise import quiet_runs
from experiments.mindr_train import Learning
from experiments.mindr_train import MindrRun
from experiments.shared_training import train_then_test

SPEED = 2.0  # m/s; the speed at which learning made the driving worse
NOISE = 0.2
CAREFUL = Learning(desired_kl=0.001)  # the usual value is 0.01
ITERATIONS = 1080  # the usual value is 360
OUT = Path("logs/mindr49")


def careful_runs() -> list[MindrRun]:
    """Lists one training per seed; they can share a simulator."""
    return [
        replace(run, out=OUT, learning=CAREFUL, iterations=ITERATIONS)
        for run in quiet_runs(SPEED, NOISE)
    ]


if __name__ == "__main__":
    train_then_test(careful_runs())
    print("ALL END", flush=True)

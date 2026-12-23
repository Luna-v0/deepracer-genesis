"""Can a memory (GRU) bridge the moment when the camera loses the road? No pictures (Q19)."""

from __future__ import annotations

from pathlib import Path

from experiments.configs.retrain_sent_commands import CAR
from experiments.configs.retrain_sent_commands import SMALL
from experiments.configs.retrain_sent_commands import TESTS
from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr40")
SPEED = 1.5
PARALLEL = 10
TWO, FOUR = "F-cam-blind-sent", "F-cam-blind-sent4"  # remembered commands


def run(
    name: str, arm: str, seed: int, gru_size: int | None = None, out: Path = OUT
) -> MindrRun:
    """Describes one policy that learns the whole command.

    Args:
        name: The folder of the group's results.
        arm: Policy inputs, for example ``TWO`` or ``FOUR``.
        seed: Training seed, 0 to 4.
        gru_size: Numbers the policy can remember, or None for no memory.
        out: Folder of the whole experiment.
    """
    return MindrRun(arm, CAR, seed, out / name, speed=SPEED, entropy=0.001, init_std=SMALL,
                    tests=TESTS, true_critic=True, gru_size=gru_size)


RUNS = [
    entry
    for seed in range(5)
    for entry in (
        run("gru_64", TWO, seed, gru_size=64),
        run("no_memory", TWO, seed),
        run("no_memory", FOUR, seed),
    )
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)

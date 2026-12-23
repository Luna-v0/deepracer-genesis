"""Train again with the commands that the policy sent, as the node on the car knows them."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr37")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 6
RULE = {1.5: PurePursuit(waypoint=1, gain=1.25), 1.0: PurePursuit(waypoint=1, gain=1.5)}
SMALL = 0.2  # correction size, and the starting spread that explores as much


def run(name: str, speed: float, seed: int, **settings: object) -> MindrRun:
    """Describes one training with lasting camera errors and the truth-seeing critic.

    Args:
        name: What is learned; the folder of its results.
        speed: Speed cap in m/s.
        seed: Training seed, 0 to 9.
        settings: The fields of ``MindrRun`` that make this group different.
    """
    return MindrRun("F-cam-lasting-sent", CAR, seed, OUT / name, speed=speed, entropy=0.001,
                    tests=TESTS, true_critic=True, **settings)


def small_correction(speed: float, seed: int) -> MindrRun:
    return run("correction_0.2", speed, seed, base=RULE[speed], correction_size=SMALL)


def whole_command(speed: float, seed: int) -> MindrRun:
    return run("whole_less_exploration", speed, seed, init_std=SMALL)


def runs(seeds: Iterable[int]) -> list[MindrRun]:
    """Lists both groups at both speed caps for these training seeds."""
    return [
        group(speed, seed)
        for speed in RULE
        for group in (small_correction, whole_command)
        for seed in seeds
    ]


if __name__ == "__main__":
    run_batch(runs(range(5)), PARALLEL)

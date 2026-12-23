"""The driver for the lab from pictures: the road rule without and with the offset correction."""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import NETWORK
from experiments.camera_chain import ChainTest
from experiments.camera_chain import Condition
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_random_car import CAR
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import NETWORK_SEEDS
from experiments.configs.camera_chain_random_car import network
from experiments.configs.camera_chain_sent_commands import FOUR
from experiments.configs.camera_chain_sent_commands import MIXED
from experiments.configs.correct_delay_aware import RULES
from experiments.pull_estimate import OffsetIntegralPursuit

# Same cars, starts and cameras as logs/chain/delay_aware.
OUT = Path("logs/chain/lab_driver")
SPEEDS = (1.0, 1.5)
RATES = (0.0, 1.0)  # degrees learned per half road width and second; 0 is the plain rule
LIMIT_DEG = 6.0
PARALLEL = 2


def condition(speed: float, rate: float, seed: int) -> Condition:
    """Describes one driver with one camera network; the car itself will use seed 0.

    Args:
        speed: Speed cap in m/s, one of ``SPEEDS``.
        rate: Strength of the offset correction, one of ``RATES``.
        seed: Training seed of the camera network, 0 to 2.
    """
    driver = OffsetIntegralPursuit(RULES[speed], rate, LIMIT_DEG)
    return Condition(f"rate{rate:g}_p{seed}", driver, NETWORK, network(MIXED, seed))


def test(track: str, speed: float) -> ChainTest:
    """Describes all drivers on one track; every car has its own lens and camera mount.

    Args:
        track: Name of an unseen track.
        speed: Speed cap in m/s, one of ``SPEEDS``.
    """
    conditions = tuple(
        condition(speed, rate, seed) for rate in RATES for seed in range(NETWORK_SEEDS)
    )
    out = OUT / f"{speed}"
    return ChainTest(track, CAR, conditions, out, speed=speed, vary_camera=True, arm=FOUR)


if __name__ == "__main__":
    run_chain_tests([test(track, speed) for speed in SPEEDS for track in HELD_OUT], PARALLEL)

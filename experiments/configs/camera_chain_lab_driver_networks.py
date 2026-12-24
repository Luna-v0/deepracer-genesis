"""The driver for the lab from pictures, with other camera networks than the planned one.

Partner of ``camera_chain_lab_driver``: same cars, starts and cameras; only the networks differ.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.camera_chain import ChainTest
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_lab_driver import PARALLEL
from experiments.configs.camera_chain_lab_driver import SPEEDS
from experiments.configs.camera_chain_lab_driver import test
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import NETWORK_SEEDS
from experiments.configs.camera_chain_random_car import network

# Label -> training folder; both read real pictures better than the planned "s4mix/mix_long".
OTHERS = {"wide_longest": "s4longest/wide_longest", "wide_long": "s4wide/wide_long"}
OUT = Path("logs/chain/lab_driver_networks")


def other_test(label: str, track: str, speed: float) -> ChainTest:
    """Describes the test of ``camera_chain_lab_driver`` with other networks.

    Args:
        label: Which networks, a key of ``OTHERS``.
        track: Name of an unseen track.
        speed: Speed cap in m/s, one of ``SPEEDS``.
    """
    before = test(track, speed)
    # The conditions are ordered by network seed inside each strength of the correction.
    conditions = tuple(
        replace(condition, network=network(OTHERS[label], place % NETWORK_SEEDS))
        for place, condition in enumerate(before.conditions)
    )
    return replace(before, conditions=conditions, out=OUT / label / f"{speed}")


if __name__ == "__main__":
    for label in OTHERS:
        tests = [
            other_test(label, track, speed) for speed in SPEEDS for track in HELD_OUT
        ]
        run_chain_tests(tests, PARALLEL)

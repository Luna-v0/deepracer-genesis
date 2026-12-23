"""The rule that knows the delay, driving from pictures at three speeds.

It takes no turn on the GPU: it may run next to a camera training, which leaves the GPU mostly free.
"""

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
from experiments.configs.camera_chain_sent_commands import RULES as PLAIN_RULES
from experiments.configs.correct_delay_aware import RULES as AWARE_RULES

# Same cars, starts and cameras as logs/chain/sent_commands.
OUT = Path("logs/chain/delay_aware")
PARALLEL = 2


def test(track: str, speed: float) -> ChainTest:
    """Describes both rules on one track, with every finished camera network.

    Args:
        track: Name of an unseen track.
        speed: Speed cap in m/s, a key of ``AWARE_RULES``.
    """
    drivers = {"plain": PLAIN_RULES[speed], "aware": AWARE_RULES[speed]}
    conditions = tuple(
        Condition(f"{name}_p{seed}", rule, NETWORK, network(MIXED, seed))
        for name, rule in drivers.items()
        for seed in range(NETWORK_SEEDS)
    )
    out = OUT / f"{speed}"
    return ChainTest(track, CAR, conditions, out, speed=speed, vary_camera=True, arm=FOUR)


if __name__ == "__main__":
    run_chain_tests([test(track, speed) for speed in AWARE_RULES for track in HELD_OUT], PARALLEL)

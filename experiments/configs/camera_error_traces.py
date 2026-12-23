"""Where does the camera network go wrong while driving at 1.0 and 1.5 m/s?"""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import NETWORK
from experiments.camera_chain import ChainTest
from experiments.camera_chain import Condition
from experiments.camera_chain import gpu_turn
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_random_car import CAR
from experiments.configs.camera_chain_random_car import GPU_LOCK
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import NETWORK_SEEDS
from experiments.configs.camera_chain_random_car import PARALLEL
from experiments.configs.camera_chain_random_car import network
from experiments.configs.camera_chain_true_critic import POLICIES

OUT = Path("logs/chain/error_traces")
# Both trained for 15k steps: only simulator colours, or mixed with the real room's look.
NETWORKS = {"plainlong": "s4long/base_long", "mixed": "s4mix/mix_long"}


def conditions(speed: float) -> tuple[Condition, ...]:
    """Lists each policy seed with both networks.

    Args:
        speed: Speed cap in m/s, a key of ``POLICIES``.
    """
    return tuple(
        Condition(
            f"{label}_p{seed}",
            POLICIES[speed] / f"F-cam-noisy_allDRwidedelay_{speed}_s{seed}" / "model.pt",
            NETWORK,
            network(folder, seed % NETWORK_SEEDS),
        )
        for seed in range(5)
        for label, folder in NETWORKS.items()
    )


# The same camera on every car here; logs/chain/true_critic has the varied one.
TESTS = [
    ChainTest(track, CAR, conditions(speed), OUT / f"{speed}", speed=speed, trace=True)
    for speed in POLICIES
    for track in HELD_OUT
]

if __name__ == "__main__":
    with gpu_turn(GPU_LOCK):
        run_chain_tests(TESTS, PARALLEL)

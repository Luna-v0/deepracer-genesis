"""How well do the policies from the truth-seeing critic drive from pictures, at 1.0 and 1.5 m/s?"""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import NETWORK
from experiments.camera_chain import NOISY
from experiments.camera_chain import TRUE
from experiments.camera_chain import ChainTest
from experiments.camera_chain import Condition
from experiments.camera_chain import gpu_turn
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_random_car import CAR
from experiments.configs.camera_chain_random_car import GPU_LOCK
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import NETWORK_SEEDS
from experiments.configs.camera_chain_random_car import NETWORKS
from experiments.configs.camera_chain_random_car import PARALLEL
from experiments.configs.camera_chain_random_car import network

OUT = Path("logs/chain/true_critic")
# Speed cap in m/s -> folder of the policies trained with it.
POLICIES = {1.0: Path("logs/mindr14"), 1.5: Path("logs/mindr16")}


def conditions(speed: float) -> tuple[Condition, ...]:
    """Lists each policy seed with true, noisy and network inputs.

    Args:
        speed: Speed cap in m/s, a key of ``POLICIES``.
    """
    rows = []
    for seed in range(5):
        policy = POLICIES[speed] / f"F-cam-noisy_allDRwidedelay_{speed}_s{seed}" / "model.pt"
        camera = network(NETWORKS["mixed"], seed % NETWORK_SEEDS)
        rows.append(Condition(f"true_p{seed}", policy, TRUE))
        rows.append(Condition(f"noisy_p{seed}", policy, NOISY))
        rows.append(Condition(f"mixed_p{seed}", policy, NETWORK, camera))
    return tuple(rows)


# Every car has its own lens and mount, as in logs/chain/varied_camera (the partner at 1.0 m/s).
TESTS = [
    ChainTest(track, CAR, conditions(speed), OUT / f"{speed}", speed=speed, vary_camera=True)
    for speed in POLICIES
    for track in HELD_OUT
]

if __name__ == "__main__":
    with gpu_turn(GPU_LOCK):
        run_chain_tests(TESTS, PARALLEL)

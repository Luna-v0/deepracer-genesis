"""Can the policy drive when the camera network also reads the speed?"""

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
from experiments.configs.camera_chain_random_car import PARALLEL
from experiments.configs.camera_chain_random_car import network

OUT = Path("logs/chain/network_speed")
# Copies of LCC's logs/mindr12: trained with 15 % speed noise and 7.5 % bias.
POLICIES = Path("logs/chain/policies")
SPEED_NETWORK = "s4speed/speed_long"


def conditions() -> tuple[Condition, ...]:
    """Lists each policy seed with true, noisy and network inputs, speed included."""
    rows = []
    for seed in range(5):
        policy = POLICIES / f"F-cam-speed_allDRwidedelay_1.0_s{seed}" / "model.pt"
        camera = network(SPEED_NETWORK, seed % NETWORK_SEEDS)
        rows.append(Condition(f"true_p{seed}", policy, TRUE))
        rows.append(Condition(f"noisy_p{seed}", policy, NOISY))
        rows.append(Condition(f"mixed_p{seed}", policy, NETWORK, camera))
    return tuple(rows)


if __name__ == "__main__":
    with gpu_turn(GPU_LOCK):
        tests = [
            ChainTest(track, CAR, conditions(), OUT, arm="F-cam-speed") for track in HELD_OUT
        ]
        run_chain_tests(tests, PARALLEL)

"""Speed from the camera network, with a different lens and mount on every car.

The fair partner of the 1.0 m/s part of ``camera_chain_true_critic``.
"""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import ChainTest
from experiments.camera_chain import gpu_turn
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_network_speed import conditions
from experiments.configs.camera_chain_random_car import CAR
from experiments.configs.camera_chain_random_car import GPU_LOCK
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import PARALLEL

OUT = Path("logs/chain/network_speed_varied")
TESTS = [
    ChainTest(track, CAR, conditions(), OUT, vary_camera=True, arm="F-cam-speed")
    for track in HELD_OUT
]

if __name__ == "__main__":
    with gpu_turn(GPU_LOCK):
        run_chain_tests(TESTS, PARALLEL)

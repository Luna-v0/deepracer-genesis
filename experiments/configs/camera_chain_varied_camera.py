"""Does the camera network still drive when every car's lens and mount differ a little?"""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import ChainTest
from experiments.camera_chain import gpu_turn
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_random_car import CAR
from experiments.configs.camera_chain_random_car import GPU_LOCK
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import PARALLEL
from experiments.configs.camera_chain_random_car import conditions

OUT = Path("logs/chain/varied_camera")

if __name__ == "__main__":
    tests = [ChainTest(track, CAR, conditions(), OUT, vary_camera=True) for track in HELD_OUT]
    with gpu_turn(GPU_LOCK):
        run_chain_tests(tests, PARALLEL)

"""Pure pursuit with a small learned correction, driving from pictures."""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import NETWORK
from experiments.camera_chain import ChainTest
from experiments.camera_chain import Condition
from experiments.camera_chain import gpu_turn
from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_fixes import EDGE
from experiments.configs.camera_chain_fixes import MIXED
from experiments.configs.camera_chain_fixes import PURSUIT
from experiments.configs.camera_chain_random_car import CAR
from experiments.configs.camera_chain_random_car import GPU_LOCK
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.configs.camera_chain_random_car import NETWORK_SEEDS
from experiments.configs.camera_chain_random_car import PARALLEL
from experiments.configs.camera_chain_random_car import network
from experiments.configs.correct_pure_pursuit_smaller import CORRECTION_SIZE

# Same cars, starts and cameras as logs/chain/fixes, so the scores can be compared.
OUT = Path("logs/chain/small_correction")
POLICIES = "logs/mindr32/F-cam-lasting"


def conditions(speed: float) -> tuple[Condition, ...]:
    """Lists the five policies of one speed cap with both networks.

    Args:
        speed: Speed cap in m/s, a key of ``PURSUIT``.
    """
    return tuple(
        Condition(
            f"small-{folder.split('/')[-1]}_p{seed}",
            Path(f"{POLICIES}_allDRwidedelay_{speed}_s{seed}/model.pt"),
            NETWORK,
            network(folder, seed % NETWORK_SEEDS),
            PURSUIT[speed],
            CORRECTION_SIZE,
        )
        for seed in range(5)
        for folder in (MIXED, EDGE)
    )


if __name__ == "__main__":
    tests = [
        ChainTest(track, CAR, conditions(speed), OUT / f"{speed}", speed=speed, vary_camera=True)
        for speed in (1.5, 1.0)
        for track in HELD_OUT
    ]
    with gpu_turn(GPU_LOCK):
        run_chain_tests(tests, PARALLEL)

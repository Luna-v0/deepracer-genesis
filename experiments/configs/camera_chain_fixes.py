"""Which fix for the blind spot drives best from pictures: the policy, the network or both?"""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import NETWORK
from experiments.camera_chain import NOISY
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
from experiments.pure_pursuit import PurePursuit

OUT = Path("logs/chain/fixes")
MIXED, EDGE = "s4mix/mix_long", "s4edge/edge_long"  # EDGE also saw the outer edge of bends
# Speed cap -> (training errors of the policy, where its five seeds are, networks to try).
# "single" (a new error every step) with MIXED is already in logs/chain/true_critic.
POLICIES = {
    1.0: (
        ("single", "logs/mindr14/F-cam-noisy", (EDGE,)),
        ("blind", "logs/mindr25/F-cam-blind", (EDGE,)),
    ),
    1.5: (
        ("single", "logs/mindr16/F-cam-noisy", (EDGE,)),
        ("lasting", "logs/mindr24/F-cam-lasting", (MIXED, EDGE)),
        ("blind", "logs/mindr25/F-cam-blind", (MIXED, EDGE)),
    ),
}
# Tuned on the training tracks with camera-sized errors, logs/pure_pursuit and logs/pure_pursuit_finer.
PURSUIT = {1.0: PurePursuit(waypoint=1, gain=1.5), 1.5: PurePursuit(waypoint=1, gain=1.25)}

# Policies that only correct pure pursuit, trained with lasting errors.
CORRECTIONS = "logs/mindr28/F-cam-lasting"


def corrections(speed: float, seed: int) -> list[Condition]:
    """Lists the corrected pure pursuit of one training seed with both networks.

    Args:
        speed: Speed cap in m/s, a key of ``PURSUIT``.
        seed: Training seed, 0 to 4.
    """
    policy = Path(f"{CORRECTIONS}_allDRwidedelay_{speed}_s{seed}/model.pt")
    return [
        Condition(f"correction-{folder.split('/')[-1]}_p{seed}", policy, NETWORK,
                  network(folder, seed % NETWORK_SEEDS), PURSUIT[speed])
        for folder in (MIXED, EDGE)
    ]


def learned(speed: float, seed: int) -> list[Condition]:
    """Lists the policies of one training seed with their networks.

    Args:
        speed: Speed cap in m/s, a key of ``POLICIES``.
        seed: Training seed, 0 to 4.
    """
    return [
        Condition(
            f"{errors}-{folder.split('/')[-1]}_p{seed}",
            Path(f"{stem}_allDRwidedelay_{speed}_s{seed}/model.pt"),
            NETWORK,
            network(folder, seed % NETWORK_SEEDS),
        )
        for errors, stem, folders in POLICIES[speed]
        for folder in folders
    ]


def pursuit(speed: float) -> list[Condition]:
    """Lists pure pursuit with training errors and with every trained network.

    Args:
        speed: Speed cap in m/s, a key of ``PURSUIT``.
    """
    driver = PURSUIT[speed]
    return [Condition("pursuit-noisy_p0", driver, NOISY)] + [
        Condition(f"pursuit-{folder.split('/')[-1]}_p{seed}", driver, NETWORK, network(folder, seed))
        for folder in (MIXED, EDGE)
        for seed in range(NETWORK_SEEDS)
    ]


def conditions(speed: float) -> tuple[Condition, ...]:
    """Lists everything that drives at one speed cap."""
    trained = (
        row
        for seed in range(5)
        for row in (*learned(speed, seed), *corrections(speed, seed))
    )
    return (*pursuit(speed), *trained)


if __name__ == "__main__":
    with gpu_turn(GPU_LOCK):
        # Inside the turn, because the edge networks finish training just before it.
        tests = [
            ChainTest(track, CAR, conditions(speed), OUT / f"{speed}", speed=speed,
                      vary_camera=True)
            for speed in POLICIES
            for track in HELD_OUT
        ]
        run_chain_tests(tests, PARALLEL)

"""Policies that remember the commands they sent, driving from pictures."""

from __future__ import annotations

from collections.abc import Callable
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
from experiments.configs.retrain_sent_commands import RULE
from experiments.configs.retrain_sent_commands import SMALL
from experiments.configs.sent_commands_faster import RULE as FAST_RULE
from experiments.configs.sent_commands_faster import SPEED as FAST

# Same cars, starts and cameras as logs/chain/fixes.
OUT = Path("logs/chain/sent_commands")
MIXED, WIDE = "s4mix/mix_long", "s4wide/wide_long"  # WIDE also saw other lenses and mounts
TWO, FOUR = "F-cam-lasting-sent", "F-cam-lasting-sent4"  # remembered commands
RULES = RULE | {FAST: FAST_RULE}


def folder(arm: str, speed: float) -> str:
    """Finds the experiment that trained these policies.

    Args:
        arm: ``TWO`` or ``FOUR``.
        speed: Speed cap in m/s, a key of ``RULES``.
    """
    if speed == FAST:
        return "logs/mindr39"
    return "logs/mindr37" if arm == TWO else "logs/mindr38"


def rule(speed: float) -> list[Condition]:
    """Lists pure pursuit with every finished network.

    Args:
        speed: Speed cap in m/s, a key of ``RULES``.
    """
    cameras = [(f"mixed_p{seed}", network(MIXED, seed)) for seed in range(NETWORK_SEEDS)]
    cameras.append(("wide_p0", network(WIDE, 0)))
    return [Condition(f"rule-{name}", RULES[speed], NETWORK, camera) for name, camera in cameras]


def correction(arm: str, speed: float, seed: int) -> Condition:
    """Describes the rule with its small learned correction.

    Args:
        arm: ``TWO`` or ``FOUR``.
        speed: Speed cap in m/s, a key of ``RULES``.
        seed: Training seed, 0 to 4.
    """
    policy = Path(f"{folder(arm, speed)}/correction_0.2/{arm}_{CAR}_{speed}_s{seed}/model.pt")
    camera = network(MIXED, seed % NETWORK_SEEDS)
    return Condition(f"correction_p{seed}", policy, NETWORK, camera, RULES[speed], SMALL)


def whole(arm: str, speed: float, seed: int) -> Condition:
    """Describes the policy that learned the whole command; same arguments as ``correction``."""
    policy = Path(f"{folder(arm, speed)}/whole_less_exploration/{arm}_{CAR}_{speed}_s{seed}/model.pt")
    return Condition(f"whole_p{seed}", policy, NETWORK, network(MIXED, seed % NETWORK_SEEDS))


def tests(
    arm: str,
    speed: float,
    kinds: tuple[Callable[[str, float, int], Condition], ...],
    others: tuple[Condition, ...] = (),
) -> list[ChainTest]:
    """Lists one test per unseen track, with a different camera on every car.

    Args:
        arm: ``TWO`` or ``FOUR``.
        speed: Speed cap in m/s, a key of ``RULES``.
        kinds: What was learned: ``correction``, ``whole`` or both.
        others: More drivers for the same cars.
    """
    learned = tuple(kind(arm, speed, seed) for kind in kinds for seed in range(5))
    out = OUT / f"{arm}_{speed}"
    return [
        ChainTest(track, CAR, (*others, *learned), out, speed=speed, vary_camera=True, arm=arm)
        for track in HELD_OUT
    ]


if __name__ == "__main__":
    with gpu_turn(GPU_LOCK):
        everything = [
            *tests(FOUR, 1.5, (correction, whole), tuple(rule(1.5))),
            *tests(TWO, 1.0, (correction,), tuple(rule(1.0))),
            *tests(TWO, 1.5, (correction, whole)),
        ]
        run_chain_tests(everything, PARALLEL)

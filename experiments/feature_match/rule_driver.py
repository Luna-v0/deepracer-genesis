"""The simple rule as a second driver: it steers by the values of the set ``core`` only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from itertools import product
from json import dumps
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from experiments.camera_motion_features import register
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import SENT_COMMANDS
from experiments.feature_match.road_values import CORE
from experiments.feature_match.road_values import in_units
from experiments.mindr_train import CLEAN
from experiments.mindr_train import TESTS
from experiments.pull_estimate import OffsetIntegralPursuit
from experiments.pure_pursuit import POINT_SCALE_M
from experiments.pure_pursuit import ROAD_COLUMNS
from experiments.shared_tests import drive_copies
from experiments.waypoint_policy_features import POINTS
from experiments.waypoint_policy_features import CameraFeatures

if TYPE_CHECKING:
    from experiments.mindr_train import MindrRun

AIM = 1  # the rule's number for the road point 1.0 m ahead
OFFSET_SCALE_M = 0.5  # how the rule's own inputs scale the sideways offset
GAINS = (1.0, 1.25, 1.5, 1.75)
DELAYS_S = (0.0, 0.12, 0.18, 0.24)
RATES = (0.0, 2.0)  # degrees of pull learned per half metre of offset and second; 0 is no learning
LARGEST_PULL_DEG = 6.0
TUNED_ON, REPORTED_ON = "train_fresh", "held_fresh"


def rule_settings(speed: float) -> list[OffsetIntegralPursuit]:
    """Lists the settings that are tried on the training tracks.

    Args:
        speed: Speed cap in m/s, which the rule takes for the car's speed.
    """
    return [
        OffsetIntegralPursuit(DelayAwarePursuit(AIM, gain, speed, delay), rate, LARGEST_PULL_DEG)
        for gain, delay, rate in product(GAINS, DELAYS_S, RATES)
    ]


def rule_inputs(state: torch.Tensor) -> TensorDict:
    """Puts the values of ``core`` and the sent commands where the rule looks for them.

    Args:
        state: ``(cars, 11)`` from ``RoadSetFeatures`` with the set ``core``.
    """
    offset, forward, left = in_units(state[:, : len(CORE)], CORE).unbind(1)
    commands = COMMAND_SIZE * SENT_COMMANDS
    first_x = CameraFeatures.road_dim + commands
    seen = state.new_zeros((len(state), first_x + ROAD_COLUMNS))
    seen[:, 0] = offset / OFFSET_SCALE_M
    seen[:, CameraFeatures.road_dim : first_x] = state[:, len(CORE) :]
    seen[:, first_x + AIM] = forward / POINT_SCALE_M
    seen[:, first_x + POINTS + AIM] = left / POINT_SCALE_M
    return TensorDict({"state": seen}, batch_size=len(state))


@dataclass
class CoreRule:
    """One setting of the rule as a driver of all cars, for example from pictures.

    Attributes:
        rule: The setting; it remembers the pull of the cars it has driven.
    """

    rule: OffsetIntegralPursuit

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        return self.rule(rule_inputs(observations["state"]))


class RuleDrivers:
    """Lets each setting of the rule drive its own copy of the cars.

    Attributes:
        rules: The settings, without memories of other cars.
        cars: ``(settings, cars)`` numbers of the cars that each one drives.
    """

    def __init__(self, rules: Sequence[OffsetIntegralPursuit], cars: torch.Tensor) -> None:
        self.rules = [rule.fresh() for rule in rules]
        self.cars = cars

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        state = observations["state"]
        commands = state.new_empty((len(state), COMMAND_SIZE))
        for rule, own in zip(self.rules, self.cars, strict=True):
            commands[own] = rule(rule_inputs(state[own]))
        return commands


def tune_and_drive(run: MindrRun, folder: Path) -> str:
    """Picks the best setting on the training tracks and drives the unseen ones with it.

    Args:
        run: Car, speed and inputs; its arm is "core-..." and nothing is trained.
        folder: Receives ``result.json`` with the same facts as a policy's, and ``rule.json``.

    Returns:
        One line with the result.
    """
    register()
    rules = rule_settings(run.speed)
    tuning = drive_rules(run, TUNED_ON, rules)
    shares = [clean_share(laps) for laps in tuning]
    best = shares.index(max(shares))
    (unseen,) = drive_rules(run, REPORTED_ON, [rules[best]])
    folder.mkdir(parents=True, exist_ok=True)
    tried = {repr(rule): share for rule, share in zip(rules, shares, strict=True)}
    (folder / "rule.json").write_text(dumps({"best": repr(rules[best]), "tried": tried}, indent=1))
    (folder / "result.json").write_text(dumps({TUNED_ON: tuning[best], REPORTED_ON: unseen}))
    return f"{folder.name}: training {shares[best]:.3f} unseen {clean_share(unseen):.3f}"


def drive_rules(run: MindrRun, test: str, rules: Sequence[OffsetIntegralPursuit]) -> list[dict]:
    """Drives one first lap per car with every setting.

    Args:
        run: Car, speed and inputs.
        test: Which cars drive where, a key of ``TESTS``.
        rules: The settings.
    """

    def driver(cars: torch.Tensor) -> RuleDrivers:
        return RuleDrivers(rules, cars)

    return drive_copies(replace(run, base=None), TESTS[test], len(rules), driver)


def clean_share(laps: dict) -> float:
    """Counts the share of clean laps in one result of ``drive_copies``."""
    ends = laps["terminal"]
    return ends.count(CLEAN) / len(ends)

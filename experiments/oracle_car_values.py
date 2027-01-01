"""Drives saved oracles while the car's values among their inputs are true or wrong.

If wrong values change nothing, the oracle does not use them. All ways drive in one simulator, so
each lap has a twin with the same car, start and road.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from experiments.mindr_train import TESTS
from experiments.shared_tests import drive_copies
from experiments.waypoint_policy_features import FEATURE_ARMS

if TYPE_CHECKING:
    from tensordict import TensorDict

    from experiments.mindr_train import MindrRun
    from experiments.stacked_ppo import StackedNetwork

ARM = "oracle"
# The last inputs are pull/5, left gain-1, right gain-1, full-throttle speed-2.2, half width/0.5.
CAR_COLUMNS = slice(-5, -1)
MIDDLES = (0.3, 0.0, 0.0, 0.0)  # middle of the ranges in the training: pull 1.5 degrees
TRUE, MIDDLE, SWAPPED = "true", "middle", "swapped"
SWAP_SEED = 20261226


def partners(cars: int) -> torch.Tensor:
    """Chooses for every car another car, whose values it gets; nobody keeps its own.

    Args:
        cars: How many cars there are.
    """
    order = torch.randperm(cars, generator=torch.Generator().manual_seed(SWAP_SEED))
    chosen = torch.empty_like(order)
    chosen[order] = order.roll(1)
    return chosen


def given_values(way: str, true: torch.Tensor) -> torch.Tensor:
    """Makes the car values that the oracles are told.

    Args:
        way: ``TRUE``, ``MIDDLE`` or ``SWAPPED``.
        true: ``(policies, cars, 4)`` true values, scaled as in the inputs.
    """
    if way == MIDDLE:
        return true.new_tensor(MIDDLES).expand_as(true)
    if way == SWAPPED:
        return true[:, partners(true.shape[1]).to(true.device)]
    return true


class ToldOracles:
    """Lets each oracle drive one copy of the cars per way.

    Attributes:
        networks: The oracles.
        ways: What each group of copies is told about its cars.
        groups: ``(ways, policies, cars)`` numbers of the simulator's cars.
        told: ``(all cars, 4)`` values from the start on, or None before the first decision. They
            stay for the whole lap, also when a swap partner has already started again.
    """

    def __init__(
        self, networks: StackedNetwork, ways: Sequence[str], cars: torch.Tensor
    ) -> None:
        self.networks = networks
        self.ways = ways
        self.groups = cars.view(len(ways), len(networks.models), -1)
        self.told: torch.Tensor | None = None

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        seen = self.networks.inputs(observations).clone()
        if self.told is None:
            self.told = self._told_at_start(seen[:, CAR_COLUMNS])
        seen[:, CAR_COLUMNS] = self.told
        outputs = [self.networks(seen[cars]) for cars in self.groups]
        commands = seen.new_empty((len(seen), outputs[0].shape[-1]))
        for cars, output in zip(self.groups, outputs, strict=True):
            commands[cars] = output
        return commands

    def _told_at_start(self, true: torch.Tensor) -> torch.Tensor:
        told = true.clone()
        for way, cars in zip(self.ways, self.groups, strict=True):
            told[cars] = given_values(way, true[cars])
        return told


def drive_told(
    run: MindrRun, test: str, networks: StackedNetwork, ways: Sequence[str]
) -> dict[str, list[dict]]:
    """Drives one first lap per car, oracle and way.

    Args:
        run: Car and speed limit.
        test: Which cars drive where, a key of ``TESTS``.
        networks: The oracles.
        ways: What the oracles are told, for example ``(TRUE, MIDDLE)``.

    Returns:
        For each way one result per oracle, as ``drive_copies`` gives them.

    Raises:
        ValueError: If the run's inputs are not those of the oracle.
    """
    if run.arm != ARM or FEATURE_ARMS[ARM].extra[-1] != "half_width/0.5":
        raise ValueError("The columns of the car values are only known for the oracle's inputs")
    count = len(networks.models)

    def driver(cars: torch.Tensor) -> ToldOracles:
        return ToldOracles(networks, ways, cars)

    laps = drive_copies(replace(run, base=None), TESTS[test], count * len(ways), driver)
    return {way: laps[place * count : (place + 1) * count] for place, way in enumerate(ways)}

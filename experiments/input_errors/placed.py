"""Recorded reading errors that come where the road bends as it did in the recording.

A car replays a recording moment after moment. When the road ahead of it bends by another range
than in the recording, it goes on at a random moment that fits; a run of gross mistakes that has
begun is first played to its end.
"""

from __future__ import annotations

from functools import partial
from math import pi
from pathlib import Path

import numpy as np
import torch

from experiments.camera_motion_features import MOTION_ARMS
from experiments.feature_match.errors import NoErrors
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import Inputs
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.feature_match.road_values import HEADING
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import SETS
from experiments.feature_match.road_values import scaled
from experiments.input_errors.settings import GROUPS
from experiments.input_errors.settings import MISTAKES
from experiments.input_errors.settings import TURN_LIMITS
from experiments.input_errors.settings import VALUES

STRAIGHT = len(TURN_LIMITS)  # number of the range without a bend; below it right, above it left
RANGES = 2 * STRAIGHT + 1


def turn_range(values: torch.Tensor) -> torch.Tensor:
    """Finds how much and to which side the road turns over the next 2 m.

    Args:
        values: ``(cars, len(NAMES))`` exact road values in metres and radians.

    Returns:
        ``(cars,)`` a number from 0, over 90 degrees to the right, to 8, the same to the left.
    """
    left_1, left_2, forward_1, forward_2, heading = (
        values[:, NAMES.index(name)]
        for name in ("left_1.5m", "left_2.0m", "forward_1.5m", "forward_2.0m", HEADING)
    )
    turn = torch.atan2(left_2 - left_1, forward_2 - forward_1) + heading  # the road is at -heading
    degrees = torch.rad2deg(torch.remainder(turn + pi, 2 * pi) - pi)
    size = torch.bucketize(degrees.abs(), degrees.new_tensor(TURN_LIMITS), right=True)
    return STRAIGHT + size * degrees.sign().long()


class PlacedErrors(NoErrors):
    """Replays recorded errors by the bend of the road; see the top of this file.

    Attributes:
        recorded: ``(moments, len(NAMES))`` errors, the moments of a drive in a row.
        ends: ``(moments,)`` True at the last moment of each drive.
        ranges: ``(moments,)`` the road's ``turn_range`` at every moment.
        gross: ``(moments,)`` True in a run of gross mistakes, with its margin.
        targets: Moments where a car may go on, sorted by range: good ones and starts of runs.
        first: ``(RANGES,)`` where the moments of a range begin in ``targets``.
        count: ``(RANGES,)`` how many they are.
        place: ``(cars,)`` which moment each car is at.
        lost: ``(cars,)`` cars that need a new place: at a start, or after the end of a drive.
    """

    def __init__(self, cars: int, device: torch.device, *, file: Path) -> None:
        """Loads the errors.

        Args:
            cars: Number of cars.
            device: Where to calculate.
            file: From ``mistakes.write_errors``.

        Raises:
            ValueError: If a range has no moment.
        """
        super().__init__(cars, device)
        with np.load(file) as saved:
            self.recorded, self.ends, self.ranges, self.gross, starts = (
                torch.tensor(saved[name], device=device)
                for name in ("errors", "ends", "ranges", "gross", "starts")
            )
        allowed = starts.nonzero().flatten()
        self.targets = allowed[self.ranges[allowed].argsort(stable=True)]
        self.count = torch.bincount(self.ranges[allowed], minlength=RANGES)
        if (self.count == 0).any():
            raise ValueError(f"{file} has no moment for a range: {self.count.tolist()}")
        self.first = self.count.cumsum(0) - self.count
        self.place = torch.zeros(cars, dtype=torch.long, device=device)
        self.lost = torch.ones(cars, dtype=torch.bool, device=device)

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        self.lost[cars] = True

    def advance(self, cars: torch.Tensor, random: torch.Generator) -> None:
        ended = self.ends[self.place[cars]]
        self.lost[cars] |= ended
        self.place[cars] += (~ended).long()

    def follow(self, ranges: torch.Tensor, random: torch.Generator) -> None:
        """Moves cars whose road does not fit to a moment that does, and reads the errors.

        Args:
            ranges: ``(cars,)`` the ``turn_range`` of every car's road now.
            random: The simulator's source of random numbers.
        """
        fits = (self.ranges[self.place] == ranges) | self.gross[self.place]
        share = torch.rand(len(ranges), device=ranges.device, generator=random)
        chosen = self.first[ranges] + (share * self.count[ranges]).long()
        self.place = torch.where(fits & ~self.lost, self.place, self.targets[chosen])
        self.lost[:] = False
        self.now = self.recorded[self.place]


class PlacedFeatures(RoadSetFeatures):
    """``RoadSetFeatures`` whose errors know how the road bends."""

    def compute(self) -> torch.Tensor:
        exact = self.exact()
        self._next_decision()
        if self.env._obs_noise_gen is not None:  # it is missing while the simulator is being built
            self.added.follow(turn_range(exact), self.env._obs_noise_gen)
        seen = scaled(exact + self.added.now)[:, self.columns]
        return torch.cat((seen, self.sent), dim=1)


def mistake_kind(group: int) -> str:
    """Names the errors that hold nothing from one group of tracks and its network.

    Args:
        group: From ``GROUPS``.
    """
    return f"mistakes-not-{group}"


def mistake_file(group: int) -> Path:
    """Names their file."""
    return MISTAKES / f"errors/{mistake_kind(group)}.npz"


# Makes the inputs valid, also in a new process that imports this module.
for _group in GROUPS:
    _arm = f"{VALUES}-{mistake_kind(_group)}"
    INPUTS[_arm] = Inputs(SETS[VALUES], partial(PlacedErrors, file=mistake_file(_group)))
    MOTION_ARMS[_arm] = PlacedFeatures

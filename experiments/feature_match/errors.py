"""What goes wrong when a camera reads the road: errors that are added to the exact values.

All values of one moment get their errors together, also those that a set does not use, so
policies with other sets but the same seed meet the same errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt
from pathlib import Path

import numpy as np
import torch

from experiments.camera_lasting_errors import CORRELATION
from experiments.camera_lasting_errors import ERROR_STD
from experiments.camera_lasting_errors import KEPT_PER_STEP
from experiments.feature_match.road_values import HALF_WIDTH
from experiments.feature_match.road_values import HEADING
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import OFFSET
from experiments.feature_match.road_values import SPEED
from experiments.feature_match.road_values import columns
from experiments.feature_match.settings import REPLAYED_ERRORS

# The values of ``ERROR_STD`` and ``CORRELATION``, in their order.
MEASURED = ("left_0.5m", "left_1.0m", "left_1.5m", "left_2.0m", OFFSET, HEADING)
SPEED_ERROR_MPS = 0.25  # reading the speed without sensors
# The width comes from the same two road edges as the offset, so its error is about as large.
# Second reason: 1.5 cm of camera height is 11 % of all distances, up to 6 cm of 0.53 m.
HALF_WIDTH_ERROR_M = 0.05
LAP_SHARE = 0.5  # size of the constant error of a lap, as a share of the changing error
# Standard deviation of every error, today's simple errors. The distances to the front have
# none: the old measurement did not keep them.
SIMPLE_SIZES = {
    **dict(zip(MEASURED, ERROR_STD, strict=True)),
    SPEED: SPEED_ERROR_MPS,
    HALF_WIDTH: HALF_WIDTH_ERROR_M,
}
# As far off as the network's road points were from the yellow dashes on real pictures: on
# average 10, 15.5, 26 and 45 cm; the standard deviation of normal errors is 1.25 times that.
# The offset is taken as wrong as the nearest point. A heading that is wrong by 0.28 rad moves
# the point 2 m ahead by its 0.56 m. Speed and width were not measured: as in the simple errors.
REAL_SIZES = {
    **SIMPLE_SIZES,
    "left_0.5m": 0.125,
    "left_1.0m": 0.194,
    "left_1.5m": 0.325,
    "left_2.0m": 0.56,
    OFFSET: 0.125,
    HEADING: 0.28,
}


class NoErrors:
    """Exact values.

    Attributes:
        now: ``(cars, len(VALUES))`` the errors at this moment in metres, radians and m/s.
    """

    def __init__(self, cars: int, device: torch.device) -> None:
        self.now = torch.zeros((cars, len(NAMES)), device=device)

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        """Draws new errors for cars that start a lap.

        Args:
            cars: Numbers of these cars.
            random: The simulator's source of random numbers.
        """

    def advance(self, cars: torch.Tensor, random: torch.Generator) -> None:
        """Moves the errors of some cars on by one decision, 0.07 s.

        Args:
            cars: Numbers of these cars.
            random: The simulator's source of random numbers.
        """


class LastingErrors(NoErrors):
    """The errors of ``camera_lasting_errors``, with the speed and the width added.

    They fade over about five decisions, and a smaller part stays constant for the lap.

    Attributes:
        sizes: Standard deviation of every value's whole error; a value without one is exact.
        size: Size of the changing part of every value's error, in the value's unit.
        mix: Turns independent draws into errors that belong together as measured.
        fading: ``(cars, len(VALUES))`` the changing part, in units of ``size``.
        constant: ``(cars, len(VALUES))`` the constant part, in the value's unit.
    """

    sizes = SIMPLE_SIZES

    def __init__(self, cars: int, device: torch.device) -> None:
        super().__init__(cars, device)
        together = torch.eye(len(NAMES), device=device)
        measured = torch.tensor(columns(MEASURED), device=device)
        together[measured[:, None], measured] = torch.tensor(CORRELATION, device=device)
        self.mix = torch.linalg.cholesky(together)
        whole = torch.tensor([self.sizes.get(name, 0.0) for name in NAMES], device=device)
        self.size = whole / sqrt(1 + LAP_SHARE**2)
        self.fading = torch.zeros_like(self.now)
        self.constant = torch.zeros_like(self.now)

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        self.constant[cars] = self._draw(cars, random) * self.size * LAP_SHARE
        self.fading[cars] = self._draw(cars, random) @ self.mix.T
        self._add_up()

    def advance(self, cars: torch.Tensor, random: torch.Generator) -> None:
        fresh = self._draw(cars, random) @ self.mix.T
        kept = KEPT_PER_STEP * self.fading[cars]
        self.fading[cars] = kept + sqrt(1 - KEPT_PER_STEP**2) * fresh
        self._add_up()

    def _draw(self, cars: torch.Tensor, random: torch.Generator) -> torch.Tensor:
        shape = (len(cars), len(NAMES))
        return torch.randn(shape, device=self.now.device, generator=random)

    def _add_up(self) -> None:
        self.now = self.fading * self.size + self.constant


class RealSizeErrors(LastingErrors):
    """The same, as large as measured on real pictures; for tests only."""

    sizes = REAL_SIZES


class RecordedErrors(NoErrors):
    """Replays errors that the network made while driving, moment after moment.

    A car starts somewhere in a recorded drive; when the drive ends, it goes to another one.

    Attributes:
        recorded: ``(moments, len(VALUES))`` errors, the moments of a drive in a row.
        ends: ``(moments,)`` True at the last moment of each drive.
        place: ``(cars,)`` which moment each car is at.
    """

    def __init__(
        self,
        cars: int,
        device: torch.device,
        file: Path = REPLAYED_ERRORS,
        needed: Sequence[str] = NAMES,
    ) -> None:
        """Loads the recorded errors.

        Args:
            cars: Number of cars.
            device: Where to calculate.
            file: ``.npz`` file from ``join_drives``.
            needed: The values that the policy reads; the network must have read all of them.

        Raises:
            ValueError: If the file has other values, or no errors of a needed one.
        """
        super().__init__(cars, device)
        with np.load(file) as saved:
            if tuple(saved["names"]) != NAMES:
                raise ValueError(f"{file} holds other values: {saved['names']}")
            self.recorded = torch.tensor(saved["errors"], dtype=torch.float32, device=device)
            self.ends = torch.tensor(saved["ends"], dtype=torch.bool, device=device)
        complete = self.recorded.isfinite().all(dim=0).tolist()
        missing = [name for name in needed if not complete[NAMES.index(name)]]
        if missing:
            raise ValueError(f"{file} has no errors of {missing}")
        self.place = torch.zeros(cars, dtype=torch.long, device=device)

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        self.place[cars] = self._anywhere(cars, random)
        self.now[cars] = self.recorded[self.place[cars]]

    def advance(self, cars: torch.Tensor, random: torch.Generator) -> None:
        place = self.place[cars]
        self.place[cars] = torch.where(self.ends[place], self._anywhere(cars, random), place + 1)
        self.now[cars] = self.recorded[self.place[cars]]

    def _anywhere(self, cars: torch.Tensor, random: torch.Generator) -> torch.Tensor:
        moments = len(self.recorded)
        return torch.randint(moments, (len(cars),), device=self.now.device, generator=random)

"""Gaussian errors on the road values, for training and driving."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.camera_motion_features import MOTION_ARMS
from experiments.feature_match.errors import NoErrors
from experiments.feature_match.errors import RecordedErrors
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import Inputs
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.feature_match.road_values import SETS
from experiments.input_errors.settings import FULL_ERRORS
from experiments.input_errors.settings import GROSS_FORMS
from experiments.input_errors.settings import HALF
from experiments.input_errors.settings import LARGEST_SIZE
from experiments.input_errors.settings import NETWORK_ERRORS
from experiments.input_errors.settings import TRAINED_SIZES
from experiments.input_errors.settings import VALUES

RECORDED = "recorded-mount"  # the network's own errors, replayed in order
RECORDED_FULL = "recorded-full"  # the same of other networks on FULL pictures
# The same FULL errors, changed by ``gross.write_forms``.
WITHOUT_GROSS = "full-without-gross"
WITHOUT_OTHERS = "full-without-others"
ONLY_GROSS = "full-only-gross"
ANY_SIZE = f"gauss-0to{LARGEST_SIZE}"  # Gaussian, with a random size in every lap


class GaussianErrors(NoErrors):
    """Gaussian errors with the size and the links between values of the network's errors.

    Attributes:
        size: ``(cars, 1)`` size in multiples of the network's error; 0 is exact.
        lap_share: ``(cars,)`` chance that a car's error stays the same for its whole lap;
            otherwise it is new at every decision.
        stays: ``(cars,)`` whether the error stays the same in this lap.
        mix: Turns independent draws into errors with the network's sizes and links.
    """

    def __init__(
        self,
        cars: int,
        device: torch.device,
        *,
        size: float,
        lap_share: float,
        file: Path = NETWORK_ERRORS,
    ) -> None:
        """Starts without errors; they are drawn when the cars start.

        Args:
            cars: Number of cars.
            device: Where to calculate.
            size: See the class.
            lap_share: See the class.
            file: Recorded errors of the network.
        """
        super().__init__(cars, device)
        self.size = torch.full((cars, 1), float(size), device=device)
        self.lap_share = torch.full((cars,), float(lap_share), device=device)
        self.stays = torch.zeros(cars, dtype=torch.bool, device=device)
        self.mix = network_mix(file).to(device)

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        chance = torch.rand(len(cars), device=self.now.device, generator=random)
        self.stays[cars] = chance < self.lap_share[cars]
        self.now[cars] = self._draw(cars, random)

    def advance(self, cars: torch.Tensor, random: torch.Generator) -> None:
        fresh = self._draw(cars, random)
        self.now[cars] = torch.where(self.stays[cars, None], self.now[cars], fresh)

    def _draw(self, cars: torch.Tensor, random: torch.Generator) -> torch.Tensor:
        shape = (len(cars), len(self.mix))
        draws = torch.randn(shape, device=self.now.device, generator=random)
        return self.size[cars] * (draws @ self.mix.T)


class AnySizeErrors(GaussianErrors):
    """Gaussian errors whose size is new and random in every lap.

    Attributes:
        largest: Sizes are drawn evenly between 0 and this one.
    """

    def __init__(
        self,
        cars: int,
        device: torch.device,
        *,
        largest: float,
        lap_share: float,
        file: Path = NETWORK_ERRORS,
    ) -> None:
        """Starts without errors; they are drawn when the cars start.

        Args:
            cars: Number of cars.
            device: Where to calculate.
            largest: See the class.
            lap_share: See ``GaussianErrors``.
            file: Recorded errors of the network.
        """
        super().__init__(cars, device, size=0.0, lap_share=lap_share, file=file)
        self.largest = largest

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        share = torch.rand((len(cars), 1), device=self.now.device, generator=random)
        self.size[cars] = self.largest * share
        super().restart(cars, random)


def network_mix(file: Path) -> torch.Tensor:
    """Measures how large the network's errors are and how strongly they are linked.

    Args:
        file: Recorded errors; a value that the network did not read is "not a number" there.

    Returns:
        ``(values, values)`` a matrix that turns independent normal draws into errors with the
        covariance of the recorded ones; values that were not read get no error.
    """
    with np.load(file) as saved:
        errors = saved["errors"]
    read = np.flatnonzero(np.isfinite(errors).all(axis=0))
    mix = np.zeros((errors.shape[1], errors.shape[1]))
    covariance = np.cov(errors[:, read].astype(float), rowvar=False)
    mix[np.ix_(read, read)] = np.linalg.cholesky(covariance)
    return torch.tensor(mix, dtype=torch.float32)


def gaussian_kind(size: float) -> str:
    """Names the errors of a training, for example "gauss-2": half of the laps of each kind."""
    return f"gauss-{size}"


# Makes the inputs valid, also in a new process that imports this module.
KINDS = {
    RECORDED: partial(RecordedErrors, file=NETWORK_ERRORS, needed=SETS[VALUES]),
    RECORDED_FULL: partial(RecordedErrors, file=FULL_ERRORS, needed=SETS[VALUES]),
    **{form: partial(RecordedErrors, file=GROSS_FORMS / f"{form}.npz", needed=SETS[VALUES])
       for form in (WITHOUT_GROSS, WITHOUT_OTHERS, ONLY_GROSS)},
    ANY_SIZE: partial(AnySizeErrors, largest=LARGEST_SIZE, lap_share=HALF),
    **{gaussian_kind(size): partial(GaussianErrors, size=size, lap_share=HALF)
       for size in TRAINED_SIZES},
}
for _kind, _errors in KINDS.items():
    INPUTS[f"{VALUES}-{_kind}"] = Inputs(SETS[VALUES], _errors)
    MOTION_ARMS[f"{VALUES}-{_kind}"] = RoadSetFeatures

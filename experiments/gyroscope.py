"""Finds a car's pull with the gyroscope that is built into the real car."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import radians
from typing import TYPE_CHECKING

import torch

from experiments.delay_aware_pursuit import DECISION_S
from experiments.pull_estimate import PullEstimatingPursuit

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

SEED = 20261224


@dataclass(frozen=True)
class GyroscopeErrors:
    """How wrong a gyroscope is; assumed values until ours is measured.

    Attributes:
        offset: Typical error in rad/s that stays the same for a whole drive.
        noise: Typical error in rad/s that is new at every reading.
    """

    offset: float = radians(1.0)
    noise: float = radians(1.0)


class Gyroscope:
    """Reads every car's turn rate from the simulator, with a real sensor's errors."""

    def __init__(self, sim: VectorDeepRacerEnv, errors: GyroscopeErrors) -> None:
        self.sim = sim
        self.noise = errors.noise
        self.generator = torch.Generator(device=sim.device).manual_seed(SEED)
        self.offset = errors.offset * self.draw()

    def draw(self) -> torch.Tensor:
        """Draws one standard normal number per car."""
        cars, device = self.sim.num_envs, self.sim.device
        return torch.randn(cars, device=device, generator=self.generator)

    def __call__(self) -> torch.Tensor:
        """Returns ``(cars,)`` turn rates in rad/s, positive to the left."""
        return self.sim.yaw_rate + self.offset + self.noise * self.draw()


@dataclass
class TurnMeter:
    """Measures how far each car turned between two decisions.

    Attributes:
        turn_rate: Reads the turn rate of every car in rad/s, positive to the left.
        last_rate: The reading at the previous decision.
    """

    turn_rate: Callable[[], torch.Tensor]
    last_rate: torch.Tensor | None = None

    def __call__(self) -> torch.Tensor:
        """Returns ``(cars,)`` radians turned to the left since the previous call."""
        rate = self.turn_rate()
        before = rate if self.last_rate is None else self.last_rate
        self.last_rate = rate
        return (before + rate) / 2 * DECISION_S


@dataclass(kw_only=True)
class GyroscopePursuit(PullEstimatingPursuit):
    """The delay-aware rule that learns each car's pull from its measured turn.

    Attributes:
        turned: Measures the radians turned since the previous decision.
    """

    turned: Callable[[], torch.Tensor]

    def extra_turn(
        self,
        points: tuple[torch.Tensor, torch.Tensor],
        moved: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Compares the measured turn since the previous decision with the expected one."""
        return self.turned() - moved[2]

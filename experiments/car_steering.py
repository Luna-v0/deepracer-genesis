"""How one car's wheels answer a steering command: the measured curve, a pull, and two gains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from experiments.delay_aware_pursuit import steering_angle
from experiments.pure_pursuit import steering_command

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv


@dataclass(frozen=True)
class CarSteering:
    """Steering of every car, as far as it is known.

    Attributes:
        pull_deg: ``(cars,)`` degrees that the wheels point further left than on our car.
        left: ``(cars,)`` factor on the steering to the left; 1 is our car.
        right: ``(cars,)`` factor on the steering to the right; 1 is our car.
    """

    pull_deg: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor

    @classmethod
    def with_pull(cls, pull_deg: torch.Tensor) -> CarSteering:
        """Describes cars that differ from ours only in their pull."""
        ones = torch.ones_like(pull_deg)
        return cls(pull_deg, ones, ones)

    @classmethod
    def true_values(cls, sim: VectorDeepRacerEnv) -> CarSteering:
        """Reads the random values that the simulator uses at this moment."""
        return cls(sim._steer_curve_off_deg, sim._steer_curve_g_l, sim._steer_curve_g_r)

    def angles(self, commands: torch.Tensor) -> torch.Tensor:
        """Finds the wheels' angles.

        Args:
            commands: ``(cars, commands)`` steering commands between -1 and 1.

        Returns:
            Angles in radians, same shape, positive is left.
        """
        straight = self.straight(commands)
        gain = torch.where(commands > 0, self.left[:, None], self.right[:, None])
        away = steering_angle(commands).rad2deg() - straight
        return (straight + self.pull_deg[:, None] + away * gain).deg2rad()

    def commands(self, angles: torch.Tensor) -> torch.Tensor:
        """Finds the command for a wanted angle of the wheels.

        Args:
            angles: ``(cars,)`` wanted angles in radians, positive is left.
        """
        straight = self.straight(angles)
        away = angles.rad2deg() - straight - self.pull_deg
        gain = torch.where(away > 0, self.left, self.right)
        return steering_command(straight + away / gain)

    @staticmethod
    def straight(like: torch.Tensor) -> torch.Tensor:
        """Finds our car's angle in degrees at command 0."""
        return steering_angle(like.new_zeros(1)).rad2deg()

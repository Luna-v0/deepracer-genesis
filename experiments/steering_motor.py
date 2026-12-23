"""Give every training car its own steering motor speed.

The simulated motor needs about 0.2 s to reach a new angle; nobody has measured the real one.
"""

from __future__ import annotations

from math import log
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

WHEELS = 2
# Changes nothing, but makes Genesis keep the motor's strength per car instead of once.
MOTOR_PER_CAR = {"steer_kp_scale": (1.0, 1.0)}


def motor_factors(cars: int, slowest: float, fastest: float, seed: int) -> torch.Tensor:
    """Draws how many times faster than today's motor each car's motor is.

    Args:
        cars: Number of cars.
        slowest: Smallest factor; 1 is today's motor, which needs about 0.2 s.
        fastest: Largest factor. Doubling is as likely at every speed (logarithmic).
        seed: Seed of the draw.

    Returns:
        ``(cars, 2)`` factors, equal for both front wheels.
    """
    random = torch.Generator().manual_seed(seed)
    share = torch.rand(cars, 1, generator=random, device="cpu")
    return torch.exp(log(slowest) + share * (log(fastest) - log(slowest))).expand(-1, WHEELS)


def give_steering_motors(sim: VectorDeepRacerEnv, factors: torch.Tensor) -> None:
    """Changes how fast each car's steering motor follows a command, for the whole run.

    Args:
        sim: A simulator that was built with ``MOTOR_PER_CAR``.
        factors: ``(cars, 2)`` numbers from ``motor_factors``.
    """
    car, wheels = sim.car.entity, sim.car.steer_dofs
    car.set_dofs_kp(car.get_dofs_kp(wheels) * factors.to(sim.device), wheels)

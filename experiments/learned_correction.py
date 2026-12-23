"""Let the policy learn a correction to a simple driver instead of the whole command."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

    Driver = Callable[[TensorDict], torch.Tensor]

CORRECTION_SIZE = 0.5  # the usual size of a correction, see ``corrected``


def corrected(
    base: torch.Tensor, correction: torch.Tensor, size: float = CORRECTION_SIZE
) -> torch.Tensor:
    """Adds the policy's correction to the simple driver's commands.

    Args:
        base: Steering and speed commands of the simple driver, each -1 to 1.
        correction: Raw policy output of the same shape.
        size: How far a policy output of 1 moves a command.

    Returns:
        Commands between -1 and 1.
    """
    return (base + size * correction).clamp(-1.0, 1.0)


@dataclass(frozen=True)
class CorrectedDriver:
    """A simple driver plus a trained correction, for tests.

    Attributes:
        base: The simple driver, for example ``PurePursuit``.
        policy: The trained policy whose output is the correction.
        size: The correction size that the policy was trained with.
    """

    base: Driver
    policy: Driver
    size: float = CORRECTION_SIZE

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        return corrected(self.base(observations), self.policy(observations), self.size)

    def reset(self) -> None:
        """Empties the policy's memory, if it has one, before new cars start."""
        self.policy.reset()


class CorrectionEnv(WrappedEnv):
    """Adds the policy's output to a simple driver's commands before the car gets them.

    Attributes:
        base: The simple driver; it sees exactly the observations that the policy sees.
        size: How far a policy output of 1 moves a command.
    """

    def __init__(self, sim: VectorDeepRacerEnv | WrappedEnv, base: Driver, size: float = CORRECTION_SIZE) -> None:
        super().__init__(sim)
        self.base = base
        self.size = size
        self._base_commands = torch.empty(0)

    def get_observations(self) -> TensorDict:
        return self._remember(self.sim.get_observations())

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        observations, *rest = self.sim.step(
            corrected(self._base_commands, actions, self.size)
        )
        return self._remember(observations), *rest

    def _remember(self, observations: TensorDict) -> TensorDict:
        self._base_commands = self.base(observations)
        return observations

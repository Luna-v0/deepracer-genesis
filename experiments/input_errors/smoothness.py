"""A loss term for policies that should not react strongly to slightly wrong road values.

It is the spatial term of CAPS, Mysore et al. 2021, https://arxiv.org/abs/2012.06644.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import pad

from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import SENT_COMMANDS
from experiments.feature_match.road_values import SETS
from experiments.feature_match.road_values import SPREAD
from experiments.feature_match.road_values import columns
from experiments.input_errors.gaussian import network_mix
from experiments.input_errors.settings import NETWORK_ERRORS
from experiments.input_errors.settings import SMOOTH_SIZE
from experiments.input_errors.settings import VALUES

if TYPE_CHECKING:
    from experiments.stacked_ppo import StackedNetwork


class Smoothness:
    """Punishes a policy whose output changes when small errors are added to its inputs.

    Attributes:
        weights: ``(policies,)`` weight of the term in each policy's loss.
        mix: Turns independent draws into errors of all inputs, in the units of the inputs.
        random: Own source of random numbers, so the rest of the training draws as without it.
    """

    def __init__(
        self, weights: Sequence[float], device: str, file: Path = NETWORK_ERRORS
    ) -> None:
        """Measures the network's errors.

        Args:
            weights: One per policy.
            device: Where the policies learn, "cuda" or "cpu".
            file: Recorded errors of the network.
        """
        self.weights = torch.tensor(weights, device=device)
        self.mix = SMOOTH_SIZE * input_mix(file).to(device)
        self.random = torch.Generator(device=device).manual_seed(0)

    def __call__(
        self, actor: StackedNetwork, inputs: torch.Tensor, outputs: torch.Tensor
    ) -> torch.Tensor:
        """Calculates the term for every policy.

        Args:
            actor: The policies.
            inputs: ``(policies, moments, inputs)``.
            outputs: ``(policies, moments, 2)`` what the policies answer to them.
        """
        return self.weights * self.reaction(actor, inputs, outputs)

    def reaction(
        self, actor: StackedNetwork, inputs: torch.Tensor, outputs: torch.Tensor
    ) -> torch.Tensor:
        """Gives the mean squared change of the outputs, ``(policies,)``; arguments as above."""
        shape = (*inputs.shape[:2], len(self.mix))
        draws = torch.randn(shape, device=inputs.device, generator=self.random)
        return (actor(inputs + draws @ self.mix) - outputs).square().mean(dim=(1, 2))


def input_mix(file: Path) -> torch.Tensor:
    """Turns the network's errors into the units of the policy's inputs.

    Args:
        file: See ``network_mix``.

    Returns:
        ``(values, inputs)`` for ``draws @ mix``; the sent commands get no error.
    """
    mix = network_mix(file).T / torch.tensor(SPREAD)
    return pad(mix[:, columns(SETS[VALUES])], (0, COMMAND_SIZE * SENT_COMMANDS))

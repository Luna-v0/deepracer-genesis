"""The policies' networks: two without a memory, one that sees the past, one with a state.

Each exists twice: as rsl-rl's network of one policy, which holds the first weights and the saved
ones, and stacked for many policies, which drives and learns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

import torch
from rsl_rl.models import MLPModel
from torch.nn.functional import conv1d

from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import SENT_COMMANDS
from experiments.policy_memory.inputs import ROW
from experiments.policy_memory.inputs import VALUE_COUNT
from experiments.policy_memory.settings import DECISIONS
from experiments.stacked_ppo import StackedNetwork
from experiments.stacked_ppo import linear_layers

if TYPE_CHECKING:
    from tensordict import TensorDict

ALL = tuple(range(DECISIONS * ROW))
VALUES_NOW = ALL[:VALUE_COUNT]
NEWEST_ROW = ALL[:ROW]
# Today's inputs: the values of now and the last four sent commands, the newest first.
TODAY = (
    *VALUES_NOW,
    *(row * ROW + VALUE_COUNT + part for row in range(SENT_COMMANDS) for part in range(COMMAND_SIZE)),
)
CHANNELS, FIRST_KERNEL, FIRST_STRIDE, SECOND_KERNEL = 32, 4, 2, 3
PLACES = (DECISIONS - FIRST_KERNEL) // FIRST_STRIDE + 1 - (SECOND_KERNEL - 1)  # after both
STATE_SIZE = 128


class TodayModel(MLPModel):
    """Linear layers that see only some columns of ``MemoryInputs``; also the critic's network.

    Attributes:
        picked: These columns. What comes after the inputs (the critic's true values) stays.
        columns: All columns that this network reads.
    """

    picked: ClassVar[tuple[int, ...]] = TODAY

    def _get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ) -> tuple[list[str], int]:
        groups, size = super()._get_obs_dim(obs, obs_groups, obs_set)
        self.columns = [*self.picked, *range(len(ALL), size)]
        return groups, len(self.columns)

    def get_latent(self, obs: TensorDict, *_memory: None) -> torch.Tensor:
        seen = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        return self.obs_normalizer(seen[..., self.columns])


class NowModel(TodayModel):
    """Sees only the values of now."""

    picked = VALUES_NOW


class HistoryModel(TodayModel):
    """Two small convolutions over the last decisions; their result and the newest decision."""

    picked = ALL

    def __init__(self, *settings: object, **more: object) -> None:
        super().__init__(*settings, **more)
        self.first = torch.nn.Conv1d(ROW, CHANNELS, FIRST_KERNEL, FIRST_STRIDE)
        self.second = torch.nn.Conv1d(CHANNELS, CHANNELS, SECOND_KERNEL)

    def _get_latent_dim(self) -> int:
        return ROW + CHANNELS * PLACES

    def get_latent(self, obs: TensorDict, *_memory: None) -> torch.Tensor:
        rows = super().get_latent(obs)
        past = self.first(oldest_first(rows)).relu()
        return torch.cat((rows[..., :ROW], self.second(past).relu().flatten(-2)), dim=-1)


class StateModel(TodayModel):
    """A GRU cell that sees the newest decision, then linear layers on its state."""

    picked = NEWEST_ROW

    def __init__(self, *settings: object, **more: object) -> None:
        super().__init__(*settings, **more)
        self.cell = torch.nn.GRUCell(ROW, STATE_SIZE)

    def _get_latent_dim(self) -> int:
        return STATE_SIZE


def oldest_first(rows: torch.Tensor) -> torch.Tensor:
    """Sorts ``(..., DECISIONS * ROW)``, newest first, into ``(..., ROW, DECISIONS)``."""
    return rows.unflatten(-1, (DECISIONS, ROW)).flip(-2).transpose(-1, -2)


class StackedToday(StackedNetwork):
    """``TodayModel`` or ``NowModel`` for many policies."""

    def inputs(self, seen: TensorDict) -> torch.Tensor:
        return super().inputs(seen)[..., self.models[0].columns]


class StackedHistory(StackedToday):
    """``HistoryModel`` for many policies."""

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        rows, named = self.scaled(inputs), self.named_weights()
        policies, cars = rows.shape[:2]
        # One convolution with a group of channels for each policy does all of them at once.
        past = oldest_first(rows).transpose(0, 1).flatten(1, 2)
        for layer, stride in (("first", FIRST_STRIDE), ("second", 1)):
            weight, bias = (named[f"{layer}.{part}"].flatten(0, 1) for part in ("weight", "bias"))
            past = conv1d(past, weight, bias, stride, groups=policies).relu()
        past = past.view(cars, policies, CHANNELS * PLACES).transpose(0, 1)
        return linear_layers(torch.cat((rows[..., :ROW], past), dim=-1), named)


class StackedState(StackedToday):
    """``StateModel`` for many policies; it remembers every car's state while they drive.

    Attributes:
        state: ``(policies, cars, STATE_SIZE)``, or None before the first decision.
    """

    state: torch.Tensor | None = None

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        named = self.named_weights()
        if self.state is None:
            self.state = inputs.new_zeros((*inputs.shape[:2], STATE_SIZE))
        self.state = gru_step(self.scaled(inputs), self.state, named)
        return linear_layers(self.state, named)

    def forget(self, cars: torch.Tensor) -> None:
        """Clears the state of cars that start again.

        Args:
            cars: ``(policies, cars)`` True for these.
        """
        self.state = torch.where(cars[..., None], 0.0, self.state)

    def replay(
        self, inputs: torch.Tensor, state: torch.Tensor, ended: torch.Tensor
    ) -> torch.Tensor:
        """Goes once more through what the cars saw, so that the weights can learn from it.

        Args:
            inputs: ``(policies, steps, cars, ROW)``.
            state: ``(policies, cars, STATE_SIZE)`` before the first step.
            ended: ``(policies, steps, cars)`` 1 where a car started again after the step.

        Returns:
            ``(policies, steps * cars, commands)``.
        """
        named, states = self.named_weights(), []
        rows = self.scaled(inputs.flatten(1, 2)).view_as(inputs)
        for step in range(inputs.shape[1]):
            state = gru_step(rows[:, step], state, named)
            states.append(state)
            state = state * (1 - ended[:, step, :, None])
        return linear_layers(torch.stack(states, dim=1).flatten(1, 2), named)


def gru_step(
    rows: torch.Tensor, state: torch.Tensor, named: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Calculates ``torch.nn.GRUCell`` for every policy at once.

    Args:
        rows: ``(policies, cars, inputs)``.
        state: ``(policies, cars, STATE_SIZE)`` before.
        named: From ``StackedNetwork.named_weights``.

    Returns:
        The state after.
    """
    def parts(value: torch.Tensor, name: str) -> tuple[torch.Tensor, ...]:
        bias, weight = named[f"cell.bias_{name}"][:, None], named[f"cell.weight_{name}"]
        return torch.baddbmm(bias, value, weight.mT).chunk(3, dim=-1)

    reset, update, new = parts(rows, "ih")
    old_reset, old_update, old_new = parts(state, "hh")
    keep = (update + old_update).sigmoid()
    fresh = (new + (reset + old_reset).sigmoid() * old_new).tanh()
    return (1 - keep) * fresh + keep * state

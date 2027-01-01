"""rsl-rl camera networks that store pictures small and read every picture only once.

They have the weights and the saved form of rsl-rl's own ``CNNModel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from rsl_rl.models import CNNModel
from rsl_rl.models import MLPModel
from torch.nn import Module
from torch.nn import ModuleDict
from torch.utils.checkpoint import checkpoint

from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from rsl_rl.modules import HiddenState
    from tensordict import TensorDict

CAMERA = "camera"
WHITE = 255
# How many pictures of a learning step may be in memory with everything the gradient needs. The
# policies with 64 cars learn from this many at once, so nothing changes for them.
PIECE = 192


class BytePictures(WrappedEnv):
    """A simulator whose pictures are whole numbers from 0 to 255: a quarter of the memory."""

    def get_observations(self) -> TensorDict:
        return with_byte_pictures(self.sim.get_observations())

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        seen, reward, done, extras = self.sim.step(actions)
        return with_byte_pictures(seen), reward, done, extras


def with_byte_pictures(seen: TensorDict) -> TensorDict:
    """Replaces the pictures by bytes; loses nothing if they were bytes before.

    Args:
        seen: What the cars see, with pictures between 0 and 1.
    """
    pictures = seen[CAMERA].mul(WHITE).round().to(torch.uint8)
    return seen.copy().set(CAMERA, pictures)


class ByteCnnModel(CNNModel):
    """rsl-rl's camera network for byte pictures."""

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        """Joins the CNN's answer and the other inputs, in the order of ``CNNModel``.

        Args:
            obs: Inputs with byte pictures.
            masks: Only for networks with a memory; not used.
            hidden_state: Only for networks with a memory; not used.
        """
        found = self.read_pictures(obs)
        if not self.obs_groups:
            return found
        return torch.cat([MLPModel.get_latent(self, obs), found], dim=-1)

    def read_pictures(self, obs: TensorDict) -> torch.Tensor:
        """Runs the CNN on every kind of picture.

        Args:
            obs: Inputs with byte pictures.
        """
        return torch.cat([read(self.cnns[name], obs[name]) for name in self.obs_groups_2d], dim=-1)


def read(cnn: Module, pictures: torch.Tensor) -> torch.Tensor:
    """Runs a CNN on byte pictures.

    A large learning step would not fit into 8 GB. It goes through the CNN in pieces, whose inner
    values are thrown away and calculated again for the gradient; the result is the same.

    Args:
        cnn: Reads pictures between 0 and 1.
        pictures: ``(cars, colours, height, width)``.
    """
    if len(pictures) <= PIECE or not torch.is_grad_enabled():
        return read_all(cnn, pictures)
    pieces = [
        checkpoint(read_all, cnn, piece, use_reentrant=False) for piece in pictures.split(PIECE)
    ]
    return torch.cat(pieces)


def read_all(cnn: Module, pictures: torch.Tensor) -> torch.Tensor:
    """Runs a CNN on all byte pictures at once.

    Args:
        cnn: Reads pictures between 0 and 1.
        pictures: ``(cars, colours, height, width)``.
    """
    return cnn(pictures.to(torch.get_default_dtype()) / WHITE)


class SharedCnns(ModuleDict):
    """The CNN of an actor and its critic.

    Attributes:
        latest: The inputs that the actor read last and the CNN's answer, until the critic
            has used them.
    """

    latest: tuple[TensorDict, torch.Tensor] | None = None


class FirstReader(ByteCnnModel):
    """An actor that keeps the CNN's answer for its critic."""

    def __init__(self, *args, **settings) -> None:
        super().__init__(*args, **settings)
        self.cnns = SharedCnns(self.cnns)

    def read_pictures(self, obs: TensorDict) -> torch.Tensor:
        answer = super().read_pictures(obs)
        self.cnns.latest = (obs, answer)
        return answer


class SecondReader(ByteCnnModel):
    """A critic that uses the actor's CNN answer when both look at the same pictures.

    Without this, rsl-rl runs the shared CNN twice for every picture.
    """

    def read_pictures(self, obs: TensorDict) -> torch.Tensor:
        latest, self.cnns.latest = self.cnns.latest, None
        if latest is not None and latest[0] is obs:
            return latest[1]
        return super().read_pictures(obs)

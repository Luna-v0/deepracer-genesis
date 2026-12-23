"""Base for classes that stand between the simulator and PPO."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv


class WrappedEnv:
    """Everything PPO reads from a simulator; subclasses change the inputs or the commands.

    Attributes:
        sim: The simulator, or another wrapper around it.
        num_envs: Number of cars.
        num_actions: Commands per car: steering and speed.
        device: Where the tensors live, for example "cpu".
        cfg: The simulator's settings, which PPO's logger stores.
        max_episode_length: Longest episode in decisions.
    """

    def __init__(self, sim: VectorDeepRacerEnv | WrappedEnv) -> None:
        self.sim = sim
        self.num_envs = sim.num_envs
        self.num_actions = sim.num_actions
        self.device = sim.device
        self.cfg = sim.cfg
        self.max_episode_length = sim.max_episode_length

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """Decisions since each car's start."""
        return self.sim.episode_length_buf

    def get_observations(self) -> TensorDict:
        return self.sim.get_observations()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        return self.sim.step(actions)

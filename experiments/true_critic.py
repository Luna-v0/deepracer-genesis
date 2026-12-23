"""Let PPO's critic see the true car and road while the policy keeps its own inputs.

The critic only exists during training, so the car needs nothing new.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from experiments.waypoint_policy_features import WaypointFeatures
from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

CRITIC_GROUP = "true_values"


class TrueCriticEnv(WrappedEnv):
    """Adds the ``CRITIC_GROUP`` observations; the simulator's ``state`` still feeds the policy.

    Attributes:
        road: True motion and waypoints, as the F-full policy sees them.
    """

    def __init__(self, sim: VectorDeepRacerEnv, layout: str) -> None:
        super().__init__(sim)
        self.road = WaypointFeatures(sim, {"arm": layout})
        self.road.reset(torch.arange(sim.num_envs, device=sim.device))

    def get_observations(self) -> TensorDict:
        return self._with_truth(self.sim.get_observations())

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        observations, reward, done, extras = self.sim.step(actions)
        self.road.reset(done.nonzero().flatten())
        return self._with_truth(observations), reward, done, extras

    def _with_truth(self, observations: TensorDict) -> TensorDict:
        observations[CRITIC_GROUP] = torch.cat((self.road.compute(), self._car()), dim=1)
        return observations

    def _car(self) -> torch.Tensor:
        sim = self.sim
        return torch.stack(
            (
                sim._steer_curve_off_deg / 5,
                sim._steer_curve_g_l - 1,
                sim._steer_curve_g_r - 1,
                sim._throttle_mps.flatten() - 2.2,
            ),
            dim=1,
        )

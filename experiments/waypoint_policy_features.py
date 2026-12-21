"""Fixed-width state observations for the waypoint policy pilot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn.functional import pad

from experiments.sight_speed_features import POINTS

# isort: split
from experiments.sight_speed_features import SightFeatures

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

ARMS = {
    "A2": (2, 1.00),
    "A4": (4, 0.50),
    "A8": (8, 0.25),
    "A6": (6, 0.50),
    "A10": (10, 0.45),
}
STATE_DIM = 8


class WaypointFeatures(SightFeatures):
    """Sample only valid distances and then pad the body-frame coordinates."""

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.count = self.preview.numel()
        self.mask = (torch.arange(POINTS, device=env.device) < self.count).float()
        self.mask = self.mask.expand(env.num_envs, -1)

    def _preview_offsets(self) -> torch.Tensor:
        count, spacing = ARMS[self.params["arm"]]
        return torch.arange(1, count + 1, device=self.env.device) * spacing

    @property
    def dim(self) -> int:
        return self.dim_for(lookahead_k=POINTS, params=self.params)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return STATE_DIM + 3 * POINTS

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        return (
            "v_forward/4, v_lateral, yaw_rate/5, local_lateral/0.5, "
            "sin(local_heading_error), cos(local_heading_error), chosen_action[2], "
            "body_x[10]/3, body_y[10]/3, validity[10]"
        )

    def compute(self) -> torch.Tensor:
        obs = super().compute()
        state, x, y = obs.split((STATE_DIM, self.count, self.count), dim=1)
        padding = (0, POINTS - self.count)
        return torch.cat((state, pad(x, padding), pad(y, padding), self.mask), dim=1)

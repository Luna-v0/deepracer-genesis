"""Training errors with the camera's blind spot: far outside in a bend the road is not in view.

Measured in logs/chain/error_traces: a car more than about 0.4 m outside in a sharp bend sees
only a far piece of road on the horizon, and the network reports that one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from experiments.camera_lasting_errors import LastingErrorFeatures

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

BEND_M = 0.8  # least sideways distance of the last waypoint that counts as a bend
LOST_AT_M = (0.38, 0.50)  # distance outside the centre line where the road leaves the picture
# What the network reports then, for a bend to the left; mirrored for a right bend.
FALSE_LATERAL_M = -0.10
FALSE_SLOPE = 0.15  # metres left per metre forward: an almost straight road


class BlindSpotFeatures(LastingErrorFeatures):
    """Lasting errors, plus a false and nearly straight road far outside in bends.

    Attributes:
        lost_at: Per car, metres outside the centre line where its camera loses the road.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.lost_at = torch.full((env.num_envs,), sum(LOST_AT_M) / 2, device=env.device)

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        generator = self.env._obs_noise_gen
        if generator is not None:
            low, high = LOST_AT_M
            draw = torch.rand(len(env_ids), device=self.env.device, generator=generator)
            self.lost_at[env_ids] = low + (high - low) * draw

    def _geometry(self) -> tuple[torch.Tensor, ...]:
        lateral, sin, cos, x, y = super()._geometry()
        side = y[:, -1].sign()
        lost = (y[:, -1].abs() > BEND_M) & (-side * lateral > self.lost_at)
        ahead = self.preview.expand_as(x)
        seen = (
            side * FALSE_LATERAL_M,
            torch.zeros_like(sin),
            torch.ones_like(cos),
            ahead,
            side[:, None] * FALSE_SLOPE * ahead,
        )
        return tuple(
            torch.where(lost if true.dim() == 1 else lost[:, None], false, true)
            for false, true in zip(seen, (lateral, sin, cos, x, y), strict=True)
        )

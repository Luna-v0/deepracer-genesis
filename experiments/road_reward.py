"""The standard reward of all runs since 26 Dec, for simulators with a camera.

The copy in ``reward_test/rewards.py`` (branch of the named sets) needs a road-value feature set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from deepracer_genesis.envs.rewards import reads
from experiments.feature_match.road_values import HEADING
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import nearest_station
from experiments.feature_match.road_values import road_values

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

REFERENCE_SPEED = 2.0  # m/s: at this limit the reward is metres driven along the road


@reads("v_forward", "heading_err")
def standard_reward(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Gives every car its progress along the road, as a share of the speed limit.

    Args:
        env: The simulator, after a step.
    """
    limit = env.cfg["action"]["max_speed"]
    return REFERENCE_SPEED * env.v_forward * angle_to_road(env).cos() * env.dt / limit


def angle_to_road(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Calculates every car's direction minus the road's, in radians.

    Args:
        env: The simulator, after a step.
    """
    position = env.base_pos[:, :2]
    # progress_m comes from the nearest stored point, so it can be some centimetres beside.
    station = nearest_station(env.track, env.progress_m, position)
    values = road_values(env.track, station, env.dir_sign, position, env.yaw, env.v_forward)
    return values[:, NAMES.index(HEADING)]

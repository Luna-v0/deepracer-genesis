"""Shows the policy the true values of its car; only to find out what this knowledge is worth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from experiments.camera_motion_features import CAR_VALUES
from experiments.camera_motion_features import car_values
from experiments.camera_motion_features import register
from experiments.campaign import jobs
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.waypoint_policy_features import FEATURE_ARMS

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

BASE_INPUTS = "points+speed-exact"
KNOWN_CAR = f"{BASE_INPUTS}+car"


def base_params(params: dict) -> dict:
    """Names the inputs without the car's values.

    Args:
        params: The settings of the inputs.
    """
    return {**params, "inputs": BASE_INPUTS}


class KnownCarFeatures(RoadSetFeatures):
    """``BASE_INPUTS``, then the car's pull, steering strengths and throttle strength.

    Not for the real car, which does not know these values.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, base_params(params))

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        base = super().dim_for(lookahead_k=lookahead_k, params=base_params(params))
        return base + len(CAR_VALUES)

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        base = super().layout_for(lookahead_k=lookahead_k, params=base_params(params))
        return ", ".join((base, *CAR_VALUES))

    def compute(self) -> torch.Tensor:
        return torch.cat((super().compute(), car_values(self.env)), dim=1)


def register_known_car() -> None:
    """Makes ``KNOWN_CAR`` valid, besides all inputs of ``register``."""
    register()
    FEATURE_ARMS[KNOWN_CAR] = KnownCarFeatures
    jobs.ARMS = (*jobs.ARMS, KNOWN_CAR)

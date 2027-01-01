"""The rewards of the test: the formulas, and how they read the simulator.

Leaving the road and standing still are punished by the simulator, not here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from deepracer_genesis.envs.rewards import reads
from experiments.feature_match.road_values import HEADING
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import road_values
from experiments.reward_test.bends import STEP_M
from experiments.reward_test.bends import is_tight
from experiments.reward_test.bends import turning

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

REFERENCE_SPEED = 2.0  # m/s: at this limit the reward is metres driven along the road
BEND_SPEED = 1.0  # m/s allowed in a tight bend
BRAKING = 0.8  # m/s2: the weakest braking of all random cars
REACTION_S = 0.25  # the longest delay plus one decision
TOO_FAST_WEIGHT = 3.0  # speed above the ceiling loses twice what it earns
LOOK_AHEAD_M = 3.0
PLACES_AHEAD = round(LOOK_AHEAD_M / STEP_M) + 1  # with the car's own place
OWN_PLACE = 1


def standard(
    speed: torch.Tensor, angle: torch.Tensor, seconds: float, limit: float
) -> torch.Tensor:
    """Calculates STD: the progress along the road, as a share of the limit.

    Args:
        speed: ``(cars,)`` forward speed in m/s.
        angle: ``(cars,)`` car's direction minus the road's, in radians.
        seconds: Time between two decisions.
        limit: Speed limit of the run in m/s.
    """
    return REFERENCE_SPEED * speed * angle.cos() * seconds / limit


def speed_ceiling(
    tight: torch.Tensor, speed: torch.Tensor, limit: float
) -> torch.Tensor:
    """Finds the speed from which a car can still brake for every tight place ahead.

    Args:
        tight: ``(cars, places)`` whether the road is tight at the car's own place, and at
            the places ``STEP_M`` further each.
        speed: ``(cars,)`` forward speed in m/s.
        limit: Speed limit of the run in m/s.

    Returns:
        ``(cars,)`` m/s.
    """
    allowed = torch.where(tight, BEND_SPEED, limit)
    ahead = torch.arange(tight.shape[1], device=speed.device) * STEP_M
    room = (ahead - REACTION_S * speed[:, None]).clamp(min=0)
    return (allowed**2 + 2 * BRAKING * room).sqrt().amin(1)


def with_ceiling(
    speed: torch.Tensor,
    angle: torch.Tensor,
    ceiling: torch.Tensor,
    seconds: float,
    limit: float,
) -> torch.Tensor:
    """Calculates BRAKE or IN: STD minus a cost for speed above the ceiling.

    Args:
        speed: ``(cars,)`` forward speed in m/s.
        angle: ``(cars,)`` car's direction minus the road's, in radians.
        ceiling: ``(cars,)`` allowed speed in m/s, from ``speed_ceiling``.
        seconds: Time between two decisions.
        limit: Speed limit of the run in m/s.
    """
    too_fast = (speed - ceiling).clamp(min=0)
    cost = REFERENCE_SPEED * TOO_FAST_WEIGHT * too_fast * seconds / limit
    return standard(speed, angle, seconds, limit) - cost


@reads("v_forward", "heading_err")
def standard_reward(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Gives STD to every car."""
    limit = env.cfg["action"]["max_speed"]
    return standard(env.v_forward, angle_to_road(env), env.dt, limit)


@reads("v_forward", "heading_err", "curvature_ahead")
def brake_reward(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Gives BRAKE to every car: the ceiling falls before a tight bend."""
    return reward_with_ceiling(env, PLACES_AHEAD)


@reads("v_forward", "heading_err", "curvature_ahead")
def in_bend_reward(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Gives IN to every car: the ceiling is low only inside a tight bend."""
    return reward_with_ceiling(env, OWN_PLACE)


def reward_with_ceiling(env: VectorDeepRacerEnv, places: int) -> torch.Tensor:
    """Gives every car STD minus the cost for driving faster than its ceiling.

    Args:
        env: The simulator, after a step.
        places: How many places decide the ceiling: ``PLACES_AHEAD`` or ``OWN_PLACE``.
    """
    limit = env.cfg["action"]["max_speed"]
    station = env.feature_set.station
    tight = is_tight(turning(env.track, station, env.dir_sign, places))
    ceiling = speed_ceiling(tight, env.v_forward, limit)
    return with_ceiling(env.v_forward, angle_to_road(env), ceiling, env.dt, limit)


def angle_to_road(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Reads the car's direction minus the road's, as the policy sees it, in radians.

    Args:
        env: The simulator, whose inputs are a ``RoadSetFeatures``.
    """
    station, position = env.feature_set.station, env.base_pos[:, :2]
    values = road_values(
        env.track, station, env.dir_sign, position, env.yaw, env.v_forward
    )
    return values[:, NAMES.index(HEADING)]

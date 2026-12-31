"""The reward that counts laps, and the price of a halt.

Both follow from the score of the parameter search; see REWARD_2.md of 26 Dec 2026.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from deepracer_genesis.envs.rewards import reads
from experiments.reward_test.rewards import angle_to_road

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

HALT_WEIGHT = 10.0  # the constant of the score: speed / (1 + 10 x share of halts)
FIXED_PRICE = 6.7  # laps; halt_price(0.05), for the rule's halts at 2.0 m/s
# Metres that count as one lap on every track: the mean lap of the 39 training tracks. So a
# halt costs the same distance everywhere; the policy cannot see how long its track is.
LAP_M = 51.9


def laps(speed: torch.Tensor, angle: torch.Tensor, seconds: float) -> torch.Tensor:
    """Calculates how much every car drove along the road, in laps of ``LAP_M``.

    Args:
        speed: ``(cars,)`` forward speed in m/s.
        angle: ``(cars,)`` car's direction minus the road's, in radians.
        seconds: Time between two decisions.
    """
    return speed * angle.cos() * seconds / LAP_M


def halt_price(halt_share: torch.Tensor) -> torch.Tensor:
    """Calculates how many laps a halt costs, so that the score has its best value.

    Args:
        halt_share: Halts divided by halts plus laps, from 0 to 1.

    Returns:
        10 laps without halts, 0.9 laps if every lap ends in a halt.
    """
    return HALT_WEIGHT / (1 + HALT_WEIGHT * halt_share)


@reads("v_forward", "heading_err")
def laps_reward(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Gives every car what it drove in this decision, in laps of ``LAP_M``."""
    return laps(env.v_forward, angle_to_road(env), env.dt)

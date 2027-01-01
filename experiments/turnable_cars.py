"""Redraw random cars whose steering cannot make a tight enough turn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from numpy.random import default_rng

from deepracer_genesis.crn import Scenario
from deepracer_genesis.crn import ScenarioBank
from deepracer_genesis.envs.mdp import steer_curve_rad
from deepracer_genesis.measurements import real_steer_curve

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

WHEELBASE_M = 0.1634
# Names in a scenario's car values, in the order ``turning_radius_m`` takes them.
STEERING = ("steer_curve_left_gain", "steer_curve_right_gain", "steer_curve_offset_deg")


def turning_radius_m(left_gain: float, right_gain: float, offset_deg: float) -> float:
    """Finds the tightest turn a car can make on its weaker side.

    Args:
        left_gain: Factor on the measured steering angles to the left; 1 is our car.
        right_gain: The same to the right.
        offset_deg: Pull: degrees added to every steering angle, positive is left.

    Returns:
        The turning radius in metres.
    """
    left, right = steer_curve_rad(
        real_steer_curve(),
        torch.tensor([1.0, -1.0]),
        left_gain=left_gain,
        right_gain=right_gain,
        offset_deg=offset_deg,
    ).tolist()
    weaker = min(left, -right)
    return WHEELBASE_M / torch.tensor(weaker).tan().item() if weaker > 0 else float("inf")


def turning_radii(sim: VectorDeepRacerEnv, cars: Sequence[int]) -> list[float]:
    """Finds the tightest turn of some cars as they are now, in metres.

    Args:
        sim: The simulator, with the cars at their starts.
        cars: Numbers of the cars.
    """
    steering = (sim._steer_curve_g_l, sim._steer_curve_g_r, sim._steer_curve_off_deg)
    left, right, pull = (values.tolist() for values in steering)
    return [turning_radius_m(left[car], right[car], pull[car]) for car in cars]


@dataclass(frozen=True, kw_only=True)
class TurnableCars(ScenarioBank):
    """A scenario bank that redraws the steering of cars with too wide a turn.

    Attributes:
        ranges: ``(low, high)`` of each value in ``STEERING``.
        max_radius_m: Widest turning radius that is kept, in metres.
    """

    ranges: tuple[tuple[float, float], ...]
    max_radius_m: float

    def scenario(self, track: str, slot: int, episode: int, **geometry: Any) -> Scenario:
        drawn = super().scenario(track, slot, episode, **geometry)
        steering = [drawn.dr[name] for name in STEERING]
        # Its own generator, so starts and all other car values stay the same.
        random = default_rng((self.seed, drawn.track_index, slot, episode))
        while turning_radius_m(*steering) > self.max_radius_m:
            steering = [random.uniform(low, high) for low, high in self.ranges]
        return replace(drawn, dr={**drawn.dr, **dict(zip(STEERING, steering, strict=True))})


def keep_turnable_cars(sim: VectorDeepRacerEnv, max_radius_m: float) -> None:
    """Makes a simulator draw only cars that can turn tightly enough, from its first episode.

    Args:
        sim: The simulator, with its scenario bank attached.
        max_radius_m: Widest turning radius that is kept, in metres.
    """
    bank = sim.scenarios
    sim.scenarios = TurnableCars(
        seed=bank.seed,
        episodes=bank.episodes,
        tracks=bank.tracks,
        entries=bank.entries,
        version=bank.version,
        env_sig=bank.env_sig,
        ranges=tuple(sim.action_dr[name] for name in STEERING),
        max_radius_m=max_radius_m,
    )
    sim.reset_scenarios()
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_idx(everyone)
    sim._post_physics(everyone)

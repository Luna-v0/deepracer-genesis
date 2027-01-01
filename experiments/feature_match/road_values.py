"""The one definition of every road value: the network learns them, the policy reads them.

Names, units, order, scaling and the calculation from the exact road all live here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deepracer_genesis.envs.track import MultiTrack

AHEAD_M = (0.5, 1.0, 1.5, 2.0)  # distances of the road points, along the middle of the road
# The road's direction is the line between the points this far behind and ahead of the car.
# The road is stored as straight pieces of up to 0.9 m; a shorter line would jump at each joint.
DIRECTION_REACH_M = 0.25
# How far from its last place a car is searched. More could find another part of the road.
SEARCH_REACH_M = 0.8
SEARCHED_PIECES = 9  # straight pieces before and after; the shortest are 0.09 m


@dataclass(frozen=True)
class RoadValue:
    """One number that the network predicts and a policy may read.

    Attributes:
        name: Unique name, for example "left_1.0m".
        unit: "m", "rad" or "m/s".
        middle: Typical value in that unit; it becomes 0 for the network and the policy.
        spread: Standard deviation over the training pictures; it becomes 1. So every value
            has the same weight in the network's loss.
        mirror: What a mirrored picture does to the value: -1 changes its sign, 1 nothing.
    """

    name: str
    unit: str
    middle: float
    spread: float
    mirror: int


OFFSET = "offset"
HEADING = "heading"
SPEED = "speed"
HALF_WIDTH = "half_width"
# Middle and spread: the 42 training tracks' pictures, rounded (configs/feature_match_labels.py).
VALUES = (
    RoadValue(OFFSET, "m", 0.0, 0.26, -1),  # car's distance to the middle, positive is left of it
    RoadValue("forward_0.5m", "m", 0.48, 0.074, 1),  # road point, metres in front of the car
    RoadValue("left_0.5m", "m", 0.0, 0.29, -1),  # the same point, metres to the left of the car
    RoadValue("forward_1.0m", "m", 0.93, 0.12, 1),
    RoadValue("left_1.0m", "m", 0.0, 0.39, -1),
    RoadValue("forward_1.5m", "m", 1.34, 0.21, 1),
    RoadValue("left_1.5m", "m", 0.0, 0.58, -1),
    RoadValue("forward_2.0m", "m", 1.7, 0.36, 1),
    RoadValue("left_2.0m", "m", 0.0, 0.84, -1),
    RoadValue(HEADING, "rad", 0.0, 0.26, -1),  # car's direction minus the road's, positive is left
    RoadValue(SPEED, "m/s", 2.1, 0.82, 1),  # forward speed
    RoadValue(HALF_WIDTH, "m", 0.5, 0.082, 1),  # middle of the road to its edge, beside the car
)
NAMES = tuple(value.name for value in VALUES)
MIDDLE = tuple(value.middle for value in VALUES)
SPREAD = tuple(value.spread for value in VALUES)
MIRROR = tuple(value.mirror for value in VALUES)

CORE = (OFFSET, "forward_1.0m", "left_1.0m")
SHAPE = NAMES[: NAMES.index(HEADING)]
SETS = {
    "core": CORE,
    "core+speed": (*CORE, SPEED),
    "shape": SHAPE,
    "shape+speed": (*SHAPE, SPEED),
    "points": (*SHAPE, HEADING),
    "points+speed": (*SHAPE, HEADING, SPEED),
    "points+speed+width": NAMES,
}


def columns(names: Sequence[str]) -> list[int]:
    """Finds the places of some values in the full list.

    Args:
        names: Names from ``VALUES``, for example ``SETS["core"]``.
    """
    return [NAMES.index(name) for name in names]


def scaled(values: torch.Tensor) -> torch.Tensor:
    """Turns metres, radians and m/s into what the network gives and the policy reads.

    Args:
        values: ``(cars, len(VALUES))`` from ``road_values``.
    """
    return (values - values.new_tensor(MIDDLE)) / values.new_tensor(SPREAD)


def in_units(outputs: torch.Tensor, names: Sequence[str] = NAMES) -> torch.Tensor:
    """Undoes ``scaled``: network outputs become metres, radians and m/s.

    Args:
        outputs: ``(cars, len(names))`` scaled values.
        names: Which values these are, for example ``SETS["core"]``.
    """
    places = columns(names)
    middle = outputs.new_tensor([MIDDLE[place] for place in places])
    spread = outputs.new_tensor([SPREAD[place] for place in places])
    return outputs * spread + middle


def road_values(
    track: MultiTrack,
    station: torch.Tensor,
    direction: torch.Tensor,
    position: torch.Tensor,
    yaw: torch.Tensor,
    speed: torch.Tensor,
) -> torch.Tensor:
    """Calculates every value of ``VALUES`` from the exact road.

    Args:
        track: The road of every car.
        station: ``(cars,)`` place of the car along the middle of the road, in metres.
        direction: ``(cars,)`` 1 when driving in the order of the road's points, else -1.
        position: ``(cars, 2)`` where the car is, in metres.
        yaw: ``(cars,)`` where the car points, in radians.
        speed: ``(cars,)`` forward speed in m/s.

    Returns:
        ``(cars, len(VALUES))`` in metres, radians and m/s, in the order of ``VALUES``.
    """
    places = (0.0, -DIRECTION_REACH_M, DIRECTION_REACH_M, *AHEAD_M)
    beside, behind, front, *ahead = track.lookahead_points_m(station, places, direction).unbind(1)
    road_yaw = torch.atan2(front[:, 1] - behind[:, 1], front[:, 0] - behind[:, 0])
    _, offset = seen_from(beside, road_yaw, position)
    points = [part for point in ahead for part in seen_from(position, yaw, point)]
    turned = yaw - road_yaw
    heading = torch.atan2(turned.sin(), turned.cos())
    return torch.stack((offset, *points, heading, speed, half_width(track, station)), dim=1)


def seen_from(
    origin: torch.Tensor, yaw: torch.Tensor, point: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expresses points as seen from a place that looks in some direction.

    Args:
        origin: ``(cars, 2)`` the place, in metres.
        yaw: ``(cars,)`` the direction, in radians.
        point: ``(cars, 2)`` the points, in metres.

    Returns:
        Metres to the front and metres to the left, ``(cars,)`` each.
    """
    east, north = (point - origin).unbind(1)
    cos, sin = yaw.cos(), yaw.sin()
    return cos * east + sin * north, cos * north - sin * east


def half_width(track: MultiTrack, station: torch.Tensor) -> torch.Tensor:
    """Reads half the road's width beside every car, in metres.

    Args:
        track: The road of every car.
        station: ``(cars,)`` place of the car along the middle of the road, in metres.
    """
    piece = piece_at(track, station)
    return track.half_width[track.variant_idx, piece]


def piece_at(track: MultiTrack, station: torch.Tensor) -> torch.Tensor:
    """Finds the straight piece of the road's middle that holds a place.

    Args:
        track: The road of every car.
        station: ``(cars,)`` metres along the middle of the road.
    """
    starts = track.cum_len[track.variant_idx]
    found = torch.searchsorted(starts, station[:, None].contiguous(), right=True) - 1
    return found.squeeze(1).clamp(min=0)


def nearest_station(
    track: MultiTrack, last: torch.Tensor, position: torch.Tensor
) -> torch.Tensor:
    """Finds the place on the middle of the road that is closest to each car.

    Args:
        track: The road of every car.
        last: ``(cars,)`` where that was a moment ago, in metres along the middle.
        position: ``(cars, 2)`` where the car is, in metres.

    Returns:
        ``(cars,)`` metres along the middle of the road, at most ``SEARCH_REACH_M`` from ``last``.
    """
    variant = track.variant_idx[:, None]
    count = track.n_wps_env[:, None]
    near = torch.arange(-SEARCHED_PIECES, SEARCHED_PIECES + 1, device=last.device)
    pieces = torch.remainder(piece_at(track, last)[:, None] + near, count)
    start = track.center[variant, pieces]
    step = track.center[variant, torch.remainder(pieces + 1, count)] - start
    length = step.norm(dim=2)
    half_lap = track.total_len_env[:, None] / 2
    begin = track.cum_len[variant, pieces] - last[:, None]  # counted from the last place
    begin = torch.remainder(begin + half_lap, 2 * half_lap) - half_lap
    in_reach = (begin <= SEARCH_REACH_M) & (begin + length >= -SEARCH_REACH_M)
    along = ((position[:, None] - start) * step).sum(2) / length
    lowest = (-SEARCH_REACH_M - begin).clamp(min=0)
    highest = torch.minimum(SEARCH_REACH_M - begin, length)
    along = torch.minimum(torch.maximum(along, lowest), highest)
    distance = (position[:, None] - start - step * (along / length)[..., None]).norm(dim=2)
    best = distance.where(in_reach, torch.inf).argmin(dim=1, keepdim=True)
    moved = (begin + along).gather(1, best).squeeze(1)
    return torch.remainder(last + moved, track.total_len_env)

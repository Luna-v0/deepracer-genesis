"""Finds tight bends on the exact road: how much it turns, and where such a bend begins.

A bend is tight when the road, averaged over 0.75 m, turns with a radius below 1 m.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deepracer_genesis.envs.track import MultiTrack

STEP_M = 0.05  # distance between the places that are looked at
TIGHT_RADIUS_M = 1.0
SHORTEST_BEND_M = 0.3  # shorter tight pieces are corners of the stored road, not bends
# The road's direction before a place is the line from 0.5 to 0.25 m behind it, and after
# it the line from 0.25 to 0.5 m ahead. The middles of these lines are 0.75 m apart.
LINE_STEPS = 5
OUTER_STEPS = 10
TURNED_OVER_M = 0.75


def turning(
    track: MultiTrack,
    station: torch.Tensor,
    direction: torch.Tensor,
    count: int,
    first_m: float = 0.0,
) -> torch.Tensor:
    """Measures how much the road turns at places ahead of every car.

    Args:
        track: The road of every car.
        station: ``(cars,)`` place along the middle of the road, in metres.
        direction: ``(cars,)`` 1 when driving in the order of the road's points, else -1.
        count: How many places, ``STEP_M`` apart.
        first_m: Distance from the car to the first place, in metres.

    Returns:
        ``(cars, count)`` radians per metre, never negative; 1 / radius in a round bend.
    """
    steps = torch.arange(-OUTER_STEPS, count + OUTER_STEPS, device=station.device)
    points = track.lookahead_points_m(station, first_m + steps * STEP_M, direction)
    lines = points[:, LINE_STEPS:] - points[:, :-LINE_STEPS]
    yaw = torch.atan2(lines[..., 1], lines[..., 0])
    turned = yaw[:, -count:] - yaw[:, :count]
    return torch.atan2(turned.sin(), turned.cos()).abs() / TURNED_OVER_M


def is_tight(turns: torch.Tensor) -> torch.Tensor:
    """Says where the road's radius is below ``TIGHT_RADIUS_M``.

    Args:
        turns: Radians per metre, from ``turning``.
    """
    return turns > 1 / TIGHT_RADIUS_M


def in_tight_bend(
    track: MultiTrack, station: torch.Tensor, direction: torch.Tensor, ahead_m: float
) -> torch.Tensor:
    """Says whether a tight bend goes on for ``SHORTEST_BEND_M`` from a place ahead.

    When this changes from False to True, the place has just reached the bend's entry.

    Args:
        track: The road of every car.
        station: ``(cars,)`` place along the middle of the road, in metres.
        direction: ``(cars,)`` 1 when driving in the order of the road's points, else -1.
        ahead_m: Distance from the car to the place, in metres; 0 is the car's own place.
    """
    count = round(SHORTEST_BEND_M / STEP_M)
    return is_tight(turning(track, station, direction, count, ahead_m)).all(1)

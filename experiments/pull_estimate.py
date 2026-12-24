"""Finds a car's pull while it drives, from how the road moves between two pictures.

The sent commands say how far the car should have turned. The road's points say how far it did
turn. A lasting difference is the car's pull; the driver then steers against it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from math import inf
from typing import TYPE_CHECKING

import torch

from experiments.car_steering import CarSteering
from experiments.delay_aware_pursuit import DECISION_S
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.pure_pursuit import FULL_SPEED
from experiments.pure_pursuit import POINT_SCALE_M
from experiments.pure_pursuit import ROAD_COLUMNS
from experiments.pure_pursuit import WHEELBASE_M
from experiments.waypoint_policy_features import POINTS
from experiments.waypoint_policy_features import CameraFeatures

if TYPE_CHECKING:
    from tensordict import TensorDict

SEEN_POINTS = 4  # the camera network gives points at 0.5, 1.0, 1.5 and 2.0 m
LARGEST_TURN = 0.3  # rad between two pictures; more is a reading error
LEAST_SPACING_M = 0.1  # closer points come from a bend that the cubic cannot follow
KEPT_COMMANDS = 6  # 0.42 s, longer than any delay


def road_points(observations: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
    """Reads the road's middle in metres: ``(cars, 4)`` forward and to the left."""
    state = observations["state"]
    first_x = state.shape[1] - ROAD_COLUMNS
    x = state[:, first_x : first_x + SEEN_POINTS]
    y = state[:, first_x + POINTS : first_x + POINTS + SEEN_POINTS]
    return x * POINT_SCALE_M, y * POINT_SCALE_M


def pursue(
    rule: DelayAwarePursuit, observations: TensorDict, steering: CarSteering
) -> torch.Tensor:
    """Drives with the delay-aware rule on a car whose steering is known.

    Args:
        rule: The waypoint, gain, speed and delay to use.
        observations: What the policies see.
        steering: What is known about the cars.

    Returns:
        ``(cars, 2)`` steering and speed commands.
    """
    state = observations["state"]
    x, y = (points[:, rule.waypoint] for points in road_points(observations))
    sent = state[:, CameraFeatures.road_dim : state.shape[1] - ROAD_COLUMNS : 2]
    forward, left, turn = rule.motion(steering.angles(sent))
    x, y = x - forward, y - left
    ahead = torch.cos(turn) * x + torch.sin(turn) * y
    aside = torch.cos(turn) * y - torch.sin(turn) * x
    angle = rule.gain * torch.atan(2 * WHEELBASE_M * aside / (ahead**2 + aside**2))
    steer = steering.commands(angle)
    return torch.stack((steer, torch.full_like(steer, FULL_SPEED)), dim=1)


@dataclass(frozen=True)
class InformedPursuit:
    """The delay-aware rule with the true steering of every car: the best that is possible.

    Attributes:
        rule: The waypoint, gain, speed and delay to use.
        steering: Gives the true steering at this moment.
    """

    rule: DelayAwarePursuit
    steering: Callable[[], CarSteering]

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        return pursue(self.rule, observations, self.steering())


@dataclass
class OffsetIntegralPursuit:
    """The delay-aware rule that steers more and more against a lasting sideways offset.

    Attributes:
        rule: The waypoint, gain, speed and delay to use.
        rate: Degrees of pull learned per half road width of offset and second.
        limit_deg: Largest pull to each side that it may learn.
        pull_deg: Learned pull of every car; 0.0 before the first decision.
    """

    rule: DelayAwarePursuit
    rate: float
    limit_deg: float = inf
    pull_deg: torch.Tensor | float = 0.0

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        offset = observations["state"][:, 0]
        learned = self.pull_deg + self.rate * DECISION_S * offset
        self.pull_deg = learned.clamp(-self.limit_deg, self.limit_deg)
        return pursue(self.rule, observations, CarSteering.with_pull(self.pull_deg))

    def fresh(self) -> OffsetIntegralPursuit:
        """Returns the same driver, which knows nothing about its cars yet."""
        return replace(self, pull_deg=0.0)

    def restart(self, cars: torch.Tensor) -> None:
        """Forgets the pull of some cars, because new ones took their place.

        Args:
            cars: ``(cars,)`` nonzero for each new car.
        """
        self.pull_deg = torch.where(cars.bool(), 0.0, self.pull_deg)

    def memory(self) -> torch.Tensor:
        """Returns the learned pull of every car as a share of its limit, ``(cars, 1)``."""
        return self.pull_deg[:, None] / self.limit_deg


@dataclass
class PullEstimatingPursuit:
    """The delay-aware rule that learns each car's pull from the movement of the road.

    Attributes:
        rule: The waypoint, gain, speed and delay to use.
        least_weight: How much one new measurement counts in the long run, for example 0.05.
        wait: Decisions before the first measurement, while the car speeds up.
        pull_deg: ``(cars,)`` learned pull.
        sent: ``(cars, 6)`` steering commands sent so far, the newest first.
        points: The road's points at the previous decision.
        decisions: How many decisions were made.
    """

    rule: DelayAwarePursuit
    least_weight: float
    wait: int
    pull_deg: torch.Tensor = field(default_factory=lambda: torch.zeros(1))
    sent: torch.Tensor = field(default_factory=lambda: torch.zeros(1, KEPT_COMMANDS))
    points: tuple[torch.Tensor, torch.Tensor] | None = None
    decisions: int = 0

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        points = road_points(observations)
        if self.points is None:
            self.start(points[0])
        elif self.decisions >= self.wait:
            self.learn(points)
        commands = pursue(self.rule, observations, CarSteering.with_pull(self.pull_deg))
        self.sent = torch.cat((commands[:, :1], self.sent[:, :-1]), dim=1)
        self.points = points
        self.decisions += 1
        return commands

    def start(self, like: torch.Tensor) -> None:
        """Begins with cars that steer like ours and have not been sent any command."""
        self.pull_deg = like.new_zeros(len(like))
        self.sent = like.new_zeros(len(like), KEPT_COMMANDS)

    def learn(self, points: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Improves the pull with the road's movement since the previous decision.

        Args:
            points: The road's points at this decision.
        """
        angles = CarSteering.with_pull(self.pull_deg).angles(self.sent)
        moved = self.rule.motion_between(angles, -DECISION_S, 0.0)
        extra_turn = self.extra_turn(points, moved).clamp(-LARGEST_TURN, LARGEST_TURN)
        extra_angle = extra_turn * WHEELBASE_M / (self.rule.speed * DECISION_S)
        weight = max(self.least_weight, 1 / (self.decisions - self.wait + 4))
        self.pull_deg = self.pull_deg + weight * extra_angle.rad2deg()

    def extra_turn(
        self,
        points: tuple[torch.Tensor, torch.Tensor],
        moved: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Measures how much further left each car turned than expected, in radians.

        Args:
            points: The road's points at this decision.
            moved: Expected movement since the previous one: forward, left, radians left.
        """
        return turn_error(self.points, points, moved)


def turn_error(
    before: tuple[torch.Tensor, torch.Tensor],
    now: tuple[torch.Tensor, torch.Tensor],
    moved: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Measures how much further left a car turned than its commands say.

    Args:
        before: The road's points at the previous decision, forward and left in metres.
        now: The road's points at this decision.
        moved: Expected movement in between: metres forward, metres left, radians left.

    Returns:
        ``(cars,)`` radians; 0 where the road's points do not allow a measurement.
    """
    x, y = (values[:, :-1] for values in now)  # the last point has left the old picture's range
    forward, left, turn = (value[:, None] for value in moved)
    old_x = forward + torch.cos(turn) * x - torch.sin(turn) * y
    old_y = left + torch.sin(turn) * x + torch.cos(turn) * y
    aside = old_y - cubic_through(*before, old_x)
    centred = old_x - old_x.mean(dim=1, keepdim=True)
    slope = (centred * aside).sum(dim=1) / (centred**2).sum(dim=1)
    usable = (before[0].diff(dim=1) > LEAST_SPACING_M).all(dim=1) & slope.isfinite()
    return torch.where(usable, -slope, 0.0)


def cubic_through(x: torch.Tensor, y: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """Evaluates the cubic through four points (Lagrange's formula).

    Args:
        x: ``(cars, 4)`` positions of the points.
        y: ``(cars, 4)`` values of the points.
        at: ``(cars, places)`` where to evaluate it.
    """
    total = torch.zeros_like(at)
    for point in range(SEEN_POINTS):
        others = [other for other in range(SEEN_POINTS) if other != point]
        share = torch.ones_like(at)
        for other in others:
            share = share * (at - x[:, [other]]) / (x[:, [point]] - x[:, [other]])
        total = total + share * y[:, [point]]
    return total

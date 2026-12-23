"""A steering PI loop on the gyroscope: the car turns as much as the driver wanted.

It wraps any driver, for example a trained policy. The driver keeps steering a car like ours,
and the loop hides how the real wheels differ from it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from math import radians
from typing import TYPE_CHECKING

import torch

from experiments.delay_aware_pursuit import DECISION_S
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.delay_aware_pursuit import steering_angle
from experiments.pull_estimate import KEPT_COMMANDS
from experiments.pure_pursuit import ROAD_COLUMNS
from experiments.pure_pursuit import WHEELBASE_M
from experiments.pure_pursuit import steering_command
from experiments.waypoint_policy_features import CameraFeatures

if TYPE_CHECKING:
    from tensordict import TensorDict

    from experiments.learned_correction import Driver

LARGEST_LASTING = radians(10.0)  # the wheels of no random car are further off
LEAST_SPEED = 0.3  # m/s; below it a car turns too little to measure its steering


@dataclass(frozen=True)
class LoopGains:
    """How strongly the loop answers a wrong turn.

    Attributes:
        now: Share of the present error that is corrected at once (the P of a PID).
        lasting: Share of the error that is added to the lasting correction at every
            decision (the I of a PID).
    """

    now: float
    lasting: float


@dataclass
class TurnRateLoop:
    """Corrects a driver's steering until the car turns as the driver wanted.

    Attributes:
        driver: Gives the wanted commands, for example a policy.
        car: Our car's model of movement: its speed and delay.
        gains: How strongly to correct.
        turned: Measures the radians turned since the previous decision.
        speed: Gives ``(cars,)`` speeds in m/s; the assumed one or a measured one.
        wait: Decisions before the first correction, while the car speeds up.
        wanted: ``(cars, 6)`` steering commands that the driver wanted, the newest first.
        lasting: ``(cars,)`` radians of steering that the loop always adds.
        decisions: How many decisions were made.
    """

    driver: Driver
    car: DelayAwarePursuit
    gains: LoopGains
    turned: Callable[[], torch.Tensor]
    speed: Callable[[], torch.Tensor]
    wait: int
    wanted: torch.Tensor = field(default_factory=lambda: torch.zeros(1, KEPT_COMMANDS))
    lasting: torch.Tensor = field(default_factory=lambda: torch.zeros(1))
    decisions: int = 0

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        if self.decisions == 0:
            self.start(observations["state"])
        error = self.angle_error() if self.decisions >= self.wait else 0 * self.lasting
        self.lasting = (self.lasting + self.gains.lasting * error).clamp(
            -LARGEST_LASTING, LARGEST_LASTING
        )
        commands = self.driver(as_wanted(observations, self.wanted))
        self.wanted = torch.cat((commands[:, :1], self.wanted[:, :-1]), dim=1)
        self.decisions += 1
        angle = steering_angle(commands[:, 0]) + self.gains.now * error + self.lasting
        return torch.cat((steering_command(angle.rad2deg())[:, None], commands[:, 1:]), dim=1)

    def start(self, like: torch.Tensor) -> None:
        """Begins without any wanted command and without a correction."""
        self.wanted = like.new_zeros(len(like), KEPT_COMMANDS)
        self.lasting = like.new_zeros(len(like))

    def angle_error(self) -> torch.Tensor:
        """Finds how many radians further left the wheels should have pointed."""
        distance = self.speed().clamp(min=LEAST_SPEED) * DECISION_S
        assumed_distance = self.car.speed * DECISION_S
        planned_turn = self.car.motion_between(steering_angle(self.wanted), -DECISION_S, 0.0)[2]
        return (planned_turn / assumed_distance - self.turned() / distance) * WHEELBASE_M


def as_wanted(observations: TensorDict, wanted: torch.Tensor) -> TensorDict:
    """Shows a driver its own commands instead of the corrected ones.

    Args:
        observations: What the car sees, with the commands that were really sent.
        wanted: ``(cars, commands)`` steering commands of the driver, the newest first.
    """
    state = observations["state"].clone()
    steering = state[:, CameraFeatures.road_dim : state.shape[1] - ROAD_COLUMNS : 2]
    steering.copy_(wanted[:, : steering.shape[1]])
    changed = observations.copy()
    changed["state"] = state
    return changed

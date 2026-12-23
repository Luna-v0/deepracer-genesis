"""Pure pursuit that knows its commands arrive late.

It first works out where the car will be when a new command takes effect, from the commands
that are still on their way, and then steers from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from deepracer_genesis.measurements import real_steer_curve
from experiments.pure_pursuit import POINT_SCALE_M
from experiments.pure_pursuit import ROAD_COLUMNS
from experiments.pure_pursuit import WHEELBASE_M
from experiments.pure_pursuit import pursuit_command
from experiments.waypoint_policy_features import POINTS
from experiments.waypoint_policy_features import CameraFeatures

if TYPE_CHECKING:
    from tensordict import TensorDict

DECISION_S = 0.07


@dataclass(frozen=True)
class DelayAwarePursuit:
    """Steers towards one waypoint from where the car will be after the delay.

    Attributes:
        waypoint: Which waypoint to aim at: 0 is 0.5 m ahead, 3 is 2.0 m ahead.
        gain: Factor on the steering angle; 1 is plain pure pursuit.
        speed: Assumed speed in m/s; the car has no speed sensor.
        delay_s: Assumed time from a decision until the car follows it.
    """

    waypoint: int
    gain: float
    speed: float
    delay_s: float

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        state = observations["state"]
        first_x = state.shape[1] - ROAD_COLUMNS
        x = state[:, first_x + self.waypoint] * POINT_SCALE_M
        y = state[:, first_x + POINTS + self.waypoint] * POINT_SCALE_M
        sent_steering = state[:, CameraFeatures.road_dim : first_x : 2]
        forward, left, turn = self.motion(steering_angle(sent_steering))
        x, y = x - forward, y - left
        ahead = torch.cos(turn) * x + torch.sin(turn) * y
        aside = torch.cos(turn) * y - torch.sin(turn) * x
        return pursuit_command(ahead, aside, self.gain)

    def motion(self, angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Works out how the car moves until a new command takes effect.

        Args:
            angles: ``(cars, commands)`` steering angles in radians, the newest first.

        Returns:
            Metres forward, metres to the left, and radians turned to the left.
        """
        forward, left, turn = torch.zeros(3, len(angles), device=angles.device)
        for angle, seconds in zip(angles.T.flip(0), self.times(angles.shape[1]), strict=True):
            distance = self.speed * seconds
            bend = distance * torch.tan(angle) / WHEELBASE_M
            forward = forward + distance * torch.cos(turn + bend / 2)
            left = left + distance * torch.sin(turn + bend / 2)
            turn = turn + bend
        return forward, left, turn

    def times(self, commands: int) -> list[float]:
        """Lists how long the car still follows each sent command, in seconds, oldest first.

        Args:
            commands: How many sent commands are known.
        """
        return [
            max(0.0, min(DECISION_S, self.delay_s - (age - 1) * DECISION_S))
            for age in range(commands, 0, -1)
        ]


def steering_angle(command: torch.Tensor) -> torch.Tensor:
    """Finds the wheels' angle in radians for a steering command, on our car as measured.

    Args:
        command: Steering commands between -1 (right) and 1 (left).
    """
    commands, angles = zip(*real_steer_curve(), strict=True)
    found = np.radians(np.interp(command.cpu().numpy(), commands, angles))
    return torch.as_tensor(found, dtype=command.dtype, device=command.device)

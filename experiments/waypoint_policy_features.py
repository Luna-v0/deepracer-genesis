"""Fixed-width state observations for the waypoint policy pilot."""

from __future__ import annotations

from math import pi

# isort: split
from math import radians

# isort: split
from math import sqrt
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.functional import pad

from deepracer_genesis.physics.limits import MAX_SPEED
from experiments.sight_speed_features import POINTS

# isort: split
from experiments.sight_speed_features import SightFeatures

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

ARMS = {
    "A2": (2, 1.00),
    "A4": (4, 0.50),
    "A8": (8, 0.25),
    "A6": (6, 0.50),
    "A10": (10, 0.45),
}
STATE_DIM = 8


class WaypointFeatures(SightFeatures):
    """Sample only valid distances and then pad the body-frame coordinates."""

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.count = self.preview.numel()
        self.mask = (torch.arange(POINTS, device=env.device) < self.count).float()
        self.mask = self.mask.expand(env.num_envs, -1)

    def _preview_offsets(self) -> torch.Tensor:
        count, spacing = ARMS[self.params["arm"]]
        return torch.arange(1, count + 1, device=self.env.device) * spacing

    @property
    def dim(self) -> int:
        return self.dim_for(lookahead_k=POINTS, params=self.params)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return STATE_DIM + 3 * POINTS

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        return (
            "v_forward/4, v_lateral, yaw_rate/5, local_lateral/0.5, "
            "sin(local_heading_error), cos(local_heading_error), chosen_action[2], "
            "body_x[10]/3, body_y[10]/3, validity[10]"
        )

    def compute(self) -> torch.Tensor:
        obs = super().compute()
        state, x, y = obs.split((STATE_DIM, self.count, self.count), dim=1)
        padding = (0, POINTS - self.count)
        return torch.cat((state, pad(x, padding), pad(y, padding), self.mask), dim=1)


class WaypointActionFeatures(WaypointFeatures):
    """Expose waypoints and the most recent commands.

    Attributes:
        sees_sent_commands: True for what the policy sent; False for what the car follows
            now, after the delay, which a real car cannot know.
        remembered: How many of them.
    """

    sees_sent_commands = False
    remembered = 2

    road_layout = ""
    road_dim = 0

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.history = torch.zeros((env.num_envs, 2 * self.remembered), device=env.device)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return cls.road_dim + 2 * cls.remembered + 3 * POINTS

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        commands = "actions" if cls.sees_sent_commands else "applied_actions"
        return (
            f"{cls.road_layout}{commands}[{2 * cls.remembered}], "
            "body_x[10]/3, body_y[10]/3, validity[10]"
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        self.history[env_ids] = 0.0

    def _road_state(
        self,
        lateral: torch.Tensor,
        heading_sin: torch.Tensor,
        heading_cos: torch.Tensor,
        y: torch.Tensor,
        new_step: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        return (), y

    def compute(self) -> torch.Tensor:
        step = self.env.episode_length_buf
        new_step = self.previous_step != step
        env = self.env
        newest = env.actions if self.sees_sent_commands else env.applied_actions
        command = torch.cat((newest, self.history[:, :-2]), dim=1)
        self.history.copy_(
            torch.where((new_step & (step > 0))[:, None], command, self.history)
        )
        lateral, heading_sin, heading_cos, x, y = self._geometry()
        state, y = self._road_state(lateral, heading_sin, heading_cos, y, new_step)
        padding = (0, POINTS - self.count)
        return torch.cat(
            (*state, self.history, pad(x / 3, padding), pad(y / 3, padding), self.mask),
            dim=1,
        )


class CameraFeatures(WaypointActionFeatures):
    """Add local lateral offset and heading to waypoints and applied commands."""

    road_layout = (
        "local_lateral/0.5, sin(local_heading_error), cos(local_heading_error), "
    )
    road_dim = 3

    def _road_state(
        self,
        lateral: torch.Tensor,
        heading_sin: torch.Tensor,
        heading_cos: torch.Tensor,
        y: torch.Tensor,
        new_step: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        return ((lateral / 0.5)[:, None], heading_sin[:, None], heading_cos[:, None]), y


class NoisyCameraFeatures(CameraFeatures):
    """Perturb the camera-derived channels with W4-sized Gaussian errors."""

    # W4 seed rows from docs/experiments/waypoints_camera_RESULT.md, in metres.
    reference_mae_m = (
        (0.103 + 0.110 + 0.112) / 3,
        (0.109 + 0.112 + 0.114) / 3,
        (0.130 + 0.135 + 0.136) / 3,
        (0.191 + 0.200 + 0.197) / 3,
    )
    speed_noise_std: tuple[float, ...] = ()

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        count, spacing = ARMS[params["arm"]]
        waypoint_mae = np.interp(
            np.arange(1, count + 1) * spacing,
            (0.5, 1.0, 1.5, 2.0),
            self.reference_mae_m,
        )
        # The pilot has no local-offset MAE. Use the nearest waypoint's error.
        mae = (*waypoint_mae, self.reference_mae_m[0], radians(12.8))
        mae_to_sd = sqrt(pi / 2)
        self.std = torch.tensor(
            (*(value * mae_to_sd for value in mae), *self.speed_noise_std),
            device=env.device,
            dtype=torch.float32,
        )
        self.bias = torch.zeros((env.num_envs, self.std.numel()), device=env.device)
        self.step_noise = torch.zeros_like(self.bias)

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        generator = self.env._obs_noise_gen
        if generator is not None:
            self.bias[env_ids] = (
                torch.randn(
                    (len(env_ids), self.std.numel()),
                    device=self.env.device,
                    generator=generator,
                )
                * self.std
                * 0.5
            )
        else:
            # The pilot constructor has not attached its seeded scenario bank.
            self.bias[env_ids] = 0.0
        self.step_noise[env_ids] = 0.0

    def _next_noise(self, rows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Draws this step's error in units of ``std``: here new and independent every step."""
        return torch.randn(
            (len(rows), self.step_noise.shape[1]),
            device=self.env.device,
            generator=generator,
        )

    def _road_state(
        self,
        lateral: torch.Tensor,
        heading_sin: torch.Tensor,
        heading_cos: torch.Tensor,
        y: torch.Tensor,
        new_step: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        generator = self.env._obs_noise_gen
        if generator is not None:
            update = new_step.nonzero().flatten()
            self.step_noise[update] = self._next_noise(update, generator)
        geometry = slice(self.count + 2)
        error = (
            self.step_noise[:, geometry] * self.std[geometry] + self.bias[:, geometry]
        )
        waypoint_y, lateral_error, heading_error = error.split(
            (self.count, 1, 1), dim=1
        )
        heading = (
            torch.atan2(heading_sin[:, None], heading_cos[:, None]) + heading_error
        )
        return (
            (lateral[:, None] + lateral_error) / 0.5,
            heading.sin(),
            heading.cos(),
        ), y + waypoint_y


class NoisyCameraSpeedFeatures(NoisyCameraFeatures):
    """Perturb forward speed with 15% step noise and 7.5% episode gain bias."""

    road_layout = f"{CameraFeatures.road_layout}noisy_v_forward/4, "
    road_dim = 4
    speed_noise_std = (0.15,)

    def _road_state(
        self,
        lateral: torch.Tensor,
        heading_sin: torch.Tensor,
        heading_cos: torch.Tensor,
        y: torch.Tensor,
        new_step: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        state, y = super()._road_state(lateral, heading_sin, heading_cos, y, new_step)
        error = self.step_noise[:, -1:] * self.std[-1] + self.bias[:, -1:]
        speed = self.env.v_forward[:, None] * (1 + error) / MAX_SPEED
        return (*state, speed), y


FEATURE_ARMS = {
    "F-full": WaypointFeatures,
    "F-cam": CameraFeatures,
    "F-cam-noisy": NoisyCameraFeatures,
    "F-wp": WaypointActionFeatures,
    "F-cam-speed": NoisyCameraSpeedFeatures,
}

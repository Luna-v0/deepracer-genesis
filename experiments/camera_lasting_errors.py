"""Training errors that behave like the camera network's: they last and hit all waypoints."""

from __future__ import annotations

from math import sqrt
from typing import TYPE_CHECKING

import torch

from experiments.waypoint_policy_features import NoisyCameraFeatures

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

# Measured on the mixed network (s4mix/mix_long) driving at 1.0 m/s, logs/chain/error_traces.
# Order: left metres of the waypoints at 0.5, 1.0, 1.5 and 2.0 m, lateral (m), heading (rad).
ERROR_STD = (0.05, 0.07, 0.09, 0.13, 0.05, 0.16)
KEPT_PER_STEP = 0.82  # correlation between the errors of two decisions, 70 ms apart
CORRELATION = (
    (1.00, 0.79, 0.59, 0.40, -0.45, -0.24),
    (0.79, 1.00, 0.83, 0.46, -0.34, -0.17),
    (0.59, 0.83, 1.00, 0.73, -0.30, -0.11),
    (0.40, 0.46, 0.73, 1.00, -0.13, -0.17),
    (-0.45, -0.34, -0.30, -0.13, 1.00, -0.42),
    (-0.24, -0.17, -0.11, -0.17, -0.42, 1.00),
)


class LastingErrorFeatures(NoisyCameraFeatures):
    """Camera inputs whose errors fade over about five decisions instead of one.

    Attributes:
        size: Factor on the measured error size.
        mix: Turns independent draws into errors with the measured correlation.
    """

    size = 1.0

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        measured = torch.tensor(ERROR_STD, device=env.device) * self.size
        # The base class adds a constant error per lap of half this size, so shrink both
        # until their sum has the measured size.
        self.std = measured / sqrt(1 + 0.5**2)
        self.mix = torch.linalg.cholesky(torch.tensor(CORRELATION, device=env.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        generator = self.env._obs_noise_gen
        if generator is not None:
            self.step_noise[env_ids] = self._fresh(env_ids, generator)

    def _next_noise(self, rows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        fresh = self._fresh(rows, generator)
        return KEPT_PER_STEP * self.step_noise[rows] + sqrt(1 - KEPT_PER_STEP**2) * fresh

    def _fresh(self, rows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return super()._next_noise(rows, generator) @ self.mix.T


class DoubleLastingErrorFeatures(LastingErrorFeatures):
    """The same with errors twice as large, as a safety margin for the real room."""

    size = 2.0


LASTING_ARMS = {
    "F-cam-lasting": LastingErrorFeatures,
    "F-cam-lasting-x2": DoubleLastingErrorFeatures,
}

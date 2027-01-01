"""A camera simulator that draws every car once per step, also when cars restart."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from deepracer_genesis.envs.vision_env import VisionDeepRacerEnv

if TYPE_CHECKING:
    from tensordict import TensorDict


class DrawOnceCars(VisionDeepRacerEnv):
    """The usual simulator draws all cars, restarts some, and then draws all cars again.

    This one waits with drawing until something reads the pictures, normally after the
    restarts. Inside a step, read pictures through ``camera_stack`` only.
    """

    def __init__(self, num_envs: int, env_cfg: dict) -> None:
        self._stepping = False
        self._picture_due = False
        super().__init__(num_envs, env_cfg)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self._stepping = True
        try:
            return super().step(actions)
        finally:
            self._stepping = False

    @property
    def camera_stack(self) -> torch.Tensor | None:
        """The newest pictures; a feature set that reads them early gets them early."""
        self._draw_if_due()
        return super().camera_stack

    def _observe_camera(self, env_ids: torch.Tensor | None = None) -> None:
        if self._stepping and env_ids is None:
            self._picture_due = True
        elif not self._picture_due:
            super()._observe_camera(env_ids)

    def _draw_if_due(self) -> None:
        """Draws the step's picture; restarted cars begin a new history, as ``reset_idx`` asked."""
        if self._picture_due:
            self._picture_due = False
            super()._observe_camera()

    def _obs_groups(self) -> dict[str, torch.Tensor]:
        self._draw_if_due()
        return super()._obs_groups()

"""Campaign-only failure rule for sustained low forward speed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

STALL_SPEED_MPS = 0.1
STALL_DURATION_S = 2.0


def with_stall_termination(
    base: type[VectorDeepRacerEnv],
) -> type[VectorDeepRacerEnv]:
    class StallPilotEnv(base):
        def _init_buffers(self, env_cfg: dict) -> None:
            self._last_moving_step = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            super()._init_buffers(env_cfg)

        def reset_idx(self, env_ids: torch.Tensor) -> None:
            super().reset_idx(env_ids)
            self._last_moving_step[env_ids] = 0

        def step(
            self, actions: torch.Tensor
        ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
            obs, reward, done, extras = super().step(actions)
            step = self.episode_length_buf
            slow = self.v_forward < STALL_SPEED_MPS
            self._last_moving_step.copy_(
                torch.where(slow, self._last_moving_step, step)
            )
            slow_since = self._last_moving_step.double() * self.dt
            delay = self._start_stop.get("throttle_start_delay_s")
            if delay is not None:
                slow_since = torch.maximum(slow_since, delay)

            # Ordinary terminals already reset in the base step and take precedence.
            stalled = (
                ~done & slow & (step.double() * self.dt > slow_since + STALL_DURATION_S)
            )
            self.step_info["stalled"] = stalled
            ids = stalled.nonzero(as_tuple=True)[0]
            if ids.numel():
                penalty = self.cfg["termination"]["crash_penalty"]
                reward[ids] += penalty
                self.episode_sums["crash_penalty"][ids] += penalty
                # The base step has already logged any other episodes that ended.
                prior_log = extras["log"]
                self.reset_idx(ids)
                other_count = done.sum()
                for key, value in extras["log"].items():
                    extras["log"][key] = (
                        value * ids.numel() + prior_log.get(key, 0.0) * other_count
                    ) / (ids.numel() + other_count)
                done |= stalled
                self._post_physics(ids)
                obs = self.get_observations()
            return obs, reward, done, extras

    return StallPilotEnv

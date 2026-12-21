"""Local centerline observations for the exploratory sight-speed pilot."""

from __future__ import annotations

import torch

from deepracer_genesis.envs.features import FeatureSet
from deepracer_genesis.physics.limits import MAX_SPEED

# isort: split
from deepracer_genesis.physics.limits import YAW_RATE_NORM

SIGHTS_M = (0.5, 1.0, 2.0, 3.0)
POINTS = 10
CURSOR_WINDOW_M = 0.48


class SightFeatures(FeatureSet):
    """Track a contiguous centerline slice using local motion and a spawn anchor."""

    def __init__(self, env, params: dict) -> None:
        super().__init__(env, params)
        self.preview = self._preview_offsets()
        self.cursor_offsets = torch.linspace(0, CURSOR_WINDOW_M, 5, device=env.device)
        self.chord = torch.tensor([0.0, -0.05], device=env.device)
        self.station = torch.zeros(env.num_envs, device=env.device)
        self.previous_pos = torch.zeros((env.num_envs, 2), device=env.device)
        self.previous_step = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )

    def _preview_offsets(self) -> torch.Tensor:
        sight = float(self.params["sight_m"])
        if sight not in SIGHTS_M:
            raise ValueError(f"Expected a sight distance in {SIGHTS_M}, got {sight}")
        return torch.arange(1, POINTS + 1, device=self.env.device) * (
            (sight - 0.001) / POINTS
        )

    @property
    def dim(self) -> int:
        return 8 + 2 * POINTS

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return 8 + 2 * POINTS

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        return (
            "v_forward/4, v_lateral, yaw_rate/5, local_lateral/0.5, "
            "sin(local_heading_error), cos(local_heading_error), chosen_action[2], "
            f"body_x[10]/3, body_y[10]/3 to {params['sight_m']} m"
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        env = self.env
        self.station[env_ids] = env.track.cum_len[
            env.track.variant_idx[env_ids], env.sight_spawn_waypoint[env_ids]
        ]
        self.previous_step[env_ids] = -1

    def _geometry(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        env = self.env
        track = env.track
        pos = env.base_pos[:, :2]
        look = track.lookahead_points_m
        chord = look(self.station, self.chord, env.dir_sign)
        tangent = chord[:, 0] - chord[:, 1]
        forward = ((pos - self.previous_pos) * tangent).sum(dim=1) >= 0
        walk = torch.where(forward, env.dir_sign, -env.dir_sign)
        # Project onto one side only. A forward projection reads up to 0.48 m
        # ahead of the old station and advances it. A reverse projection reads
        # up to the old station and can retreat by at most 0.48 m.
        nodes = look(self.station, self.cursor_offsets, walk)
        delta = nodes[:, 1:] - nodes[:, :-1]
        rel = pos[:, None] - nodes[:, :-1]
        fraction = (
            (rel * delta).sum(dim=2) / delta.square().sum(dim=2).clamp_min(1e-12)
        ).clamp(0.0, 1.0)
        dist_sq = (rel - fraction[..., None] * delta).square().sum(dim=2)
        segment = dist_sq.argmin(dim=1, keepdim=True)
        within = fraction.gather(1, segment).squeeze(1)
        delta_m = (segment.squeeze(1) + within) * self.cursor_offsets[1]
        step = env.episode_length_buf
        advance = (self.previous_step >= 0) & (self.previous_step != step)
        self.station = torch.remainder(
            self.station + torch.where(advance, walk * delta_m, 0.0),
            track.total_len_env,
        )
        self.previous_pos.copy_(pos)
        self.previous_step.copy_(step)

        offsets = torch.cat((self.chord, self.preview))
        points = look(self.station, offsets, env.dir_sign)
        center = points[:, 0]
        tangent = center - points[:, 1]
        tangent = tangent / tangent.norm(dim=1, keepdim=True).clamp_min(1e-8)
        cy = env.yaw.cos()
        sy = env.yaw.sin()
        tx, ty = tangent.unbind(dim=1)
        dx, dy = (pos - center).unbind(dim=1)
        rel_x, rel_y = (points[:, 2:] - pos[:, None]).unbind(dim=2)
        return (
            tx * dy - ty * dx,
            sy * tx - cy * ty,
            cy * tx + sy * ty,
            rel_x * cy[:, None] + rel_y * sy[:, None],
            -rel_x * sy[:, None] + rel_y * cy[:, None],
        )

    def compute(self) -> torch.Tensor:
        env = self.env
        lateral, heading_sin, heading_cos, x, y = self._geometry()
        state = torch.stack(
            (
                env.v_forward / MAX_SPEED,
                env.v_lateral,
                env.yaw_rate / YAW_RATE_NORM,
                lateral / 0.5,
                heading_sin,
                heading_cos,
            ),
            dim=1,
        )
        return torch.cat((state, env.actions, x / 3.0, y / 3.0), dim=1)

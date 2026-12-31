"""Camera-like inputs plus true motion channels: which missing input costs the clean laps?"""

from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.physics.limits import MAX_SPEED
from deepracer_genesis.physics.limits import YAW_RATE_NORM
from experiments.camera_blind_spot import BlindSpotFeatures
from experiments.camera_lasting_errors import LASTING_ARMS
from experiments.campaign import cell
from experiments.campaign import jobs
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.sent_commands import SENT_ARMS
from experiments.sent_commands import SentBlindSpotFeatures
from experiments.waypoint_policy_features import FEATURE_ARMS
from experiments.waypoint_policy_features import CameraFeatures
from experiments.waypoint_policy_features import NoisyCameraFeatures

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

CAR_VALUES = ("steer_offset_deg/5", "left_gain-1", "right_gain-1", "throttle_mps-2.2")


class CameraMotionFeatures(CameraFeatures):
    """Append the motion channels named in ``motion``, without noise."""

    motion: tuple[str, ...] = ()

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return super().dim_for(lookahead_k=lookahead_k, params=params) + len(cls.motion)

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        layout = super().layout_for(lookahead_k=lookahead_k, params=params)
        return ", ".join((layout, *cls.motion))

    def compute(self) -> torch.Tensor:
        env = self.env
        channels = {
            "v_forward/4": env.v_forward / MAX_SPEED,
            "v_lateral": env.v_lateral,
            "yaw_rate/5": env.yaw_rate / YAW_RATE_NORM,
        }
        return torch.cat(
            (super().compute(), *(channels[name][:, None] for name in self.motion)), dim=1
        )


class CameraTrueSpeedFeatures(CameraMotionFeatures):
    motion = ("v_forward/4",)


class CameraYawRateFeatures(CameraMotionFeatures):
    motion = ("yaw_rate/5",)


class CameraAllMotionFeatures(CameraMotionFeatures):
    motion = ("v_forward/4", "v_lateral", "yaw_rate/5")


class NoisyCameraAllMotionFeatures(CameraAllMotionFeatures, NoisyCameraFeatures):
    """Noisy camera inputs plus true speed, side speed and turn rate."""


class NoisyCameraYawRateFeatures(CameraYawRateFeatures, NoisyCameraFeatures):
    """Noisy camera inputs plus the true turn rate, as a gyroscope would give."""


class NoisyCameraStepsFeatures(NoisyCameraFeatures):
    """Noisy camera inputs plus the same readings of the last seven decisions.

    Needs no new sensor: motion shows in how the readings change.

    Attributes:
        recent: ``(cars, 8, 9)`` readings, oldest first and the current one last.
    """

    past_steps = 7
    # Columns of the base vector that change with motion: lateral, sin and cos of the
    # heading, the two applied commands, and the sideways position of the four waypoints.
    columns = (0, 1, 2, 3, 4, 17, 18, 19, 20)

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        shape = (env.num_envs, self.past_steps + 1, len(self.columns))
        self.recent = torch.zeros(shape, device=env.device)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        base = super().dim_for(lookahead_k=lookahead_k, params=params)
        return base + cls.past_steps * len(cls.columns)

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        layout = super().layout_for(lookahead_k=lookahead_k, params=params)
        return f"{layout}, {len(cls.columns)} readings x {cls.past_steps} past decisions"

    def compute(self) -> torch.Tensor:
        step = self.env.episode_length_buf
        new_step = self.previous_step != step  # false when a respawn makes us compute twice
        now = super().compute()
        reading = now[:, self.columns]
        self._remember(reading, first=new_step & (step == 0), later=new_step & (step > 0))
        return torch.cat((now, self.recent[:, :-1].flatten(1)), dim=1)

    def _remember(self, reading: torch.Tensor, first: torch.Tensor, later: torch.Tensor) -> None:
        rolled = torch.cat((self.recent[:, 1:], reading[:, None]), dim=1)
        repeated = reading[:, None].expand_as(self.recent)
        kept = torch.where(later[:, None, None], rolled, self.recent)
        self.recent.copy_(torch.where(first[:, None, None], repeated, kept))


class HalfNoisyCameraFeatures(NoisyCameraFeatures):
    """Camera inputs with half the measured error: what would a better network win?"""

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.std = self.std * 0.5


class NoisyCameraKnownCarFeatures(NoisyCameraFeatures):
    """Noisy camera inputs plus the car's true steering and throttle values.

    An upper limit, not for the real car: what could a memory of past steps win at most?
    """

    extra = CAR_VALUES

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return super().dim_for(lookahead_k=lookahead_k, params=params) + len(cls.extra)

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        layout = super().layout_for(lookahead_k=lookahead_k, params=params)
        return ", ".join((layout, *cls.extra))

    def compute(self) -> torch.Tensor:
        return torch.cat((super().compute(), car_values(self.env)), dim=1)


class OracleFeatures(CameraAllMotionFeatures):
    """Everything about the car and a long look at the road, all exact.

    Not for the real car: the best driver with these inputs is the yardstick for the others.

    Attributes:
        ahead_m: Distances of the road points along the middle of the road, in metres. The far
            ones leave room to brake from 4 m/s.
    """

    sees_sent_commands = True
    remembered = 4
    ahead_m = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0, 9.0)
    extra = (*CAR_VALUES, "half_width/0.5")

    def _preview_offsets(self) -> torch.Tensor:
        return torch.tensor(self.ahead_m, device=self.env.device)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return super().dim_for(lookahead_k=lookahead_k, params=params) + len(cls.extra)

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        layout = super().layout_for(lookahead_k=lookahead_k, params=params)
        return ", ".join((layout, *cls.extra))

    def compute(self) -> torch.Tensor:
        half_width = self.env.half_width.reshape(-1, 1) / 0.5
        return torch.cat((super().compute(), car_values(self.env), half_width), dim=1)


def car_values(env: VectorDeepRacerEnv) -> torch.Tensor:
    """Reads the true steering and throttle values of every car, ``(cars, 4)``."""
    return torch.stack(
        (
            env._steer_curve_off_deg / 5,
            env._steer_curve_g_l - 1,
            env._steer_curve_g_r - 1,
            env._throttle_mps.flatten() - 2.2,
        ),
        dim=1,
    )


class ShortRoadHistoryFeatures(NoisyCameraStepsFeatures, SentBlindSpotFeatures):
    """The blind spot, with the road readings of the last five decisions (0.35 s)."""

    past_steps = 4


class LongRoadHistoryFeatures(ShortRoadHistoryFeatures):
    """Fifteen readings (1 s), the number that Sony's Ace robot uses."""

    past_steps = 14


MOTION_ARMS = {
    "F-cam+v": CameraTrueSpeedFeatures,
    "F-cam+yaw": CameraYawRateFeatures,
    "F-cam+motion": CameraAllMotionFeatures,
    "F-cam-noisy+car": NoisyCameraKnownCarFeatures,
    "F-cam-noisy+motion": NoisyCameraAllMotionFeatures,
    "F-cam-half-noise": HalfNoisyCameraFeatures,
    "F-cam-noisy+yaw": NoisyCameraYawRateFeatures,
    "F-cam-noisy+steps": NoisyCameraStepsFeatures,
    **LASTING_ARMS,
    "F-cam-blind": BlindSpotFeatures,
    **SENT_ARMS,
    "F-cam-blind-sent+5": ShortRoadHistoryFeatures,
    "F-cam-blind-sent+15": LongRoadHistoryFeatures,
    "oracle": OracleFeatures,
    **dict.fromkeys(INPUTS, RoadSetFeatures),
}


# Seeds 5-9, for questions where five runs differ too much. The campaign keeps its own five.
CAMPAIGN_SEEDS = jobs.SEEDS
FIRST_EXTRA_SEEDS = (1093846217, 402771593, 1850236409, 677120381, 1529904763)
# For policies that train together; drawn once, so they never change.
MORE_SEEDS = tuple(Random(20261223).sample(range(1, 2**31 - 1), 70))
EXTRA_SEEDS = (*FIRST_EXTRA_SEEDS, *MORE_SEEDS)


def register() -> None:
    """Make the diagnostic arms and extra seeds valid without touching the campaign list."""
    jobs.SEEDS = cell.SEEDS = (*CAMPAIGN_SEEDS, *EXTRA_SEEDS)
    FEATURE_ARMS.update(MOTION_ARMS)
    jobs.ARMS = (*jobs.ARMS, *MOTION_ARMS)

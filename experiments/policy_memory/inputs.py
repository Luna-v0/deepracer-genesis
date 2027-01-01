"""What the policies see: 12 decisions of road values and commands, with errors by place.

Every arm gets the same inputs from the simulator; its network picks what it may use.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from experiments.camera_motion_features import MOTION_ARMS
from experiments.feature_match.errors import NoErrors
from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import Inputs
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.feature_match.road_values import SETS
from experiments.feature_match.road_values import scaled
from experiments.policy_memory.settings import BIN_M
from experiments.policy_memory.settings import DECISIONS
from experiments.policy_memory.settings import ERRORS
from experiments.policy_memory.settings import VALUES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

EXACT, TRAINING, TEST, UNSEEN = "exact", "training-looks", "test-looks", "unseen-tracks"
WITHOUT_GROSS, ONLY_GROSS = "test-looks-without-gross", "test-looks-only-gross"
RECORDED = (TRAINING, TEST, WITHOUT_GROSS, ONLY_GROSS, UNSEEN)
VALUE_COUNT = len(SETS[VALUES])
ROW = VALUE_COUNT + COMMAND_SIZE  # one decision: its values and the command sent before it


def error_file(kind: str) -> Path:
    """Names the file of one kind of recorded errors."""
    return ERRORS / f"{kind}.npz"


def input_name(kind: str) -> str:
    """Names the inputs with one kind of errors, as the trainings and tests use it."""
    return f"{VALUES}-memory-{kind}"


class PlaceErrors:
    """Gives the error that was made at the same place of the same track in a recorded drive.

    Attributes:
        errors: ``(moments + 1, len(NAMES))`` recorded errors; the last row is zero.
        moments: ``(drives + 1, places)`` which moment belongs to each 0.1 m of road; the last
            drive has no errors.
        first: ``(cars' tracks, 2)`` first drive of a track against and along its points.
        count: The same: how many drives; 0 is a direction without recordings.
        drive: ``(cars,)`` which drive each car follows.
    """

    def __init__(
        self, file: Path, tracks: Sequence[str], cars: int, device: torch.device
    ) -> None:
        """Loads the errors.

        Args:
            file: From ``recordings.write_errors``.
            tracks: Names of the simulator's tracks, in its order.
            cars: Number of cars.
            device: Where to calculate.
        """
        with np.load(file) as saved:
            places = [saved["tracks"].tolist().index(name) for name in tracks]
            self.errors = torch.tensor(saved["errors"], device=device)
            self.moments = torch.tensor(saved["moments"], device=device).long()
            self.first = torch.tensor(saved["first"][places], device=device).long()
            self.count = torch.tensor(saved["count"][places], device=device).long()
        self.drive = torch.full((cars,), len(self.moments) - 1, device=device)

    def choose(
        self, cars: torch.Tensor, track: torch.Tensor, sign: torch.Tensor, share: torch.Tensor
    ) -> None:
        """Gives cars a recorded drive in their own direction.

        Args:
            cars: Numbers of the cars.
            track: ``(all cars,)`` numbers of their tracks.
            sign: ``(all cars,)`` 1 along the points of the track, -1 against them.
            share: ``(cars,)`` random numbers from 0 to 1 that choose the drive.
        """
        where = track[cars], (sign[cars] > 0).long()
        count = self.count[where]
        chosen = self.first[where] + (share * count).long()
        self.drive[cars] = torch.where(count > 0, chosen, len(self.moments) - 1)

    def at(self, station: torch.Tensor) -> torch.Tensor:
        """Reads the errors.

        Args:
            station: ``(cars,)`` metres along the middle of the road.

        Returns:
            ``(cars, len(NAMES))`` in metres.
        """
        place = (station / BIN_M).long().clamp(max=self.moments.shape[1] - 1)
        return self.errors[self.moments[self.drive, place]]


class MemoryInputs(RoadSetFeatures):
    """Values and commands of the last ``DECISIONS`` decisions, the newest first.

    Attributes:
        replay: Gives the errors, or None for exact values.
        share: ``(cars,)`` which recorded drives the cars get at a start, from 0 to 1; None
            draws them. Tests set it, so that every policy meets the same errors.
        window: ``(cars, DECISIONS, ROW)`` what was seen; at a start the first reading fills it.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.replay = None
        if params["inputs"] != input_name(EXACT):
            file = error_file(params["inputs"].removeprefix(f"{VALUES}-memory-"))
            self.replay = PlaceErrors(file, env.track.names, env.num_envs, env.device)
        self.share: torch.Tensor | None = None
        self.window = torch.zeros((env.num_envs, DECISIONS, ROW), device=env.device)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return DECISIONS * ROW

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        names = ", ".join(SETS[VALUES])
        return f"({names}, last sent steering and speed) x {DECISIONS} decisions, newest first"

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        env = self.env
        if self.replay is None or env._obs_noise_gen is None:  # None while it is being built
            return
        if self.share is None:
            share = torch.rand(len(env_ids), device=env.device, generator=env._obs_noise_gen)
        else:
            share = self.share[env_ids]
        self.replay.choose(env_ids, env.track.variant_idx, env.dir_sign, share)

    def compute(self) -> torch.Tensor:
        exact = self.exact()  # finds the station too
        later = self._next_decision()
        wrong = 0.0 if self.replay is None else self.replay.at(self.station)
        values = scaled(exact + wrong)[:, self.columns]
        now = torch.cat((values, self.sent[:, :COMMAND_SIZE]), dim=1)[:, None]
        past = torch.where(later[:, None, None], self.window[:, :-1], self.window[:, 1:])
        started = self.env.episode_length_buf == 0
        past = torch.where(started[:, None, None], now, past)
        self.window = torch.cat((now, past), dim=1)
        return self.window.flatten(1)


# Makes the inputs valid, also in a new process that imports this module.
for _kind in (EXACT, *RECORDED):
    INPUTS[input_name(_kind)] = Inputs(SETS[VALUES], NoErrors)  # MemoryInputs adds its own
    MOTION_ARMS[input_name(_kind)] = MemoryInputs

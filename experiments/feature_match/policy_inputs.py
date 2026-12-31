"""What a policy sees: the values of one set, exact or with errors, and its last commands."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.envs.features import FeatureSet
from experiments.feature_match.errors import LastingErrors
from experiments.feature_match.errors import NoErrors
from experiments.feature_match.errors import RealSizeErrors
from experiments.feature_match.errors import RecordedErrors
from experiments.feature_match.road_values import SETS
from experiments.feature_match.road_values import columns
from experiments.feature_match.road_values import nearest_station
from experiments.feature_match.road_values import road_values
from experiments.feature_match.road_values import scaled
from experiments.feature_match.settings import CAMERA_ERRORS
from experiments.feature_match.settings import REPLAYED_OWN_ERRORS

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

SENT_COMMANDS = 4  # 0.28 s, more than the longest delay of 0.18 s
COMMAND_SIZE = 2  # steering and speed
ERRORS = {
    "exact": NoErrors,
    "noisy": LastingErrors,
    "recorded": RecordedErrors,
    "real-size": RealSizeErrors,
}


@dataclass(frozen=True)
class Inputs:
    """What one kind of policy sees.

    Attributes:
        names: The values, for example ``SETS["core"]``.
        errors: Which errors are added to them; built from the number of cars and the device.
    """

    names: tuple[str, ...]
    errors: Callable[[int, torch.device], NoErrors]


# "core-exact", "core-noisy", "core-recorded", "core+speed-exact", ...
INPUTS = {
    f"{set_name}-{kind}": Inputs(names, errors)
    for set_name, names in SETS.items()
    for kind, errors in ERRORS.items()
}
# "shape-own", "points-own": recorded errors of the networks that learned only this set.
OWN = "own"
INPUTS |= {
    f"{name}-{OWN}": Inputs(
        SETS[name],
        partial(RecordedErrors, file=REPLAYED_OWN_ERRORS / f"{name}.npz", needed=SETS[name]),
    )
    for name in ("shape", "points")
}
# "shape-recorded-camera", ...: recorded with random cameras, colours and look as well.
RECORDED_CAMERA = "recorded-camera"
INPUTS |= {
    f"{name}-{RECORDED_CAMERA}": Inputs(names, partial(RecordedErrors, file=CAMERA_ERRORS))
    for name, names in SETS.items()
}


class RoadSetFeatures(FeatureSet):
    """The scaled values of one set, then the last four sent commands, the newest first.

    The network gives the same scaled values, so its output can take their place unchanged.

    Attributes:
        columns: Places of the set's values in the full list.
        station: ``(cars,)`` place of each car along the middle of the road, in metres.
        sent: ``(cars, 8)`` the last four steering and speed commands.
        added: Gives the errors of every value.
        previous_step: ``(cars,)`` the decision that was seen last; -1 after a start.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        inputs = INPUTS[params["inputs"]]
        self.columns = columns(inputs.names)
        self.station = torch.zeros(env.num_envs, device=env.device)
        self.sent = torch.zeros((env.num_envs, COMMAND_SIZE * SENT_COMMANDS), device=env.device)
        self.added = inputs.errors(env.num_envs, env.device)
        self.previous_step = torch.full((env.num_envs,), -1, device=env.device)

    @property
    def dim(self) -> int:
        return self.dim_for(lookahead_k=0, params=self.params)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return len(INPUTS[params["inputs"]].names) + COMMAND_SIZE * SENT_COMMANDS

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        names = ", ".join(INPUTS[params["inputs"]].names)
        return f"{names}, sent steering and speed x {SENT_COMMANDS}, newest first"

    def reset(self, env_ids: torch.Tensor) -> None:
        env = self.env
        start = env.sight_spawn_waypoint[env_ids]
        self.station[env_ids] = env.track.cum_len[env.track.variant_idx[env_ids], start]
        self.sent[env_ids] = 0.0
        self.previous_step[env_ids] = -1
        if env._obs_noise_gen is not None:  # it is missing while the simulator is being built
            self.added.restart(env_ids, env._obs_noise_gen)

    def compute(self) -> torch.Tensor:
        self._next_decision()
        seen = scaled(self.exact() + self.added.now)[:, self.columns]
        return torch.cat((seen, self.sent), dim=1)

    def exact(self) -> torch.Tensor:
        """Calculates every value without errors, ``(cars, len(VALUES))``, in its unit."""
        env = self.env
        position = env.base_pos[:, :2]
        self.station = nearest_station(env.track, self.station, position)
        return road_values(
            env.track, self.station, env.dir_sign, position, env.yaw, env.v_forward
        )

    def _next_decision(self) -> torch.Tensor:
        """Remembers the newest command and moves the errors on, once per decision.

        Returns:
            ``(cars,)`` which cars drove on since the last call, without those that start.
        """
        step = self.env.episode_length_buf
        later = (self.previous_step != step) & (step > 0)
        moved_on = torch.cat((self.env.actions, self.sent[:, :-COMMAND_SIZE]), dim=1)
        self.sent = torch.where(later[:, None], moved_on, self.sent)
        if self.env._obs_noise_gen is not None:
            self.added.advance(later.nonzero().flatten(), self.env._obs_noise_gen)
        self.previous_step = step.clone()
        return later

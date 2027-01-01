"""The policy inputs of the study when the camera network reads them from pictures."""

from __future__ import annotations

from json import loads
from math import pi
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from deepracer_genesis.perception.model import load_checkpoint
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.feature_match.road_values import HEADING
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import VALUES
from experiments.feature_match.road_values import columns
from experiments.feature_match.road_values import in_units
from experiments.feature_match.road_values import scaled

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.named_sets.looks import LapLook

NETWORK = "network"  # the values come from the camera network; else as in the training


class PictureFeatures(RoadSetFeatures):
    """Fills the inputs of ``RoadSetFeatures`` with what a network reads from the pictures.

    Attributes:
        source: ``NETWORK``, or anything else for the inputs that the policy was trained with.
        network: The camera network in use, or None.
        read: Names of the values that this network reads, in the order of its outputs.
        errors: Per step, the network's mean absolute error of each of ``error_names``.
        trace: Per step, what was read and the truth, or None to keep nothing.
        look: Changes the pictures before the network reads them, or None.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.source = ""
        self.network = None
        self.read = NAMES
        self.errors: list[torch.Tensor] = []
        self.trace: list[tuple[torch.Tensor, ...]] | None = None
        self.look: LapLook | None = None

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        if self.look is not None:
            self.look.restart(env_ids)

    @property
    def error_names(self) -> tuple[str, ...]:
        """Name and unit of every value that the network reads, for example "offset_m"."""
        return tuple(f"{NAMES[place]}_{VALUES[place].unit}" for place in columns(self.read))

    def load_network(self, file: Path) -> None:
        """Takes a camera network into use.

        Args:
            file: The saved network; ``metrics.json`` beside it tells which values it reads.

        Raises:
            ValueError: If the policy needs a value that this network does not read.
        """
        read = tuple(loads((file.parent / "metrics.json").read_text())["values"])
        missing = [NAMES[place] for place in self.columns if NAMES[place] not in read]
        if missing:
            raise ValueError(f"The policy needs {missing}, but {file} reads only {read}")
        self.read = read
        self.network = load_checkpoint(file, str(self.env.device)).to(self.env.device)

    def compute(self) -> torch.Tensor:
        if self.source != NETWORK:
            return super().compute()
        moved = self._next_decision()
        truth = self.exact()
        # The network was trained on 160x120 pictures: averages of 2x2 pixels.
        pictures = avg_pool2d(self.env.camera_stack, 2)
        if self.look is not None:
            pose = torch.cat((self.env.base_pos[:, :2], self.env.yaw[:, None]), dim=1)
            pictures = self.look(pictures, pose, moved)
        outputs = self.network(pictures)
        places = columns(self.read)
        seen = torch.full_like(truth, torch.nan)  # a value that is not read is never a number
        seen[:, places] = in_units(outputs, self.read)
        gap = reading_error(seen, truth)
        self.errors.append(gap[:, places].abs().mean(0))
        if self.trace is not None:
            self.trace.append((self.env.episode_length_buf.clone(), gap, truth))
        return torch.cat((scaled(seen)[:, self.columns], self.sent), dim=1)

    def save_trace(self, path: Path) -> None:
        """Writes the error and the truth of every value, for every step and car.

        Args:
            path: The ``.npz`` file to write.
        """
        step, gap, truth = (torch.stack(column).cpu().numpy() for column in zip(*self.trace))
        np.savez_compressed(path, names=NAMES, step=step, error=gap, truth=truth)


def reading_error(seen: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Subtracts the truth from what was read; angles stay between -pi and pi.

    Args:
        seen: ``(cars, len(VALUES))`` in metres, radians and m/s.
        truth: The same shape.
    """
    gap = seen - truth
    heading = NAMES.index(HEADING)
    gap[:, heading] = torch.remainder(gap[:, heading] + pi, 2 * pi) - pi
    return gap

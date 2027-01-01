"""Trained drivers of all three ways, each as one network from pictures to commands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch.nn import Module

from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.perception.model import load_checkpoint
from experiments.camera_drivers import saved_driver
from experiments.camera_networks import CAMERA
from experiments.camera_networks import read_all
from experiments.driver_inputs import SENT_COMMANDS
from experiments.feature_match.road_values import SETS
from experiments.mindr_train import describe
from experiments.speed_step.readers import STATE
from experiments.speed_step.readers import saved_policy
from experiments.speed_step.settings import SMALLER

if TYPE_CHECKING:
    from experiments.camera_drivers import CameraDriverRun
    from deepracer_genesis.experiment.spec import ExperimentSpec

POLICY_INPUTS = len(SETS[SMALLER]) + 8  # the road values and four sent commands


@dataclass(frozen=True)
class SavedDriver:
    """Files of one trained driver.

    Attributes:
        name: Unique label in the results.
        policy: What gives the commands: the whole driver, or the second half of a two-part one.
        reader: The network that reads the road for ``policy``, or None if it sees the pictures.
    """

    name: str
    policy: Path
    reader: Path | None = None


class TwoPartDriver(Module):
    """Reads the road from the pictures, then gives the values to a policy.

    Attributes:
        reader: Pictures to the scaled values of the set "shape".
        policy: These values and the sent commands to steering and speed.
    """

    def __init__(self, reader: Module, policy: Module) -> None:
        super().__init__()
        self.reader = reader
        self.policy = policy

    def forward(self, seen: TensorDict) -> torch.Tensor:
        """Gives the commands.

        Args:
            seen: Byte pictures and the last four sent commands, newest first.
        """
        values = read_all(self.reader, seen[CAMERA])
        state = torch.cat((values, seen[SENT_COMMANDS]), dim=1)
        return self.policy(TensorDict({STATE: state}, [len(state)], device=state.device))


def load(
    driver: SavedDriver, run: CameraDriverRun, spec: ExperimentSpec, seen: TensorDict
) -> Module:
    """Loads a driver.

    Args:
        driver: Its files.
        run: Settings of the test.
        spec: The test's description, from ``with_pictures``.
        seen: What some cars see, for the sizes of the inputs and the device.
    """
    if driver.reader is None:
        return saved_driver(driver.policy, spec, seen)
    training, _ = describe(run.state_run, run.plant)
    layers = spec_to_train_cfg(training)["actor"]
    layers = {name: value for name, value in layers.items() if name != "class_name"}
    reader = load_checkpoint(driver.reader, str(seen.device)).to(seen.device).eval()
    policy = saved_policy(driver.policy, POLICY_INPUTS, layers, seen.device)
    return TwoPartDriver(reader, policy).eval()

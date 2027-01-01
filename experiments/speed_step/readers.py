"""Many policies with many camera networks in one simulator, all on the same cars."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from json import loads
from typing import TYPE_CHECKING

import numpy as np
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch.nn.functional import avg_pool2d

from deepracer_genesis.perception.model import load_checkpoint
from experiments.feature_match.picture_inputs import NETWORK
from experiments.feature_match.picture_inputs import PictureFeatures
from experiments.feature_match.picture_inputs import reading_error
from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import SENT_COMMANDS
from experiments.feature_match.recorded_errors import first_drive
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import SETS
from experiments.feature_match.road_values import SPEED
from experiments.feature_match.road_values import columns
from experiments.feature_match.road_values import in_units
from experiments.feature_match.road_values import scaled
from experiments.stacked_ppo import StackedNetwork

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

STATE = "state"  # name of the policy inputs in the simulator's observations
SPEED_PLACE = NAMES.index(SPEED)


@dataclass(frozen=True)
class Driver:
    """One policy with the network that reads the road for it.

    Attributes:
        name: Unique label in the results.
        values: The set of values that both use, a key of ``SETS``.
        policy: Its ``model.pt``.
        network: Its ``perception.pt``; ``metrics.json`` beside it names the values it reads.
        starts: Which block of cars and starts it drives; drivers with the same number share it.
        exact_speed: Whether the speed comes from the simulator instead of the network.
    """

    name: str
    values: str
    policy: Path
    network: Path
    starts: int = 0
    exact_speed: bool = False


@dataclass(frozen=True)
class Reader:
    """A camera network and the cars that it serves.

    Attributes:
        network: Gives scaled values from ``(cars, 12, 120, 160)`` pictures.
        places: ``(values,)`` places of these values in ``NAMES``.
        names: Their names.
        cars: Numbers of the cars.
    """

    network: torch.nn.Module
    places: torch.Tensor
    names: tuple[str, ...]
    cars: torch.Tensor


class ManyReaders(PictureFeatures):
    """All values as each car's own network reads them, then the last four sent commands.

    A value that a car's network does not read is 0; ``ManyPolicies`` never gives it to a policy.

    Attributes:
        readers: The networks in use; none until ``give_networks``.
        is_read: ``(cars, len(NAMES))`` which values each car's network reads.
        exact_speed: ``(cars,)`` which cars get the true speed.
        kept: Per step the step number, the error and the truth, or None to keep nothing.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.readers: list[Reader] = []
        self.is_read = torch.zeros(
            (env.num_envs, len(NAMES)), dtype=torch.bool, device=env.device
        )
        self.exact_speed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.kept: list[tuple[torch.Tensor, ...]] | None = None

    def give_networks(self, drivers: Sequence[Driver], cars: torch.Tensor) -> None:
        """Takes the drivers' networks into use; from now on the simulator draws pictures.

        Args:
            drivers: Who drives.
            cars: ``(drivers, cars)`` numbers of each driver's cars.
        """
        self.readers = [
            self._reader(file, drivers, cars)
            for file in dict.fromkeys(driver.network for driver in drivers)
        ]
        for reader in self.readers:
            self.is_read[reader.cars[:, None], reader.places] = True
        for driver, own in zip(drivers, cars, strict=True):
            self.exact_speed[own] = driver.exact_speed
        self.source = NETWORK

    def _reader(self, file: Path, drivers: Sequence[Driver], cars: torch.Tensor) -> Reader:
        rows = [row for row, driver in enumerate(drivers) if driver.network == file]
        names = tuple(loads((file.parent / "metrics.json").read_text())["values"])
        for row in rows:
            if names != SETS[drivers[row].values]:
                raise ValueError(f"{file} reads {names}, not the set {drivers[row].values}")
        device = self.env.device
        network = load_checkpoint(file, str(device)).to(device).eval()
        places = torch.tensor(columns(names), device=device)
        return Reader(network, places, names, cars[rows].flatten())

    def compute(self) -> torch.Tensor:
        if self.source != NETWORK:
            return super().compute()
        self._next_decision()
        truth = self.exact()
        seen = self._read(truth)
        if self.kept is not None:
            step = self.env.episode_length_buf.clone()
            self.kept.append((step, reading_error(seen, truth), truth))
        speed = seen[:, SPEED_PLACE]
        seen[:, SPEED_PLACE] = torch.where(self.exact_speed, truth[:, SPEED_PLACE], speed)
        # The simulator ends a drive whose inputs are not numbers, so unread values become 0.
        values = torch.where(self.is_read, scaled(seen), 0.0)
        return torch.cat((values, self.sent), dim=1)

    def _read(self, truth: torch.Tensor) -> torch.Tensor:
        # The networks were trained on 160x120 pictures: averages of 2x2 pixels.
        pictures = avg_pool2d(self.env.camera_stack, 2)
        seen = torch.full_like(truth, torch.nan)
        for reader in self.readers:
            outputs = reader.network(pictures[reader.cars])
            seen[reader.cars[:, None], reader.places] = in_units(outputs, reader.names)
        return seen

    def save_errors(self, path: Path, cars: torch.Tensor) -> None:
        """Writes the errors and the truth of the first drives of some cars, one after another.

        Args:
            path: The ``.npz`` file to write.
            cars: Numbers of the cars.
        """
        step, error, truth = (
            torch.stack(column)[:, cars].cpu().numpy() for column in zip(*self.kept, strict=True)
        )
        drives = [first_drive(step[:, car]) for car in range(len(cars))]
        ends = np.zeros(sum(len(drive) for drive in drives), dtype=bool)
        ends[np.cumsum([len(drive) for drive in drives]) - 1] = True
        np.savez_compressed(
            path,
            names=NAMES,
            errors=np.concatenate([error[drive, car] for car, drive in enumerate(drives)]),
            truth=np.concatenate([truth[drive, car] for car, drive in enumerate(drives)]),
            ends=ends,
        )


class ManyPolicies:
    """Lets every policy drive its own cars with the values of its own set.

    Attributes:
        groups: Per set of values the policies, the places of their inputs in the observation,
            and the ``(policies, cars)`` numbers of their cars.
    """

    def __init__(self, drivers: Sequence[Driver], cars: torch.Tensor, layers: dict) -> None:
        """Loads the policies.

        Args:
            drivers: Who drives.
            cars: ``(drivers, cars)`` numbers of each driver's cars.
            layers: Settings of ``MLPModel`` that all policies share.
        """
        self.groups = []
        for values in dict.fromkeys(driver.values for driver in drivers):
            rows = [row for row, driver in enumerate(drivers) if driver.values == values]
            places = input_places(values)
            models = [
                saved_policy(drivers[row].policy, len(places), layers, cars.device) for row in rows
            ]
            self.groups.append((StackedNetwork(models), places, cars[rows]))

    def __call__(self, seen: TensorDict) -> torch.Tensor:
        state = seen[STATE]
        commands = torch.empty((len(state), COMMAND_SIZE), device=state.device)
        for networks, places, cars in self.groups:
            commands[cars] = networks(state[cars][..., places])
        return commands


def input_places(values: str) -> list[int]:
    """Finds the inputs of a policy in the observation of ``ManyReaders``.

    Args:
        values: Its set of values, a key of ``SETS``.
    """
    sent = range(len(NAMES), len(NAMES) + COMMAND_SIZE * SENT_COMMANDS)
    return [*columns(SETS[values]), *sent]


def saved_policy(file: Path, inputs: int, layers: dict, device: torch.device) -> MLPModel:
    """Loads the driving network of a saved policy.

    Args:
        file: A ``model.pt``.
        inputs: How many numbers it reads.
        layers: Settings of ``MLPModel``.
        device: Where to put it.
    """
    example = TensorDict({STATE: torch.zeros((1, inputs), device=device)}, [1], device=device)
    own = deepcopy(layers)  # the model changes its settings
    model = MLPModel(example, {"actor": [STATE]}, "actor", COMMAND_SIZE, **own).to(device)
    saved = torch.load(file, map_location=device, weights_only=True)
    model.load_state_dict(saved["actor_state_dict"])
    return model.eval()

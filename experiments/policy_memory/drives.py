"""Drives trained policies with errors by place; every policy meets the same cars and errors."""

from __future__ import annotations

from dataclasses import replace
from json import dumps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from experiments.input_errors.ladder import FULL_LOCK
from experiments.mindr_train import DrivingTest
from experiments.named_sets.training import prepare
from experiments.policy_memory.inputs import EXACT
from experiments.policy_memory.inputs import ONLY_GROSS
from experiments.policy_memory.inputs import TEST
from experiments.policy_memory.inputs import UNSEEN
from experiments.policy_memory.inputs import VALUE_COUNT
from experiments.policy_memory.inputs import WITHOUT_GROSS
from experiments.policy_memory.inputs import input_name
from experiments.policy_memory.networks import ALL
from experiments.policy_memory.settings import CARS_SEED
from experiments.policy_memory.settings import SHARES_SEED
from experiments.policy_memory.settings import TEST_CARS
from experiments.policy_memory.training import ARMS
from experiments.policy_memory.training import settings_of
from experiments.shared_tests import give_same_cars
from experiments.shared_tests import make_policy_env
from experiments.shared_tests import test_spec
from experiments.shared_training import folder_of
from experiments.sight_speed_pilot import first_laps

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.policy_memory.networks import StackedToday
    from experiments.policy_memory.training import MemoryRun

DEVICES = {"gpu": "cuda", "cpu": "cpu"}  # the simulator's name -> PyTorch's
SAVED = ("terminal", "active_steps", "lap_fraction", "track_index")


class CountingPolicies:
    """Lets every policy drive its own cars and counts how it steers in the first lap.

    Attributes:
        networks: The policies.
        cars: ``(policies, cars)`` numbers of the cars.
        full_lock: ``(all cars,)`` answers with full steering.
        steering_change: ``(all cars,)`` sum of the changes from one answer to the next.
    """

    def __init__(self, networks: StackedToday, cars: torch.Tensor) -> None:
        self.networks = networks
        self.cars = cars
        self.steering = torch.zeros(cars.numel(), device=cars.device)
        self.change = torch.zeros_like(self.steering)
        self.full_lock = torch.zeros_like(self.steering)
        self.steering_change = torch.zeros_like(self.steering)

    def __call__(self, seen: TensorDict) -> torch.Tensor:
        commands = seen["state"].new_empty((self.cars.numel(), 2))
        commands[self.cars] = self.networks(self.networks.inputs(seen)[self.cars])
        self.steering = commands[:, 0].clamp(-1, 1)
        self.change = (self.steering - seen["state"][:, VALUE_COUNT]).abs()
        return commands

    def count(self, _station: torch.Tensor, active: torch.Tensor, _info: dict) -> None:
        """Counts for the cars that are still in their first lap, after every decision."""
        self.full_lock += active & (self.steering.abs() >= FULL_LOCK)
        self.steering_change += torch.where(active, self.change, 0.0)


def load(runs: Sequence[MemoryRun], device: str) -> StackedToday:
    """Loads the trained policies of one arm.

    Args:
        runs: Their trainings.
        device: Where they drive.
    """
    arm = ARMS[runs[0].memory]
    seen = TensorDict({"state": torch.zeros(1, len(ALL))}, batch_size=1)
    models = []
    for run in runs:
        settings = settings_of(run)
        network = settings["actor"]
        del network["class_name"]
        model = arm.model(seen, settings["obs_groups"], "actor", 2, **network)
        saved = torch.load(folder_of(run) / "model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["actor_state_dict"])
        models.append(model.to(device))
    return arm.stacked(models)


def same_errors(sim: VectorDeepRacerEnv, cars_per_track: int, policies: int) -> torch.Tensor:
    """Restarts the simulator so that every policy meets the same cars, starts and errors.

    Args:
        sim: The simulator.
        cars_per_track: Cars per track and policy.
        policies: How many policies drive.

    Returns:
        ``(policies, cars)`` numbers of the cars that each policy drives.
    """
    cars = give_same_cars(sim, cars_per_track, policies)
    random = torch.Generator().manual_seed(SHARES_SEED)
    share = torch.rand(cars.shape[1], generator=random).to(sim.device)
    every = torch.zeros(sim.num_envs, device=sim.device)
    every[cars] = share.expand(cars.shape)
    sim.feature_set.share = every
    return give_same_cars(sim, cars_per_track, policies)  # starts again, now with these errors


def drive(runs: Sequence[MemoryRun], errors: str, file: Path, cars: int = TEST_CARS) -> None:
    """Drives one first lap per car and policy and saves every lap. Needs a new process.

    Args:
        runs: Trained policies of one arm.
        errors: ``EXACT``, ``TEST``, ...: what is added to the road values.
        file: Receives the laps.
        cars: Cars per track and policy.
    """
    prepare()
    start = perf_counter()
    networks = load(runs, DEVICES[runs[0].backend])
    run = replace(runs[0], arm=input_name(errors))
    test = DrivingTest("unseen" if errors == UNSEEN else "training", cars, seed=CARS_SEED)
    sim = make_policy_env(test_spec(run, test, len(runs)), run.job, per_track_limit=True)
    own = same_errors(sim, cars, len(runs))
    replay = sim.feature_set.replay
    # False where the track has no recording in the car's direction: such laps do not count.
    counted = torch.ones(sim.num_envs, dtype=torch.bool, device=sim.device)
    if replay is not None:
        counted = replay.count[sim.track.variant_idx, (sim.dir_sign > 0).long()] > 0
    counted = counted.cpu()
    driver = CountingPolicies(networks, own)
    laps = first_laps(sim, driver, on_step=driver.count)
    facts = {name: torch.tensor(laps[name]) for name in SAVED}
    facts |= {"counted": counted, "full_lock": driver.full_lock.int().cpu(),
              "steering_change": driver.steering_change.cpu()}
    saved = {
        one.name: {name: values[rows].tolist() for name, values in facts.items()}
        for one, rows in zip(runs, own.cpu(), strict=True)
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    whole = {"tracks": laps["tracks"], "control_dt_s": laps["control_dt_s"], "policies": saved}
    file.write_text(dumps(whole))
    print(f"DONE {file.stem}: {sim.num_envs} cars, {perf_counter() - start:.0f} s", flush=True)


MAIN_TESTS = (TEST, EXACT, WITHOUT_GROSS, ONLY_GROSS, UNSEEN)

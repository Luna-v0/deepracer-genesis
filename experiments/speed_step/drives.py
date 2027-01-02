"""Drives many policies from pictures on one track, every one on the very same cars."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from json import dumps
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.seeding import seed_everything
from experiments.camera_chain import ChainTest
from experiments.camera_chain import build_sim
from experiments.camera_chain import camera_spec
from experiments.named_sets.runs import car_name
from experiments.named_sets.settings import PULL
from experiments.named_sets.training import prepare
from experiments.shared_tests import LAP_FACTS
from experiments.sight_speed_pilot import first_laps
from experiments.speed_step.inputs import EVERYTHING
from experiments.speed_step.readers import Driver
from experiments.speed_step.readers import ManyPolicies
from experiments.speed_step.settings import CAMERA
from experiments.speed_step.settings import LIMIT

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.named_sets.settings import RandomSet

GIB = 2**30


@dataclass(frozen=True)
class TrackDrives:
    """All drives of one simulator.

    Attributes:
        track: Name of the track.
        random_set: Which cars.
        drivers: Who drives.
        cars: Cars per driver; each has its own start, properties, camera height and tilt.
        seed: Decides starts, cars and cameras, together with the number of cars.
        file: The ``.json`` file to write; it exists only when everything is done.
        errors: Set of values -> file for the reading errors of its drivers, or None.
        backend: "gpu", or "cpu" for a small check (another, slower renderer).
        pull: How a random pull changes the steering, one of ``PULL_MODELS``.
    """

    track: str
    random_set: RandomSet
    drivers: tuple[Driver, ...]
    cars: int
    seed: int
    file: Path
    errors: dict[str, Path] | None = None
    backend: str = "gpu"
    pull: str = PULL


def start_places(drives: TrackDrives) -> list[int]:
    """Gives every car the number that decides its start and properties, driver after driver."""
    return [
        driver.starts * drives.cars + car for driver in drives.drivers for car in range(drives.cars)
    ]


def restart(sim: VectorDeepRacerEnv, places: list[int]) -> None:
    """Puts every car at its start; cars with the same number get the same start.

    Args:
        sim: The simulator.
        places: From ``start_places``.
    """
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_scenarios()
    sim._scenario_slots = list(places)
    sim.reset_idx(everyone)
    sim._post_physics(everyone)


def share_cameras(sim: VectorDeepRacerEnv, places: list[int]) -> list[list[float]]:
    """Gives cars with the same number the same camera height and tilt.

    Args:
        sim: The simulator.
        places: From ``start_places``.

    Returns:
        For every number its up shift in metres and the sine of its tilt, on the camera link.
    """
    first = [places.index(place) for place in places]
    mounts = sim.renderer.cam._attached_offset_T  # (cars, 4, 4), drawn when the simulator starts
    mounts[:] = mounts[first]
    chosen = mounts[[places.index(place) for place in sorted(set(places))]]
    return torch.stack((chosen[:, 2, 3], chosen[:, 2, 2]), dim=1).tolist()


def policy_layers(spec: ExperimentSpec) -> dict:
    """Reads the settings of the policies' networks, without the kind of network."""
    layers = spec_to_train_cfg(spec)["actor"]
    return {name: value for name, value in layers.items() if name != "class_name"}


def chain_test(drives: TrackDrives) -> ChainTest:
    """Describes the simulator of the drives for ``camera_spec`` and ``build_sim``.

    Args:
        drives: What to drive.
    """
    return ChainTest(
        drives.track,
        car_name(drives.random_set, drives.pull),
        (),
        drives.file.parent,
        cars=len(drives.drivers) * drives.cars,
        speed=LIMIT,
        scenario_seed=drives.seed,
        backend=drives.backend,
        arm=EVERYTHING,
        camera=CAMERA,
    )


@torch.inference_mode()
def drive_track(drives: TrackDrives) -> str:
    """Drives one first lap per car and writes the results. Needs a new process.

    Args:
        drives: What to drive.

    Returns:
        One line about time and memory.
    """
    started = perf_counter()
    prepare()
    seed_everything(drives.seed)
    test = chain_test(drives)
    spec = camera_spec(test)
    sim = build_sim(test, spec)
    places = start_places(drives)
    cars = torch.arange(sim.num_envs, device=sim.device).view(len(drives.drivers), drives.cars)
    cameras = share_cameras(sim, places)
    policies = ManyPolicies(drives.drivers, cars, policy_layers(spec))
    sim.feature_set.give_networks(drives.drivers, cars)
    sim.feature_set.kept = None if drives.errors is None else []
    restart(sim, places)
    laps = first_laps(sim, policies)
    save_errors(sim, drives, cars)
    save_laps(drives, laps, cameras)
    seconds = perf_counter() - started
    return f"{drives.file.parent.name} {drives.file.stem}: {seconds:.0f} s, {memory_in_use()}"


def save_errors(sim: VectorDeepRacerEnv, drives: TrackDrives, cars: torch.Tensor) -> None:
    """Writes one file with reading errors per set of values, if they are wanted.

    Args:
        sim: The simulator after the drives.
        drives: What was driven.
        cars: ``(drivers, cars)`` numbers of each driver's cars.
    """
    for values, path in (drives.errors or {}).items():
        rows = [row for row, driver in enumerate(drives.drivers) if driver.values == values]
        path.parent.mkdir(parents=True, exist_ok=True)
        sim.feature_set.save_errors(path, cars[rows].flatten())


def save_laps(drives: TrackDrives, laps: dict, cameras: list[list[float]]) -> None:
    """Writes the facts about every lap, driver by driver.

    Args:
        drives: What was driven.
        laps: From ``first_laps``.
        cameras: From ``share_cameras``.
    """
    cuts = [slice(row * drives.cars, (row + 1) * drives.cars) for row in range(len(drives.drivers))]
    results = {
        driver.name: {name: laps[name][cut] for name in LAP_FACTS}
        for driver, cut in zip(drives.drivers, cuts, strict=True)
    }
    report = {"track": drives.track, "cameras": cameras, "drivers": results}
    drives.file.parent.mkdir(parents=True, exist_ok=True)
    unfinished = drives.file.with_suffix(".part")
    unfinished.write_text(dumps(report))
    unfinished.replace(drives.file)


def memory_in_use() -> str:
    """Describes the memory of the graphics card, all programs together."""
    if not torch.cuda.is_available():
        return "no graphics card"
    free, total = torch.cuda.mem_get_info()
    return f"{(total - free) / GIB:.1f} of {total / GIB:.1f} GB in use"


def drive_missing(every: Sequence[TrackDrives], parallel: int = 1) -> None:
    """Drives what has no results yet, each simulator in a new process.

    Args:
        every: All drives.
        parallel: How many simulators share the graphics card.
    """
    missing = [drives for drives in every if not drives.file.exists()]
    print(f"{len(missing)} of {len(every)} simulators to drive", flush=True)
    with ProcessPoolExecutor(parallel, get_context("spawn"), max_tasks_per_child=1) as pool:
        for line in pool.map(drive_track, missing):
            print(line, flush=True)

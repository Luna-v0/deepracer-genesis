"""Records how readers misread tracks that they never saw, while policies drive with them.

As in the pilot every car has its own camera height (12.0-15.5 cm) and tilt (8.5-14.5 degrees).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.stages import RoadReader
from experiments.configs.speed_step_record_errors import join
from experiments.mindr_train import PLANTS
from experiments.named_sets.runs import car_name
from experiments.named_sets.settings import PULL_MODELS
from experiments.named_sets.settings import RANDOM_SETS
from experiments.speed_step.drives import TrackDrives
from experiments.speed_step.drives import drive_track
from experiments.speed_step.readers import Driver
from experiments.speed_step.settings import LIMIT

if TYPE_CHECKING:
    from deepracer_genesis.experiment import Pipeline
    from experiments.named_sets.settings import RandomSet

SEED = 20270104  # of starts, cars and cameras; every track has its own


@dataclass(frozen=True)
class Recording:
    """One recording of reading errors.

    Attributes:
        reader: The readers' experiment.
        driver: The experiment of the policies that drive.
        policies: Their saved networks.
        readers: Track -> a reader that never saw it.
        cars: Cars of each policy on each track.
        folder: Receives one file per track.
        backend: "gpu", or "cpu" for a small check.
    """

    reader: Pipeline
    driver: Pipeline
    policies: tuple[Path, ...]
    readers: dict[str, Path]
    cars: int
    folder: Path
    backend: str = "gpu"


def record_errors(recording: Recording, file: Path) -> None:
    """Drive on every track and join the errors into one file; finished tracks are kept.

    Args:
        recording: Who drives where.
        file: The ``.npz`` file to write.
    """
    every = [track_drives(recording, place) for place in range(len(recording.readers))]
    for drives in every:
        if not drives.file.exists():
            in_new_process(drive_track, drives)
    print(join([error for drives in every for error in drives.errors.values()], file))


def track_drives(recording: Recording, place: int) -> TrackDrives:
    """Describe the drives on one track for the pilot's program.

    Args:
        recording: Who drives where.
        place: Number of the track in ``recording.readers``.

    Returns:
        The drives; all policies have different cars and starts.
    """
    track, reader = list(recording.readers.items())[place]
    values = stage(recording.reader, RoadReader).values
    random_set, pull = named_cars(recording.driver)
    drivers = tuple(
        Driver(f"policy_{number}", values, policy, reader, starts=number)
        for number, policy in enumerate(recording.policies)
    )
    return TrackDrives(
        track,
        random_set,
        drivers,
        recording.cars,
        SEED + place,
        recording.folder / f"{track}.json",
        errors={values: recording.folder / f"{track}.npz"},
        backend=recording.backend,
        pull=pull,
    )


def named_cars(driver: Pipeline) -> tuple[RandomSet, str]:
    """Find the named set with the cars of a chain, because the pilot's program wants a name.

    Args:
        driver: The experiment of the policies that drive.

    Returns:
        For example DYNAMICS-SMALL, and how its cars pull, for example "scaled".

    Raises:
        ValueError: If no named set has these cars, or the speed limit is not the pilot's.
    """
    spec = description(driver, ())
    if spec.env.max_speed != LIMIT:
        raise ValueError(f"The recordings drive at most {LIMIT} m/s, not {spec.env.max_speed}")
    for random_set, pull in product(RANDOM_SETS, PULL_MODELS):
        if replace(spec.action_dr, **PLANTS[car_name(random_set, pull)]) == spec.action_dr:
            return random_set, pull
    raise ValueError("The recordings only know the cars of the named sets")


def readers_by_track(groups: Sequence[Sequence[str]], files: Sequence[Path]) -> dict[str, Path]:
    """Give every track the reader that learned without its group.

    Args:
        groups: Groups of tracks.
        files: For every group the reader that never saw it.

    Returns:
        Track -> reader.
    """
    return {
        track: file for group, file in zip(groups, files, strict=True) for track in group
    }

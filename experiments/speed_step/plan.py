"""Who drives where: the recording of the reading errors and the drives that decide."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

from experiments.named_sets.settings import DYNAMICS_SMALL
from experiments.speed_step.drives import TrackDrives
from experiments.speed_step.inputs import policy_file
from experiments.speed_step.inputs import policy_runs
from experiments.speed_step.readers import Driver
from experiments.speed_step.settings import DRIVES
from experiments.speed_step.settings import LARGER
from experiments.speed_step.settings import NETWORKS_PER_FOLD
from experiments.speed_step.settings import RANDOM_SETS
from experiments.speed_step.settings import RECORDINGS
from experiments.speed_step.settings import SEEDS
from experiments.speed_step.settings import TOGETHER
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.speed_step.settings import UNSEEN_TRACKS
from experiments.speed_step.settings import VALUES
from experiments.speed_step.settings import fold_of
from experiments.speed_step.settings import network_file

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from experiments.named_sets.settings import RandomSet

CARS = 3  # per policy, network and track
RECORDING_CARS = 4
RECORDING_SEEDS = range(8)  # policies of test C that drive while errors are recorded
RECORDING_CARS_SET = DYNAMICS_SMALL
FIRST_SEED = 20261228  # of the starts, cars and cameras; every track has its own
RECORDING_SEED = 20262228  # other starts than in the drives that decide
READ, EXACT_SPEED = "read", "exact-speed"  # where the speed comes from
WAYS = (*((values, READ) for values in VALUES), (LARGER, EXACT_SPEED))
NUMBERS = range(NETWORKS_PER_FOLD)
TRACKS = (*TRAINING_TRACKS, *UNSEEN_TRACKS)


def driver_name(values: str, speed: str, seed: int, number: int) -> str:
    """Names a driver in the result files, for example "shape+speed_read_s3_n1".

    Args:
        values: Its set of values.
        speed: ``READ`` or ``EXACT_SPEED``.
        seed: Number of the policy.
        number: Number of the network.
    """
    return f"{values}_{speed}_s{seed}_n{number}"


def drivers_on(track: str, random_set: RandomSet, seeds: Sequence[int]) -> tuple[Driver, ...]:
    """Lists the drivers of one simulator: every policy with every network of the track's group.

    Args:
        track: Where they drive.
        random_set: On which cars they drive and were trained.
        seeds: Numbers of the policies.
    """
    fold = fold_of(track)
    files = {
        values: [policy_file(run) for run in policy_runs(random_set, values, seeds)]
        for values in VALUES
    }
    return tuple(
        Driver(
            driver_name(values, speed, seed, number),
            values,
            files[values][place],
            network_file(values, fold, number),
            starts=number,
            exact_speed=speed == EXACT_SPEED,
        )
        for values, speed in WAYS
        for place, seed in enumerate(seeds)
        for number in NUMBERS
    )


def result_file(random_set: RandomSet, track: str, part: int) -> Path:
    """Names the results of one simulator.

    Args:
        random_set: Which cars.
        track: Name of the track.
        part: Which ``TOGETHER`` seeds.
    """
    return DRIVES / random_set.name / f"{track}_{part}.json"


def deciding_drives(tracks: Sequence[str]) -> list[TrackDrives]:
    """Lists the simulators for some tracks.

    Args:
        tracks: Training tracks (they decide) or unseen tracks (only reported).
    """
    parts = range(len(SEEDS) // TOGETHER)
    return [
        TrackDrives(
            track,
            random_set,
            drivers_on(track, random_set, SEEDS[part * TOGETHER : (part + 1) * TOGETHER]),
            CARS,
            FIRST_SEED + TRACKS.index(track),
            result_file(random_set, track, part),
        )
        for track, random_set, part in product(tracks, RANDOM_SETS, parts)
    ]


def error_file(track: str, values: str) -> Path:
    """Names the recorded reading errors of one set of values on one track."""
    return RECORDINGS / f"{track}_{values}.npz"


def recording(track: str) -> TrackDrives:
    """Describes the drives that record how the new networks misread a track they never saw.

    Args:
        track: Name of a training track.
    """
    fold = fold_of(track)
    drivers = tuple(
        Driver(
            driver_name(values, READ, run.seed_index, number),
            values,
            policy_file(run),
            network_file(values, fold, number),
            starts=number,
        )
        for values in VALUES
        for run in policy_runs(RECORDING_CARS_SET, values, RECORDING_SEEDS, of_test_c=True)
        for number in NUMBERS
    )
    return TrackDrives(
        track,
        RECORDING_CARS_SET,
        drivers,
        RECORDING_CARS,
        RECORDING_SEED + TRACKS.index(track),
        RECORDINGS / f"{track}.json",
        errors={values: error_file(track, values) for values in VALUES},
    )

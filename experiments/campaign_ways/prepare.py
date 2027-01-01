"""Makes what the campaign needs before it starts. Run it on the owner's PC, never by a worker.

Teachers now; readers and their errors after BEST_READER is set. Hours: PLAN.md, section 7.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING

from deepracer_genesis.campaign.pick import Fixed
from experiments.campaign_ways.chain import EXACT_DRIVER
from experiments.campaign_ways.chain import STATE_AND_TRUTH
from experiments.campaign_ways.chain import STATE_ONLY
from experiments.campaign_ways.chain import check_inputs
from experiments.campaign_ways.chain import check_stages
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.prepared import errors_file
from experiments.campaign_ways.prepared import make_folder
from experiments.campaign_ways.prepared import reader_file
from experiments.campaign_ways.question_1 import BEST_READER
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.question_1 import PREPARED
from experiments.campaign_ways.question_1 import RECORDING_CARS
from experiments.campaign_ways.question_1 import RECORDING_DRIVER
from experiments.campaign_ways.question_1 import RECORDING_DRIVERS
from experiments.campaign_ways.question_1 import SEEDS
from experiments.campaign_ways.question_1 import TEACHER
from experiments.campaign_ways.question_1 import road_reader
from experiments.campaign_ways.recording import Recording
from experiments.campaign_ways.recording import readers_by_track
from experiments.campaign_ways.recording import record_errors
from experiments.campaign_ways.road_policies import RoadPolicy
from experiments.campaign_ways.road_policies import train_group
from experiments.campaign_ways.road_reader import READER_FILE
from experiments.campaign_ways.road_reader import STORED
from experiments.campaign_ways.road_reader import save_reader
from experiments.campaign_ways.road_reader import study_of
from experiments.campaign_ways.road_reader import trained_reader
from experiments.campaign_ways.stages import DriverPolicy
from experiments.three_ways.inputs import prepare
from experiments.three_ways.stopping import part_file

if TYPE_CHECKING:
    from deepracer_genesis.experiment import Pipeline

Groups = Sequence[Sequence[str]]


def training_groups() -> list[list[tuple[str, ...]]]:
    """List every set of training tracks of the campaign, each in its groups.

    Returns:
        For every set the groups of tracks that belong to it.
    """
    plan = CAMPAIGN.plan
    splits = [
        plan.search_split(number, inner)[0]
        for number in CAMPAIGN.rounds
        for inner in plan.inner_fold_indices(number, CAMPAIGN.inner_folds)
    ]
    return [[fold for fold in plan.folds if set(fold) <= set(split)] for split in splits]


def tracks_of(groups: Groups) -> tuple[str, ...]:
    """Join groups of tracks.

    Args:
        groups: Groups of tracks.

    Returns:
        All their tracks.
    """
    return tuple(track for group in groups for track in group)


def make_policies(
    chain: Pipeline,
    tracks: tuple[str, ...],
    folder: Path,
    seeds: Sequence[int],
    steps: int = CAMPAIGN.search_steps,
) -> None:
    """Train policies with exact or made-up road values together, unless they are ready.

    Args:
        chain: Their experiment, for example the teacher's.
        tracks: The only tracks that they learn from.
        folder: Receives ``s<seed>.pt`` for every seed.
        seeds: Numbers of the repeats.
        steps: Driving steps of each policy; as in the pilot they have no stop rule.
    """
    if all((folder / f"s{seed}.pt").exists() for seed in seeds):
        return
    check_stages(chain, EXACT_DRIVER)
    check_inputs(stage(chain, DriverPolicy), STATE_ONLY, STATE_AND_TRUTH)
    in_new_process(train_policies, chain, tracks, folder, tuple(seeds), steps)
    for seed in seeds:
        copyfile(folder / f"s{seed}" / part_file(1), folder / f"s{seed}.pt")


def train_policies(
    chain: Pipeline, tracks: tuple[str, ...], folder: Path, seeds: Sequence[int], steps: int
) -> None:
    """Train the policies in this program.

    Args:
        chain: See ``make_policies``.
        tracks: See ``make_policies``.
        folder: See ``make_policies``.
        seeds: See ``make_policies``.
        steps: See ``make_policies``.
    """
    prepare()
    policies = [RoadPolicy(chain, seed, folder / f"s{seed}") for seed in seeds]
    train_group(policies, description(chain, tracks), steps)


def make_reader(chain: Pipeline, tracks: tuple[str, ...], file: Path, seed: int) -> None:
    """Train a reader in this program.

    Args:
        chain: The reader's experiment.
        tracks: The only tracks whose pictures it sees.
        file: Where to save it.
        seed: Number of the repeat.
    """
    file.parent.mkdir(parents=True, exist_ok=True)
    save_reader(trained_reader(chain, tracks, seed), study_of(chain, STORED).names, file)


def make_teachers(tracks: tuple[str, ...], seeds: Sequence[int]) -> None:
    """Train the teachers for one set of training tracks, unless they are ready.

    Args:
        tracks: The only tracks that they learn from; also those of their students.
        seeds: One teacher for each seed of the students.
    """
    make_policies(TEACHER, tracks, make_folder(PREPARED, tracks) / "teachers", seeds)


def make_recording_drivers(tracks: tuple[str, ...]) -> list[Path]:
    """Train the policies that drive while reading errors are recorded, unless they are ready.

    Args:
        tracks: The only tracks that they learn from.

    Returns:
        Their saved networks.
    """
    folder, seeds = make_folder(PREPARED, tracks) / "recording_drivers", range(RECORDING_DRIVERS)
    make_policies(RECORDING_DRIVER, tracks, folder, seeds)
    return [folder / f"s{seed}.pt" for seed in seeds]


def prepare_readers(groups: Groups, seeds: Sequence[int]) -> None:
    """Train the best readers for one set of training tracks and record their errors.

    Args:
        groups: The training tracks of the policies in their groups.
        seeds: One reader for each seed of the policies.
    """
    reader = road_reader(Fixed(BEST_READER))
    make_readers(reader, tracks_of(groups), seeds)
    make_errors(reader, groups)


def make_readers(chain: Pipeline, tracks: tuple[str, ...], seeds: Sequence[int]) -> None:
    """Train the readers that drive together with the policies, unless they are ready.

    Args:
        chain: The reader's experiment.
        tracks: The training tracks of the policies.
        seeds: Numbers of the repeats.
    """
    for seed in seeds:
        file = reader_file(make_folder(PREPARED, tracks), seed)
        if not file.exists():
            in_new_process(make_reader, chain, tracks, file, seed)


def make_errors(chain: Pipeline, groups: Groups) -> None:
    """Record reading errors on the training tracks, unless they are ready.

    A reader is better on tracks that it knows. So for every group another reader learns
    without this group, and only this one is recorded there.

    Args:
        chain: The reader's experiment.
        groups: The training tracks of the policies in their groups.
    """
    file = errors_file(make_folder(PREPARED, tracks_of(groups)))
    if file.exists():
        return
    readers = [file.parent / f"without_group_{n}" / READER_FILE for n in range(len(groups))]
    for number, reader in enumerate(readers):
        others = tracks_of([group for place, group in enumerate(groups) if place != number])
        if not reader.exists():
            in_new_process(make_reader, chain, others, reader, 0)
    recording = Recording(
        reader=chain,
        driver=RECORDING_DRIVER,
        policies=tuple(make_recording_drivers(tracks_of(groups))),
        readers=readers_by_track(groups, readers),
        cars=RECORDING_CARS,
        folder=file.parent / "tracks",
    )
    record_errors(recording, file)


def prepare_campaign() -> None:
    """Make everything that is missing; run it again after an interruption."""
    for groups in training_groups():
        make_teachers(tracks_of(groups), SEEDS)
        if BEST_READER is not None:
            prepare_readers(groups, SEEDS)


if __name__ == "__main__":
    prepare_campaign()

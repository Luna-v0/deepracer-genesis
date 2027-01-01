"""Lets the best readers drive and names BEST_READER.

Run it on the owner's PC between the two halves of way 3; a smaller error alone did not always
mean better driving in the pilot.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile
from statistics import fmean

from deepracer_genesis.campaign.plan import Cell
from experiments.campaign_ways.chain import ROAD_AND_COMMANDS
from experiments.campaign_ways.finalists import READER
from experiments.campaign_ways.finalists import best_tries
from experiments.campaign_ways.finalists import finished_tries
from experiments.campaign_ways.finalists import result_of
from experiments.campaign_ways.pictures import DRIVER_FILE
from experiments.campaign_ways.prepare import make_recording_drivers
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.question_1 import SMALL
from experiments.campaign_ways.question_1 import camera
from experiments.campaign_ways.road_reader import READER_FILE
from experiments.campaign_ways.road_reader import mean_error
from experiments.campaign_ways.scoring import DRIVES_FILE
from experiments.campaign_ways.scoring import Driver
from experiments.campaign_ways.scoring import score
from experiments.campaign_ways.stages import DriverPolicy

BEST = 3  # tries with the smallest errors that drive
# The policy that drives with all readers: the first one that also records the reading errors.
DRIVES = camera(cars=256) >> DriverPolicy(actor_sees=ROAD_AND_COMMANDS, mlp=SMALL)


def drive(readers: Sequence[Path], inner: int) -> None:
    """Let one policy drive with some readers on tracks that all of them never saw.

    Args:
        readers: Folders of the readers; ``drives.json`` is written into ``drive`` in each.
        inner: Number of the group with these tracks.
    """
    train_tracks, score_tracks = CAMPAIGN.plan.search_split(CAMPAIGN.rounds[0], inner)
    policy = make_recording_drivers(train_tracks)[0]
    drivers = []
    for reader in readers:
        root = reader / "drive"
        root.mkdir(exist_ok=True)
        copyfile(policy, root / DRIVER_FILE)
        cell = Cell(
            READER, DRIVES, 0, CAMPAIGN.search_steps, train_tracks, score_tracks, root, 1, None
        )
        drivers.append(Driver(cell, reader / READER_FILE))
    score(drivers)


def main() -> None:
    """Choose among the readers with the smallest errors the one that drives best."""
    finalists = {own.number: own for own in best_tries(finished_tries(READER), BEST)}
    inner_groups = CAMPAIGN.plan.inner_fold_indices(CAMPAIGN.rounds[0], CAMPAIGN.inner_folds)
    for place, inner in enumerate(inner_groups):
        readers = [own.folders[place] for own in finalists.values()]  # one per group and try
        if not all((reader / "drive" / DRIVES_FILE).exists() for reader in readers):
            drive(readers, inner)
    driven = {}
    for number, own in finalists.items():
        results = [result_of(folder / "drive") for folder in own.folders]
        driven[number] = fmean(result.score for result in results)
        clean = " / ".join(f"{100 * result.clean:.1f}" for result in results)
        errors = " / ".join(f"{mean_error(folder):.2f}" for folder in own.folders)
        print(f"try {number}: error {errors} cm, clean laps {clean} %, {driven[number]:.3f} m/s")
    best = finalists[max(driven, key=driven.get)]
    print(f"Write into question_1.py, then run prepare.py:\nBEST_READER = {dict(best.settings)}")
    print("The table is not saved; the files are in the search's folders")


if __name__ == "__main__":
    main()

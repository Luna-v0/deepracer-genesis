"""Trains each winner 12 times on all 47 tracks. Nothing is scored here.

A failed training stays; only one that a crash of the computer ended is run again.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from json import dumps

from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment import capture_provenance
from experiments.campaign_ways.finalists import DRIVING_WAYS
from experiments.campaign_ways.finalists import END
from experiments.campaign_ways.finalists import winners_settings
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.pictures import DRIVER_FILE
from experiments.campaign_ways.prepare import make_teachers
from experiments.campaign_ways.prepare import prepare_readers
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.question_1 import FINAL_SEEDS
from experiments.campaign_ways.question_1 import FINAL_STOP
from experiments.campaign_ways.question_1 import METHODS
from experiments.campaign_ways.question_1 import copying_way
from experiments.campaign_ways.question_1 import driver_way
from experiments.campaign_ways.question_1 import end_to_end_way
from experiments.speed_step.settings import UNSEEN_TRACKS

# What this computer trains. On the laptop set ("end_to_end",) by hand and give it some of the
# seeds; copy ``runs/campaigns/question_1/end`` back before the drives.
WAYS_HERE = DRIVING_WAYS
SEEDS_HERE = FINAL_SEEDS
HOURS_FILE = "training.json"  # time, card and code version of a final training
LEARN = {
    "end_to_end": end_to_end_way.learn,
    "copying": copying_way.learn,
    "driver_with_reader": driver_way.learn,
}


def final_cells(way: str) -> list[Cell]:
    """Plan the final trainings of a way.

    Args:
        way: One of ``DRIVING_WAYS``.

    Returns:
        One training per seed of ``FINAL_SEEDS``.
    """
    chain = METHODS[way].pipeline(Fixed(winners_settings(way)))
    return [
        Cell(
            way,
            chain,
            seed,
            CAMPAIGN.search_steps,
            CAMPAIGN.tracks,
            UNSEEN_TRACKS,  # only named here; final_drives.py drives them
            END / "finals" / way / f"seed{seed}",
            CAMPAIGN.checks,
            FINAL_STOP,
        )
        for seed in FINAL_SEEDS
    ]


def train(way: str) -> None:
    """Make what a way needs for the 47 tracks, then train what is missing.

    Args:
        way: One of ``DRIVING_WAYS``.
    """
    if way == "copying":
        make_teachers(CAMPAIGN.tracks, FINAL_SEEDS)
    if way == "driver_with_reader":
        prepare_readers(CAMPAIGN.plan.folds, FINAL_SEEDS)
    cells = [cell for cell in final_cells(way) if cell.seed in SEEDS_HERE]
    missing = [cell for cell in cells if not (cell.root / DRIVER_FILE).exists()]
    together = METHODS[way].together
    for first in range(0, len(missing), together):
        some = missing[first : first + together]
        started, continued = datetime.now(), some[0].root.exists()
        LEARN[way](some)
        # In its own program, because asking for the card's name takes memory of the card.
        in_new_process(write_hours, some, started, continued)


def write_hours(cells: Sequence[Cell], started: datetime, continued: bool) -> None:
    """Write down how long a training took, on which card and with which code.

    Args:
        cells: What trained together; each gets the same file.
        started: When it began.
        continued: Whether an interrupted training went on; its time before is not counted.
    """
    facts = {
        "started": started.isoformat(timespec="seconds"),
        "hours": (datetime.now() - started).total_seconds() / 3600,
        "trained_together": len(cells),
        "continued": continued,
        "provenance": capture_provenance(__file__),
    }
    for cell in cells:
        (cell.root / HOURS_FILE).write_text(dumps(facts))


if __name__ == "__main__":
    for each_way in WAYS_HERE:
        train(each_way)

"""Drives all final drivers from pictures, each test once.

The 12 unseen tracks wait until UNSEEN_TRACKS_OPENED in ``question_1.py`` is set by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING

from deepracer_genesis.experiment import DomainRandomizationActions
from experiments.campaign_ways.chain import with_values
from experiments.campaign_ways.driver_with_reader import own_reader
from experiments.campaign_ways.finalists import DRIVING_WAYS
from experiments.campaign_ways.finals import final_cells
from experiments.campaign_ways.question_1 import BASIC
from experiments.campaign_ways.question_1 import DYNAMICS
from experiments.campaign_ways.question_1 import DYNAMICS_SMALL
from experiments.campaign_ways.question_1 import PULL
from experiments.campaign_ways.question_1 import UNSEEN_TRACKS_OPENED
from experiments.campaign_ways.scoring import Driver
from experiments.campaign_ways.scoring import score
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.speed_step.settings import UNSEEN_TRACKS

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell


@dataclass(frozen=True)
class FinalTest:
    """One test of the final drivers.

    Attributes:
        cars: Name of the random set of the cars.
        actions: The stage with these cars.
        tracks: Where they drive.
        unseen: Whether these are the 12 unseen tracks.
    """

    cars: str
    actions: DomainRandomizationActions
    tracks: tuple[str, ...]
    unseen: bool

    @property
    def file(self) -> str:
        """Name the result in the folder of every driver.

        Returns:
            For example "BASIC_47.json".
        """
        return f"{self.cars}_{len(self.tracks)}.json"


CARS = {
    f"DYNAMICS-SMALL+{PULL}": DYNAMICS_SMALL,
    f"DYNAMICS+{PULL}": DYNAMICS,
    "BASIC": BASIC,
}
TESTS = tuple(
    FinalTest(cars, actions, tracks, unseen)
    for tracks, unseen in ((TRAINING_TRACKS, False), (UNSEEN_TRACKS, True))
    for cars, actions in CARS.items()
)


def driver_in(test: FinalTest, cell: Cell) -> Driver:
    """Put a final driver into the world of a test.

    Args:
        test: The test.
        cell: The driver's training.

    Returns:
        The driver; its networks stay the same, only the cars around it change.
    """
    chain = with_values(cell.pipeline, DomainRandomizationActions, **vars(test.actions))
    reader = own_reader(cell) if cell.method_name == "driver_with_reader" else None
    return Driver(replace(cell, pipeline=chain), reader)


def drive(test: FinalTest) -> None:
    """Drive one test with the drivers of every way, unless it is done.

    All ways fill a simulator in the same way, so all drivers meet the same cars and starts.

    Args:
        test: The test.
    """
    for way in DRIVING_WAYS:
        cells = final_cells(way)
        if not all((cell.root / test.file).exists() for cell in cells):
            score([driver_in(test, cell) for cell in cells], test.tracks, test.file)


if __name__ == "__main__":
    for each_test in TESTS:
        if UNSEEN_TRACKS_OPENED or not each_test.unseen:
            drive(each_test)

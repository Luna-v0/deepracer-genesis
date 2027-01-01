"""Runs all ways for a few updates in their real size: do they work, and does the card suffice?

At most about 10 minutes, the same on every computer; the drives themselves mean nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from os import chdir
from pathlib import Path
from shutil import rmtree
from time import perf_counter
from typing import TYPE_CHECKING

from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment import PPO
from deepracer_genesis.perception.model import PerceptionCNN
from experiments.camera_driver_tests import MOST_CARS
from experiments.camera_drivers import STEPS_PER_ROUND
from experiments.campaign_ways import question_1
from experiments.campaign_ways.card_memory import HighestMemory
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.chain import with_values
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.prepare import make_policies
from experiments.campaign_ways.prepare import tracks_of
from experiments.campaign_ways.prepared import errors_file
from experiments.campaign_ways.prepared import make_folder
from experiments.campaign_ways.prepared import reader_file
from experiments.campaign_ways.recording import Recording
from experiments.campaign_ways.recording import record_errors
from experiments.campaign_ways.road_reader import STORED
from experiments.campaign_ways.road_reader import save_reader
from experiments.campaign_ways.scoring import CARS_PER_TRACK
from experiments.campaign_ways.stages import CopyTeacher
from experiments.campaign_ways.stages import LearnFromPictures
from experiments.campaign_ways.stages import RoadReader
from experiments.feature_match.road_values import SETS

if TYPE_CHECKING:
    from deepracer_genesis.experiment import Pipeline

FOLDER = Path("logs/campaign_ways/card_check")
LIMIT_S = 600  # nothing new begins after this time
ROUNDS_PER_CHECK, CHECKS = 3, 2
READER_STEPS = 300
SEED = 0
# The searched values that need most memory and time.
COPYING = question_1.COPYING_FIRST | {"steps_per_learning_step": 24, "passes": 4}


@dataclass(frozen=True)
class Check:
    """What is tried in which size.

    Attributes:
        groups: Training tracks in their groups.
        score_tracks: Tracks for the scoring; as many are used as fill a simulator.
        copies: Students that train together.
        drivers: Policies with road values that train together.
        recorders: Policies that drive while reading errors are recorded.
        recording_cars: Cars of each of them.
        cars: Cars of each policy, or None for the number in its chain.
        backend: "gpu", or "cpu" for a test without a card.
        reader_steps: Learning steps of the reader; 0 leaves out its training.
    """

    groups: Sequence[Sequence[str]]
    score_tracks: tuple[str, ...]
    copies: int
    drivers: int
    recorders: int
    recording_cars: int
    cars: int | None = None
    backend: str = "gpu"
    reader_steps: int = READER_STEPS

    @property
    def tracks(self) -> tuple[str, ...]:
        """List the training tracks.

        Returns:
            Their names.
        """
        return tracks_of(self.groups)

    def small(self, chain: Pipeline) -> Pipeline:
        """Allow any teacher, and change cars and backend for a test without a card.

        Args:
            chain: From ``question_1.py``.

        Returns:
            The chain; its networks, inputs and learning stay.
        """
        world = chain.stages[0]
        cars = self.cars or world.num_envs
        chain = with_values(chain, type(world), num_envs=cars, backend=self.backend)
        return with_values(chain, CopyTeacher, least_clean=0.0)

    def cell(self, chain: Pipeline, steps: int, scored: tuple[str, ...], root: Path) -> Cell:
        """Make one cell without an early stop.

        Args:
            chain: Its experiment.
            steps: Its driving steps.
            scored: Its scoring tracks.
            root: Its folder, which also names it.

        Returns:
            The cell.
        """
        return Cell(root.name, chain, SEED, steps, self.tracks, scored, root, CHECKS, None)

    def cells(self, name: str, chain: Pipeline, together: int) -> list[Cell]:
        """Make the cells of one way.

        Args:
            name: Name of the way.
            chain: From ``small``.
            together: How many train at once.

        Returns:
            Cells that differ only in their folder.
        """
        scored = self.score_tracks[: max(1, MOST_CARS // (CARS_PER_TRACK * together))]
        steps = CHECKS * ROUNDS_PER_CHECK * STEPS_PER_ROUND * chain.stages[0].num_envs
        return [
            self.cell(chain, steps, scored, Path(f"{name}_{number}"))
            for number in range(together)
        ]


def check_teachers(check: Check) -> None:
    """Train teachers for a few rounds.

    Args:
        check: The sizes.
    """
    folder = make_folder(question_1.PREPARED, check.tracks) / "teachers"
    quick_policies(check, question_1.TEACHER, folder, len(question_1.SEEDS))


def quick_policies(check: Check, chain: Pipeline, folder: Path, count: int) -> None:
    """Train policies with exact road values for a few rounds.

    Args:
        check: The sizes.
        chain: Their experiment.
        folder: Where ``make_policies`` saves them.
        count: How many train together.
    """
    small = check.small(chain)
    steps = ROUNDS_PER_CHECK * stage(small, PPO).horizon * small.stages[0].num_envs
    make_policies(small, check.tracks, folder, range(count), steps)


def check_end_to_end(check: Check) -> None:
    """Train and score end-to-end.

    Args:
        check: The sizes.
    """
    chain = question_1.end_to_end(Fixed(question_1.BY_REWARD_FIRST))
    question_1.end_to_end_way.train(check.cells("end_to_end", check.small(chain), 1))


def check_copying(check: Check) -> None:
    """Train and score copies together.

    Args:
        check: The sizes.
    """
    chain = check.small(question_1.copying(Fixed(COPYING)))
    question_1.copying_way.train(check.cells("copying", chain, check.copies))


def check_reader(check: Check) -> None:
    """Train and score a reader, where the stored pictures are.

    Args:
        check: The sizes.
    """
    chain = question_1.road_reader(Fixed(question_1.READER_FIRST))
    chain = with_values(chain, LearnFromPictures, steps=check.reader_steps)
    cell = check.cell(chain, 0, check.score_tracks[:1], Path("reader"))
    question_1.reader_way.train([cell])


def prepare_decoupled(check: Check) -> None:
    """Make readers that learned nothing, and record their errors on one track.

    Args:
        check: The sizes.
    """
    chain, tracks = question_1.road_reader(Fixed(question_1.READER_FIRST)), check.tracks
    folder = make_folder(question_1.PREPARED, tracks)
    in_new_process(save_untrained_reader, chain, reader_file(folder, SEED))
    drivers = folder / "recording_drivers"
    quick_policies(check, question_1.RECORDING_DRIVER, drivers, check.recorders)
    recording = Recording(
        reader=chain,
        driver=question_1.RECORDING_DRIVER,
        policies=tuple(drivers / f"s{number}.pt" for number in range(check.recorders)),
        readers={tracks[0]: reader_file(folder, SEED)},
        cars=check.recording_cars,
        folder=folder / "errors/tracks",
        backend=check.backend,
    )
    record_errors(recording, errors_file(folder))


def save_untrained_reader(chain: Pipeline, file: Path) -> None:
    """Save a reader with random weights in the size of the chain.

    Args:
        chain: The reader's experiment.
        file: Where to save it.
    """
    reader = stage(chain, RoadReader)
    file.parent.mkdir(parents=True, exist_ok=True)
    names = SETS[reader.values]
    model = PerceptionCNN(
        in_channels=12, input_hw=(120, 160), n_targets=len(names), head=reader.hidden, **reader.cnn
    )
    save_reader(model, names, file)


def check_driver(check: Check) -> None:
    """Train and score policies that drive with the reader.

    Args:
        check: The sizes.
    """
    prepare_decoupled(check)
    chain = check.small(question_1.driver_with_reader(Fixed(question_1.DRIVER_FIRST)))
    question_1.driver_way.train(check.cells("driver_with_reader", chain, check.drivers))


def campaign_check() -> Check:
    """Read the sizes of the campaign.

    Returns:
        The largest choice of every way.
    """
    plan, number = question_1.CAMPAIGN.plan, question_1.CAMPAIGN.rounds[0]
    inner = plan.inner_fold_indices(number, 1)[0]
    train_tracks, score_tracks = plan.search_split(number, inner)
    return Check(
        groups=[fold for fold in plan.folds if set(fold) <= set(train_tracks)],
        score_tracks=score_tracks,
        copies=question_1.COPIES_TOGETHER,
        drivers=question_1.DRIVERS_TOGETHER,
        recorders=question_1.RECORDING_DRIVERS,
        recording_cars=question_1.RECORDING_CARS,
        reader_steps=READER_STEPS if STORED.corpus.exists() else 0,
    )


def run_check(check: Check) -> None:
    """Try one way after the other and print time and memory; an error does not end the rest.

    Args:
        check: The sizes.
    """
    ways: list[Callable[[Check], None]] = [check_teachers, check_end_to_end, check_copying]
    ways += [check_reader, check_driver] if check.reader_steps else [check_driver]
    begun, lines = perf_counter(), []
    for way in ways:
        started = perf_counter()
        if started - begun > LIMIT_S:
            lines.append(f"{way.__name__}: not started, {LIMIT_S} s are over")
            continue
        with HighestMemory() as memory:
            result = outcome(way, check)
        lines.append(
            f"{way.__name__}: {result}, {perf_counter() - started:.0f} s, highest memory "
            f"{memory.ours_mib} MiB, all programs {memory.card_mib} MiB"
        )
        print(lines[-1], flush=True)
    print("\nSUMMARY\n" + "\n".join(lines), flush=True)


def outcome(way: Callable[[Check], None], check: Check) -> str:
    """Run one way.

    Args:
        way: The function.
        check: The sizes.

    Returns:
        "works", or the error; its details are in the output above.
    """
    try:
        way(check)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        return f"FAILED ({error})"
    return "works"


if __name__ == "__main__":
    rmtree(FOLDER, ignore_errors=True)
    FOLDER.mkdir(parents=True)
    chdir(FOLDER)  # the prepared files of this check must not mix with the real ones
    question_1.BEST_READER = question_1.READER_FIRST  # here any reader will do
    run_check(campaign_check())

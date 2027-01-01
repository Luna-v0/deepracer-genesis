"""Run tries: train their cells, tell Optuna the results and stop the poor ones early.

Optuna calls one try a trial. Tries of one method can train together in one simulator.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from logging import getLogger
from pathlib import Path
from time import monotonic
from warnings import catch_warnings
from warnings import filterwarnings

from optuna import Trial
from optuna.exceptions import StorageInternalError
from optuna.exceptions import UpdateFinishedTrialError
from optuna.study import Study
from optuna.trial import TrialState
from sqlalchemy.exc import SQLAlchemyError

from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.child import CellOutcome
from deepracer_genesis.campaign.child import run_in_child
from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.definition import Method
from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.pick import OptunaPick
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.selection import within_cap
from deepracer_genesis.campaign.storage import CampaignStorage
from deepracer_genesis.campaign.storage import signs_of_life
from deepracer_genesis.campaign.studies import LIVE_STATES
from deepracer_genesis.campaign.studies import WITHDRAWN
from deepracer_genesis.campaign.training import checked

logger = getLogger(__name__)


@dataclass(frozen=True)
class CellSummary:
    """What the database keeps about one finished cell.

    Attributes:
        run_dir: The cell's output folder on the worker's machine.
        log: File with everything that the training printed.
        seed: Training seed.
        train_tracks: Tracks the policy trained on.
        score_tracks: Tracks the policy was scored on.
        score: What the method's score function made of the record.
        steps: Steps that it trained, fewer after an early stop; None if unknown.
        seconds: Wall-clock time of the cell; cells that train together share it.
        gpu: GPU model, for example "NVIDIA GeForce RTX 4060 Ti", or None if unknown.
        worker: Worker that ran the cell, for example "lab1-1240".
    """

    run_dir: str
    log: str
    seed: int
    train_tracks: list[str]
    score_tracks: list[str]
    score: float
    steps: int | None
    seconds: float
    gpu: str | None
    worker: str


@dataclass
class Try:
    """One choice of settings on its way through its trainings.

    Attributes:
        study: The Optuna study that it belongs to.
        trial: Optuna's handle for it.
        cells: Its trainings, in the order to run them.
        summaries: Its finished trainings.
        running: False once Optuna knows how it ended.
        failed: Whether it ended with an error.
    """

    study: Study
    trial: Trial
    cells: tuple[Cell, ...] = ()
    summaries: list[CellSummary] = field(default_factory=list)
    running: bool = True
    failed: bool = False

    @property
    def average(self) -> float:
        """Average the scores of the finished trainings; each counts the same.

        Returns:
            The mean score.
        """
        return sum(summary.score for summary in self.summaries) / len(self.summaries)

    def add(self, summary: CellSummary) -> None:
        """Store a finished training, then end the try if it is the last or too poor.

        Args:
            summary: What the database keeps about the training.
        """
        self.summaries.append(summary)
        self.trial.set_user_attr("cells", [asdict(one) for one in self.summaries])
        # The pruner looks at the best of these, so one unlucky training ends no try.
        self.trial.report(summary.score, step=len(self.summaries) - 1)
        if len(self.summaries) == len(self.cells):
            self.end(TrialState.COMPLETE, f"score {self.average:.3f}")
        elif self.trial.should_prune():
            self.end(TrialState.PRUNED, f"below the median with {self.average:.3f}")

    def fail(self, error: Exception) -> None:
        """End the try because a training did not work.

        Args:
            error: What went wrong; its text goes to the database.
        """
        self.trial.set_user_attr("error", str(error))
        self.failed = True
        self.end(TrialState.FAIL, str(error))

    def end(self, state: TrialState, reason: str) -> None:
        """Tell Optuna how the try ended, and write it to the worker's log.

        Args:
            state: Complete, pruned or failed.
            reason: One line for the log.
        """
        value = self.average if state == TrialState.COMPLETE else None
        self.study.tell(self.trial, value, state)
        self.running = False
        logger.info(
            "%s try %d %s: %s, settings %s",
            self.study.study_name,
            self.trial.number,
            state.name.lower(),
            reason,
            self.trial.params,
        )


@dataclass(frozen=True)
class TrialRunner:
    """Runs one or more tries of a study from start to end.

    Attributes:
        campaign: Configuration defining cells and limits.
        storage: Shared Optuna study storage.
        worker_root: This worker's output folder, inside the campaign's `runs_root`.
        worker: Worker identifier stored with each try, in host-pid form.
    """

    campaign: Campaign
    storage: CampaignStorage
    worker_root: Path
    worker: str

    def run(self, study: Study, count: int) -> list[Try]:
        """Take tries from the study and train them side by side, fold by fold.

        Args:
            study: The study, opened with its sampler and pruner.
            count: How many tries to train together.

        Returns:
            The tries, all ended.
        """
        deadline = monotonic() + self.campaign.trial_timeout_s
        search = SearchStudy.from_database_name(study.study_name)
        assert search is not None
        method = self.campaign.methods[search.method_name]
        tries = _take(study, count)
        numbers = [one.trial.number for one in tries]
        with (
            signs_of_life(self.storage, study.study_name, numbers),
            _bugs_fail_the_tries(tries),
        ):
            for one in tries:
                self._start(one, search, method)
            while running := [one for one in tries if one.running]:
                self._run_next_cells(running, method, deadline)
        return tries

    def _start(self, one: Try, search: SearchStudy, method: Method) -> None:
        """Give a try its settings and plan its cells, if the study has room for it.

        Args:
            one: The new try.
            search: The method and round that it belongs to.
            method: The method's settings.
        """
        live_numbers = [
            live.number
            for live in one.study.get_trials(deepcopy=False, states=LIVE_STATES)
        ]
        cap = self.campaign.tries_of(search.method_name)
        if not within_cap(live_numbers, one.trial.number, cap):
            one.trial.set_user_attr(WITHDRAWN, True)
            one.end(TrialState.FAIL, "another worker took the last place")
            return
        # A retry inherits the dead attempt's attributes.
        one.trial.set_user_attr("worker", self.worker)
        one.trial.set_user_attr("cells", [])
        try:
            pipeline = method.pipeline(OptunaPick(one.trial))
            checked(pipeline)
        except ValueError as error:
            one.fail(error)
            return
        one.trial.set_user_attr("pipeline", " >> ".join(map(repr, pipeline.stages)))
        folder = self.worker_root / search.database_name / f"trial{one.trial.number}"
        one.cells = self.campaign.cells(search, pipeline, folder)

    def _run_next_cells(
        self, tries: Sequence[Try], method: Method, deadline: float
    ) -> None:
        """Train the next cell of every try together; they have the same tracks.

        Args:
            tries: Tries that still run, all with the same number of finished cells.
            method: Their method.
            deadline: Moment on the `monotonic` clock when their time is over.
        """
        cells = [one.cells[len(one.summaries)] for one in tries]
        for one, cell, outcome in zip(
            tries, cells, _train(method, cells, deadline), strict=True
        ):
            try:
                self._store(one, cell, outcome, method)
            except UpdateFinishedTrialError:  # for example after a computer's sleep
                one.running = False
                logger.warning("try %d was silent too long, lost", one.trial.number)

    def _store(
        self, one: Try, cell: Cell, outcome: CellOutcome | CellFailed, method: Method
    ) -> None:
        """Score one finished cell and store it, or end its try with the error.

        Args:
            one: The try that the cell belongs to.
            cell: The cell that ran.
            outcome: Its record, or why there is none.
            method: The method, for its score function.
        """
        if isinstance(outcome, CellFailed):
            one.fail(outcome)
            return
        try:
            score = _score(cell, outcome, method)
        except ValueError as error:
            one.fail(error)
            return
        one.add(
            CellSummary(
                run_dir=str(cell.root),
                log=str(outcome.log),
                seed=cell.seed,
                train_tracks=list(cell.train_tracks),
                score_tracks=list(cell.score_tracks),
                score=score,
                steps=outcome.record.train.get("total_env_steps"),
                seconds=outcome.seconds,
                gpu=(outcome.record.provenance.get("gpu") or {}).get("name"),
                worker=self.worker,
            )
        )


def _take(study: Study, count: int) -> list[Try]:
    """Take new tries from a study; queued ones, such as the first try, come first.

    Args:
        study: The study, opened with its sampler and pruner.
        count: How many tries to take.

    Returns:
        The tries, still without settings.
    """
    with catch_warnings():
        # Optuna only knows signs of life from `optimize`; ours: `signs_of_life`.
        filterwarnings("ignore", message="Heartbeat of storage", category=UserWarning)
        return [Try(study, study.ask()) for _ in range(count)]


def _train(
    method: Method, cells: Sequence[Cell], deadline: float
) -> list[CellOutcome | CellFailed]:
    """Train cells together; if that fails, train each alone to find the bad one.

    Args:
        method: The method with the train function.
        cells: One cell of each try.
        deadline: Moment on the `monotonic` clock when the time is over.

    Returns:
        For each cell its outcome or its error.
    """
    try:
        return list(run_in_child(method.train, cells, deadline - monotonic()))
    except CellFailed as error:
        if len(cells) == 1:
            return [error]
        logger.warning(
            "%d tries together failed, now one by one: %s", len(cells), error
        )
    return [outcome for cell in cells for outcome in _train(method, [cell], deadline)]


def _score(cell: Cell, outcome: CellOutcome, method: Method) -> float:
    """Turn a record into the number that the search compares.

    Args:
        cell: The cell that ran, for its scoring tracks.
        outcome: Its record.
        method: The method, for its score function.

    Returns:
        The score; higher is better.

    Raises:
        ValueError: If the record has other tracks than the cell, or no usable metric.
    """
    if set(outcome.record.holdout) != set(cell.score_tracks):
        raise ValueError(
            f"the record has results for {sorted(outcome.record.holdout)}, not for "
            f"{sorted(cell.score_tracks)} (see {outcome.log})"
        )
    return method.score(outcome.record)


@contextmanager
def _bugs_fail_the_tries(tries: Sequence[Try]) -> Iterator[None]:
    """Mark the tries as failed before an unexpected error ends the worker.

    Args:
        tries: The tries that this worker holds.

    Raises:
        StorageInternalError: The database is gone; the tries stay as they are, and
            another worker finds them.
        SQLAlchemyError: The same, from the layer below Optuna.
        Exception: Any other error, after the tries are marked.
    """
    try:
        yield
    except (StorageInternalError, SQLAlchemyError):
        raise
    except Exception as error:
        for one in tries:
            if one.running:
                one.fail(error)
        raise

"""Run an Optuna trial, reporting the running mean after each cell."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from optuna import Trial
from optuna import TrialPruned

from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.child import run_in_child
from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.definition import Method
from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.scoring import hpo_score
from deepracer_genesis.campaign.selection import within_cap
from deepracer_genesis.campaign.studies import LIVE_STATES
from deepracer_genesis.campaign.studies import WITHDRAWN
from deepracer_genesis.experiment.cv import suggest_value


class Withdrawn(RuntimeError):
    """Another worker took the study's last slot first."""


@dataclass(frozen=True)
class CellSummary:
    """What the database keeps about one finished cell.

    Attributes:
        run_dir: The cell's output folder on the worker's machine.
        seed: Training seed.
        train_tracks: Tracks the policy trained on.
        score_tracks: Tracks the policy was scored on.
        score: Mean halt-penalized speed over the scoring tracks, in m/s.
        seconds: Wall-clock time of the cell.
        gpu: GPU model, for example "NVIDIA GeForce RTX 4060 Ti", or None if unknown.
        worker: Worker that ran the cell, for example "lab1-1240".
    """

    run_dir: str
    seed: int
    train_tracks: list[str]
    score_tracks: list[str]
    score: float
    seconds: float
    gpu: str | None
    worker: str


@dataclass
class TrialRunner:
    """Optuna objective that remembers whether its most recent trial failed.

    Attributes:
        campaign: Configuration defining cells and trial limits.
        runs_root: This worker's output folder.
        worker: Worker identifier stored with each trial, in host-pid form.
        last_failed: Whether the most recent trial failed in a cell.
    """

    campaign: Campaign
    runs_root: Path
    worker: str
    last_failed: bool = False

    def __call__(self, trial: Trial) -> float:
        """Take a trial slot, run the cells, and record any cell failure.

        Args:
            trial: Current Optuna trial, already assigned by the shared storage.

        Returns:
            Mean score over the trial's cells.

        Raises:
            Withdrawn: If the study filled while this worker was taking a trial.
            CellFailed: If a cell fails or the trial exceeds its time budget.
            TrialPruned: If the study's pruner stops the trial early.
        """
        self.last_failed = False
        deadline = monotonic() + self.campaign.trial_timeout_s
        self._claim_slot(trial)
        # A retry inherits the dead attempt's attributes.
        trial.set_user_attr("worker", self.worker)
        trial.set_user_attr("cells", [])
        try:
            return self._run_cells(trial, deadline)
        except CellFailed as error:
            self.last_failed = True
            trial.set_user_attr("error", str(error))
            raise

    def _claim_slot(self, trial: Trial) -> None:
        """Withdraw the trial if earlier live trials already fill the study."""
        live_numbers = [
            live.number
            for live in trial.study.get_trials(deepcopy=False, states=LIVE_STATES)
        ]
        if not within_cap(live_numbers, trial.number, self.campaign.trials_per_study):
            trial.set_user_attr(WITHDRAWN, True)
            raise Withdrawn(f"{trial.study.study_name} is full")

    def _run_cells(self, trial: Trial, deadline: float) -> float:
        """Draw hyperparameters and average the scores of the trial's cells."""
        search = SearchStudy.from_database_name(trial.study.study_name)
        assert search is not None
        method = self.campaign.methods[search.method_name]
        hp = {
            name: suggest_value(trial, name, space)
            for name, space in method.space.items()
        }
        trial_root = self.runs_root / search.database_name / f"trial{trial.number}"
        cells = self.campaign.cells(search, hp, trial_root)
        summaries: list[CellSummary] = []
        for step, cell in enumerate(cells):
            summaries.append(self._score_cell(method, cell, deadline - monotonic()))
            average = sum(summary.score for summary in summaries) / len(summaries)
            trial.set_user_attr("cells", [asdict(summary) for summary in summaries])
            trial.report(average, step)
            if step < len(cells) - 1 and trial.should_prune():
                raise TrialPruned(f"below the median after cell {step}")
        return average

    def _score_cell(
        self, method: Method, cell: Cell, remaining_s: float
    ) -> CellSummary:
        """Train one cell in its own process and score its evaluation record."""
        if remaining_s <= 0:
            raise CellFailed(f"trial time limit reached before {cell.root.name}")
        outcome = run_in_child(method.run_cell, cell, remaining_s)
        try:
            score = hpo_score(outcome.record.holdout, cell.score_tracks)
        except ValueError as error:
            raise CellFailed(f"{cell.root.name}: {error}") from error
        return CellSummary(
            run_dir=str(cell.root),
            seed=cell.seed,
            train_tracks=list(cell.train_tracks),
            score_tracks=list(cell.score_tracks),
            score=score,
            seconds=outcome.seconds,
            gpu=(outcome.record.provenance.get("gpu") or {}).get("name"),
            worker=self.worker,
        )

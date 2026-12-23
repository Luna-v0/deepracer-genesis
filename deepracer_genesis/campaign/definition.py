"""Settings for a campaign and the methods it compares."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from pathlib import Path
from typing import Any

from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.plan import FoldPlan
from deepracer_genesis.experiment.records import EvalRecord


@dataclass(frozen=True)
class Method:
    """One way to build a driver, with a search space and a function to run it.

    Attributes:
        run_cell: Trains on `cell.train_tracks`, evaluates on `cell.score_tracks`.
        space: Search space, in any form `experiment.cv.suggest_value` accepts.
        baseline: Hyperparameters queued as the first trial of each study, if any.
    """

    run_cell: Callable[[Cell], EvalRecord]
    space: Mapping[str, Any]
    baseline: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.space:
            raise ValueError("a method needs a non-empty search space")
        if self.baseline is not None and set(self.baseline) != set(self.space):
            raise ValueError("the baseline must give a value for every searched name")


@dataclass(frozen=True)
class Campaign:
    """Settings shared by all workers, defined as CAMPAIGN in a Python script.

    Attributes:
        name: Campaign name, for example "thesis_jan"; use a new name for changed code.
        methods: Compared methods by name, for example {"state": state_method}.
        tracks: The track pool, split into `n_folds` folds.
        trials_per_study: Finished trials (complete or pruned) per study.
        search_steps: Training steps per search cell.
        trial_timeout_s: Wall-clock limit of one trial, including all its cells.
        n_folds: Number of folds; each round keeps one fold unseen.
        fold_seed: Seed of the fold permutation.
        rounds: Indices of the folds held out in the search, for example (0, 1).
        inner_folds: Number of inner folds visited per trial.
        search_seeds: Training seeds per inner fold.
        pruner_startup_trials: Finished trials before the median pruner acts.
        heartbeat_interval_s: Seconds between heartbeats of a running trial.
        grace_period_s: Silence after which a trial counts as dead and is retried once.
        max_failures_in_a_row: Number of consecutive failures that stop a worker.
        runs_root: Parent of the campaign's output folder, relative to the working
            directory if not absolute. Default: Path("runs/campaigns").
        allow_dirty: Accept uncommitted changes, for local rehearsals only.
    """

    name: str
    methods: Mapping[str, Method]
    tracks: tuple[str, ...]
    trials_per_study: int
    search_steps: int
    trial_timeout_s: float
    n_folds: int = 5
    fold_seed: int = 0
    rounds: tuple[int, ...] = (0, 1, 2, 3, 4)
    inner_folds: int = 2
    search_seeds: tuple[int, ...] = (0,)
    pruner_startup_trials: int = 10
    heartbeat_interval_s: int = 60
    grace_period_s: int = 900
    max_failures_in_a_row: int = 3
    runs_root: Path = Path("runs/campaigns")
    allow_dirty: bool = False

    def __post_init__(self) -> None:
        if not self.methods or not self.rounds:
            raise ValueError("a campaign needs at least one method and one round")
        for method_name in self.methods:
            SearchStudy(self.name, method_name, 0)  # validate both names
        self._validate_settings()
        for round_index in self.rounds:  # raises for a round outside the plan
            self.plan.inner_folds(round_index, self.inner_folds)

    @cached_property
    def plan(self) -> FoldPlan:
        """The tracks split into folds, built once from tracks, n_folds and fold_seed."""
        return FoldPlan(self.tracks, self.n_folds, self.fold_seed)

    def _validate_settings(self) -> None:
        if self.trials_per_study < 1 or self.search_steps < 1:
            raise ValueError("trials_per_study and search_steps must be positive")
        if not isfinite(self.trial_timeout_s) or self.trial_timeout_s <= 0:
            raise ValueError("trial_timeout_s must be finite and positive")
        if self.grace_period_s <= self.heartbeat_interval_s:
            raise ValueError("grace_period_s must be longer than heartbeat_interval_s")
        if not self.search_seeds:
            raise ValueError("search_seeds must not be empty")

    def cells(
        self, study: SearchStudy, hp: Mapping[str, Any], trial_root: Path
    ) -> tuple[Cell, ...]:
        """Build a trial's cells in fold order, then seed order.

        Args:
            study: Search study identifying the method and its held-out round.
            hp: Trial hyperparameters, for example {"lr": 0.001}.
            trial_root: Output folder for the trial; each cell gets a subfolder.

        Returns:
            One cell per inner fold and training seed.

        Raises:
            ValueError: If the study's round index is outside the fold plan.
        """
        cells: list[Cell] = []
        for inner_index in self.plan.inner_folds(study.round_index, self.inner_folds):
            train_tracks, score_tracks = self.plan.search_split(
                study.round_index, inner_index
            )
            for seed in self.search_seeds:
                cells.append(
                    Cell(
                        study.method_name,
                        dict(hp),
                        seed,
                        self.search_steps,
                        train_tracks,
                        score_tracks,
                        trial_root / f"cell{len(cells)}",
                    )
                )
        return tuple(cells)

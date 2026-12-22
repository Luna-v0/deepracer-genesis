"""A campaign: what is compared, on which tracks, with which budgets (pure).

A campaign file is a Python file that defines one `CAMPAIGN = Campaign(...)`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepracer_genesis.campaign.naming import check_name
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.plan import FoldPlan
from deepracer_genesis.campaign.plan import search_cells
from deepracer_genesis.experiment.records import EvalRecord


@dataclass(frozen=True)
class Pipeline:
    """One compared method: its search space and the function that runs a cell.

    Attributes:
        run_cell: Trains on `cell.train_tracks`, evaluates on `cell.score_tracks`.
        space: Search space, in any form `experiment.cv.suggest_value` accepts.
        baseline: Hyperparameters queued as the first trial of every study, if any.
    """

    run_cell: Callable[[Cell], EvalRecord]
    space: Mapping[str, Any]
    baseline: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.space:
            raise ValueError("a pipeline needs a non-empty search space")
        if self.baseline is not None and set(self.baseline) != set(self.space):
            raise ValueError("the baseline must give a value for every searched name")


@dataclass(frozen=True)
class Campaign:
    """Everything a worker needs to know, identical on every machine.

    Attributes:
        name: Campaign name; a code change means a new name.
        pipelines: Compared pipelines by name.
        tracks: The track pool, split into `n_folds` folds.
        trials_per_study: Finished trials (complete or pruned) per study.
        search_steps: Training steps of a search cell.
        trial_timeout_s: Wall-clock limit of one trial, all its cells together.
        n_folds: Folds K; round r keeps fold r unseen.
        fold_seed: Seed of the fold permutation.
        rounds: Rounds searched by this campaign.
        inner_folds: Inner folds a trial visits (r+1, r+2, ...).
        search_seeds: Training seeds per inner fold.
        pruner_startup_trials: Finished trials before the median pruner acts.
        heartbeat_interval_s: Seconds between heartbeats of a running trial.
        grace_period_s: Silence after which a trial counts as dead and is retried once.
        max_failures_in_a_row: A worker stops after this many failed trials in a row.
        plan: The fold plan, built from tracks, n_folds and fold_seed.
    """

    name: str
    pipelines: Mapping[str, Pipeline]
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
    plan: FoldPlan = field(init=False, repr=False)

    def __post_init__(self) -> None:
        check_name(self.name)
        if not self.pipelines:
            raise ValueError("a campaign needs at least one pipeline")
        for pipeline in self.pipelines:
            check_name(pipeline)
        if self.trials_per_study < 1 or self.search_steps < 1:
            raise ValueError("trials_per_study and search_steps must be positive")
        if self.trial_timeout_s <= 0:
            raise ValueError("trial_timeout_s must be positive")
        if self.grace_period_s <= self.heartbeat_interval_s:
            raise ValueError("grace_period_s must be longer than heartbeat_interval_s")
        if not self.search_seeds:
            raise ValueError("search_seeds must not be empty")
        plan = FoldPlan(tuple(self.tracks), self.n_folds, self.fold_seed)
        for round_ in self.rounds:
            plan.inner_folds(round_, self.inner_folds)  # validates both numbers
        object.__setattr__(self, "plan", plan)

    def cells(
        self, pipeline: str, round_: int, hp: Mapping[str, Any], root: Path
    ) -> tuple[Cell, ...]:
        """The search cells of one trial of `pipeline` in `round_`."""
        return search_cells(
            self.plan,
            round_,
            inner_folds=self.inner_folds,
            seeds=self.search_seeds,
            pipeline=pipeline,
            hp=hp,
            steps=self.search_steps,
            root=root,
        )

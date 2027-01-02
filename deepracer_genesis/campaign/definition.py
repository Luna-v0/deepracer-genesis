"""The campaign file's two parts: the methods to compare, and the campaign itself."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field
from functools import cached_property
from math import isfinite
from pathlib import Path
from socket import gethostname

from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.pick import Pick
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.plan import EarlyStop
from deepracer_genesis.campaign.plan import FoldPlan
from deepracer_genesis.campaign.scoring import drive_score
from deepracer_genesis.campaign.training import checked
from deepracer_genesis.campaign.training import train_alone
from deepracer_genesis.experiment.records import EvalRecord
from deepracer_genesis.experiment.stages import Pipeline


@dataclass(frozen=True)
class Method:
    """One way to build a driver, for example "end_to_end": from pictures to commands.

    Attributes:
        pipeline: Function that returns the whole experiment as a `>>` chain, without
            tracks. It asks `pick` for the settings that the search varies, for example
            `PPO(lr=pick.between("learning_rate", 1e-4, 1e-3, log=True))`. Domain
            randomisation stands there with fixed ranges: the same for every try.
        train: Function that trains cells and tests them on their scoring tracks. It
            returns one record for each cell, in the same order.
        first_try: Settings that you already trust, for example
            {"learning_rate": 3e-4}. Every search starts with them, so its best result
            is never worse than what you had. None: Optuna chooses the first try too.
        together: How many tries one simulator trains at once. Above 1, `train` must
            be able to train cells with different settings side by side.
        score: Function that turns a record into one number; higher is better.
        computers: Names of the computers that can run it, as `hostname` prints them,
            for example ("my-computer",) for a method whose pictures are only there. None:
            every computer.
        tries: Finished tries for each round, for example 12. None: the campaign's
            `trials_per_study`.
    """

    pipeline: Callable[[Pick], Pipeline]
    train: Callable[[Sequence[Cell]], list[EvalRecord]] = train_alone
    first_try: Mapping[str, bool | int | float | str] | None = None
    together: int = 1
    score: Callable[[EvalRecord], float] = drive_score
    computers: tuple[str, ...] | None = None
    tries: int | None = None

    def __post_init__(self) -> None:
        """Build the first try now, so that a mistake shows before any training.

        A computer that does not run the method does not build it.

        Raises:
            ValueError: If `first_try` misses a setting, has one that the pipeline does
                not ask for, or has a value that the search may not try; if the
                pipeline names tracks; or if `together` or `tries` is below 1.
        """
        if self.together < 1 or (self.tries is not None and self.tries < 1):
            raise ValueError("together and tries must be 1 or more")
        if self.first_try is None or not self.runs_here:
            return
        fixed = Fixed(self.first_try)
        checked(self.pipeline(fixed))
        if fixed.unused:
            raise ValueError(f"first_try: the pipeline does not use {fixed.unused}")

    @property
    def runs_here(self) -> bool:
        """Look for this computer in `computers`.

        Returns:
            True if this computer can run the method.
        """
        return self.computers is None or gethostname() in self.computers


@dataclass(frozen=True)
class Campaign:
    """Everything that the workers share, defined once as CAMPAIGN in a Python file.

    Tests are as random as the training, unless a pipeline's Evaluation sets keep_dr.

    Attributes:
        name: Campaign name, for example "thesis_jan".
        version: Your own label for the code, for example "1". Raise it when the code
            changes; computers with different versions cannot work together.
        database: Where the workers share the tries. "sqlite:///runs/hpo.sqlite" is a
            file for one computer; several computers need Postgres,
            "postgresql+psycopg://user:password@host/hpo?sslmode=require".
        methods: Compared methods by name, for example {"end_to_end": Method(...)}.
        tracks: The track pool, split into `n_folds` folds. Tracks that look alike,
            such as dubai_open and dubai_pro, always share a fold.
        trials_per_study: Finished tries for each method and round, unless the method
            has its own `tries`.
        search_steps: Training steps of one training, summed over its cars.
        checks: Number of checks spread over one training: drives on the training tracks,
            never on the scoring tracks.
        stop: When the checks end a training early; None, on purpose, for never.
        trial_timeout_s: Time limit in seconds for one try with all its trainings, or
            for all the tries that train together.
        n_folds: Number of folds, the groups of tracks.
        fold_seed: Seed of the fold permutation.
        rounds: One search for each entry: the index of the fold that this search never
            uses, for example (0, 1), or None to search with all folds, as in (None,).
        inner_folds: Number of trainings per try, each scored on another fold.
        search_seeds: Training seeds per inner fold.
        pruner_startup_trials: Finished tries before the median pruner acts.
        pruner_startup_cells: Trainings that every try gets before the pruner may end
            it. Then it ends if its best training so far is below the median of the
            finished tries. With `inner_folds` x seeds no try ends early.
        heartbeat_interval_s: Seconds between two signs of life of a running try.
        grace_period_s: Silence after which a try counts as dead and is retried once.
        max_failures_in_a_row: Number of failed tries in a row that stop a worker.
        uses_graphics_card: Allow one worker per graphics card. False is for trainings
            on the processor: then several workers can share a computer.
        runs_root: Parent of the campaign's output folder, relative to the working
            directory if not absolute. Default: Path("runs/campaigns").
    """

    name: str
    version: str
    database: str = field(repr=False)  # it may hold a password
    methods: Mapping[str, Method]
    tracks: tuple[str, ...]
    trials_per_study: int
    search_steps: int
    trial_timeout_s: float
    checks: int = 10
    stop: EarlyStop | None = field(default_factory=EarlyStop)
    n_folds: int = 5
    fold_seed: int = 0
    rounds: tuple[int | None, ...] = (0, 1, 2, 3, 4)
    inner_folds: int = 2
    search_seeds: tuple[int, ...] = (0,)
    pruner_startup_trials: int = 10
    pruner_startup_cells: int = 1
    heartbeat_interval_s: int = 60
    grace_period_s: int = 900
    max_failures_in_a_row: int = 3
    uses_graphics_card: bool = True
    runs_root: Path = Path("runs/campaigns")

    def __post_init__(self) -> None:
        """Check every setting now, so that a mistake does not cost a night of training.

        Raises:
            ValueError: If a setting is out of range, a name has other characters than
                letters, digits, '_' and '-', or a track is reserved.
        """
        if not self.methods or not self.rounds:
            raise ValueError("a campaign needs at least one method and one round")
        for method_name in self.methods:
            SearchStudy(self.name, method_name, 0)  # validate both names
        self._validate_settings()
        for round_index in self.rounds:  # raises for a round outside the plan
            self.plan.inner_fold_indices(round_index, self.inner_folds)

    @cached_property
    def plan(self) -> FoldPlan:
        """Split the tracks into folds, once from tracks, n_folds and fold_seed.

        Returns:
            The folds and the way they are used in each round.
        """
        return FoldPlan(self.tracks, self.n_folds, self.fold_seed)

    def _validate_settings(self) -> None:
        """Check the numbers that every try depends on.

        Raises:
            ValueError: On the first number that is out of range, or without training
                seeds.
        """
        if self.trials_per_study < 1 or self.search_steps < 1:
            raise ValueError("trials_per_study and search_steps must be positive")
        if self.checks < 1 or (self.stop and self.stop.least_checks > self.checks):
            raise ValueError("checks must be 1 or more, and enough for the early stop")
        if not isfinite(self.trial_timeout_s) or self.trial_timeout_s <= 0:
            raise ValueError("trial_timeout_s must be finite and positive")
        if self.grace_period_s <= self.heartbeat_interval_s:
            raise ValueError("grace_period_s must be longer than heartbeat_interval_s")
        if self.pruner_startup_cells < 1:
            raise ValueError("pruner_startup_cells must be 1 or more")
        if not self.search_seeds:
            raise ValueError("search_seeds must not be empty")

    def tries_of(self, method_name: str) -> int:
        """Count the finished tries that a method gets in each round.

        Args:
            method_name: Name of one of the campaign's methods.

        Returns:
            The method's own number, or the campaign's.
        """
        return self.methods[method_name].tries or self.trials_per_study

    def cells(
        self, search: SearchStudy, pipeline: Pipeline, trial_root: Path
    ) -> tuple[Cell, ...]:
        """Build a try's cells in fold order, then seed order.

        Args:
            search: The search that the try belongs to: its method and held-out round.
            pipeline: The try's pipeline, without tracks.
            trial_root: Output folder for the try; each cell gets a subfolder.

        Returns:
            One cell per inner fold and training seed.

        Raises:
            ValueError: If the search's round index is outside the fold plan.
        """
        cells: list[Cell] = []
        for inner_index in self.plan.inner_fold_indices(
            search.round_index, self.inner_folds
        ):
            train_tracks, score_tracks = self.plan.search_split(
                search.round_index, inner_index
            )
            for seed in self.search_seeds:
                cells.append(
                    Cell(
                        search.method_name,
                        pipeline,
                        seed,
                        self.search_steps,
                        train_tracks,
                        score_tracks,
                        trial_root / f"cell{len(cells)}",
                        self.checks,
                        self.stop,
                    )
                )
        return tuple(cells)

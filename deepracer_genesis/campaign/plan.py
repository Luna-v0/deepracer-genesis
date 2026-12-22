"""The fold plan: which tracks a cell trains on and which it is scored on (pure).

Round r keeps fold r as its test fold; its inner folds are r+1, r+2, ... (modulo K).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepracer_genesis.datasets.splits import PRINTED_TRACKS
from deepracer_genesis.experiment.cv import assert_no_reserved_units
from deepracer_genesis.experiment.cv import build_folds


@dataclass(frozen=True)
class Cell:
    """One training plus its evaluation: the unit of GPU work.

    The test fold of the round is deliberately not a field, so it cannot leak.

    Attributes:
        pipeline: Name of the pipeline whose `run_cell` trains this cell.
        hp: Hyperparameters of the trial.
        seed: Training seed.
        steps: Environment steps to train for.
        train_tracks: Tracks the policy may train (and pick its checkpoint) on.
        score_tracks: Tracks the cell is scored on.
        root: Folder this cell writes into; nobody else writes there.
    """

    pipeline: str
    hp: Mapping[str, Any]
    seed: int
    steps: int
    train_tracks: tuple[str, ...]
    score_tracks: tuple[str, ...]
    root: Path

    def __post_init__(self) -> None:
        overlap = set(self.train_tracks) & set(self.score_tracks)
        if overlap:
            raise ValueError(f"cell trains on its scoring tracks: {sorted(overlap)}")
        if not self.train_tracks or not self.score_tracks:
            raise ValueError("a cell needs training and scoring tracks")

    def to_json(self) -> str:
        return json.dumps(
            {
                "pipeline": self.pipeline,
                "hp": dict(self.hp),
                "seed": self.seed,
                "steps": self.steps,
                "train_tracks": list(self.train_tracks),
                "score_tracks": list(self.score_tracks),
                "root": str(self.root),
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> Cell:
        data = json.loads(text)
        return cls(
            pipeline=data["pipeline"],
            hp=data["hp"],
            seed=int(data["seed"]),
            steps=int(data["steps"]),
            train_tracks=tuple(data["train_tracks"]),
            score_tracks=tuple(data["score_tracks"]),
            root=Path(data["root"]),
        )


@dataclass(frozen=True)
class FoldPlan:
    """K folds of the track pool, built once from the pool and a seed.

    Attributes:
        tracks: The track pool; reserved tracks are refused.
        n_folds: Number of folds K, which is also the number of rounds.
        seed: Seed of the fold permutation; part of the campaign's identity.
        folds: The K folds, filled in from the other three fields.
    """

    tracks: tuple[str, ...]
    n_folds: int = 5
    seed: int = 0
    folds: tuple[tuple[str, ...], ...] = field(init=False)

    def __post_init__(self) -> None:
        assert_no_reserved_units(self.tracks, PRINTED_TRACKS)
        object.__setattr__(
            self, "folds", build_folds(self.tracks, self.n_folds, self.seed)
        )

    def test_fold(self, round_: int) -> tuple[str, ...]:
        """The tracks that round `round_` never searches on."""
        return self.folds[self._checked(round_)]

    def inner_folds(self, round_: int, count: int) -> tuple[int, ...]:
        """Indices of the first `count` inner folds of a round: r+1, r+2, ... mod K.

        Raises:
            ValueError: If `count` is not between 1 and K-1.
        """
        if not 1 <= count <= self.n_folds - 1:
            raise ValueError(f"inner folds must be 1..{self.n_folds - 1}, got {count}")
        r = self._checked(round_)
        return tuple((r + k) % self.n_folds for k in range(1, count + 1))

    def search_split(
        self, round_: int, inner: int
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Training and scoring tracks of one inner fold of a round.

        Returns:
            (train_tracks, score_tracks): the other K-2 folds, and fold `inner`.

        Raises:
            ValueError: If `inner` is the round's test fold.
        """
        r = self._checked(round_)
        if inner == r:
            raise ValueError(f"fold {inner} is the test fold of round {r}")
        train = tuple(
            t for i, fold in enumerate(self.folds) if i not in (r, inner) for t in fold
        )
        return train, self.folds[self._checked(inner)]

    def _checked(self, index: int) -> int:
        if not 0 <= index < self.n_folds:
            raise ValueError(f"fold/round must be 0..{self.n_folds - 1}, got {index}")
        return index


def search_cells(
    plan: FoldPlan,
    round_: int,
    *,
    inner_folds: int,
    seeds: Sequence[int],
    pipeline: str,
    hp: Mapping[str, Any],
    steps: int,
    root: Path,
) -> tuple[Cell, ...]:
    """The cells of one trial, fold-major: every trial reports its folds in one order.

    Args:
        plan: The campaign's fold plan.
        round_: The round whose test fold must stay unseen.
        inner_folds: How many inner folds a trial visits.
        seeds: Training seeds per inner fold.
        pipeline: Pipeline name.
        hp: The trial's hyperparameters.
        steps: Training steps per cell.
        root: The trial's folder; cell k writes to `root / f"cell{k}"`.

    Returns:
        `inner_folds * len(seeds)` cells.
    """
    cells = []
    for inner in plan.inner_folds(round_, inner_folds):
        train, score = plan.search_split(round_, inner)
        for seed in seeds:
            cells.append(
                Cell(
                    pipeline=pipeline,
                    hp=dict(hp),
                    seed=seed,
                    steps=steps,
                    train_tracks=train,
                    score_tracks=score,
                    root=root / f"cell{len(cells)}",
                )
            )
    return tuple(cells)

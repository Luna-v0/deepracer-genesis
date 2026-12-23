"""Build folds and assign training and scoring tracks to individual cells."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from deepracer_genesis.datasets.splits import PRINTED_TRACKS
from deepracer_genesis.experiment.cv import assert_no_reserved_units
from deepracer_genesis.experiment.cv import build_folds


@dataclass(frozen=True)
class Cell:
    """One training run and its evaluation.

    Attributes:
        method_name: Name of the method that runs this cell, for example "state".
        hp: Trial hyperparameters, for example {"lr": 0.001}.
        seed: Training seed.
        steps: Environment steps to train for.
        train_tracks: Tracks used for training and checkpoint selection.
        score_tracks: Tracks used to score the trained policy.
        root: Output folder reserved for this cell.
    """

    method_name: str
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


@dataclass(frozen=True)
class FoldPlan:
    """Track pool partitioned into folds, one for each outer round.

    Attributes:
        tracks: Track pool, excluding reserved tracks.
        n_folds: Number of folds and outer rounds, for example 5.
        seed: Seed of the fold permutation, part of the campaign's identity.
    """

    tracks: tuple[str, ...]
    n_folds: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        assert_no_reserved_units(self.tracks, PRINTED_TRACKS)

    @cached_property
    def folds(self) -> tuple[tuple[str, ...], ...]:
        """The tracks in `n_folds` groups, built once."""
        return build_folds(self.tracks, self.n_folds, self.seed)

    def test_fold(self, round_index: int) -> tuple[str, ...]:
        """Find the tracks held out from the search in one round.

        Args:
            round_index: Index of the held-out fold, for example 0.

        Returns:
            Track names in the test fold.

        Raises:
            ValueError: If the index is outside the fold plan.
        """
        return self.folds[self._checked(round_index)]

    def inner_folds(self, round_index: int, count: int) -> tuple[int, ...]:
        """Choose the next `count` folds, wrapping around after the last fold.

        Args:
            round_index: Index of the held-out fold, for example 4 in a five-fold plan.
            count: Number of scoring folds to visit, for example 2.

        Returns:
            Scoring fold indices, for example (0, 1) in round 4 of five folds.

        Raises:
            ValueError: If the round is invalid or count is outside 1 to K-1.
        """
        if not 1 <= count <= self.n_folds - 1:
            raise ValueError(f"inner folds must be 1..{self.n_folds - 1}, got {count}")
        self._checked(round_index)
        return tuple(
            (round_index + offset) % self.n_folds for offset in range(1, count + 1)
        )

    def search_split(
        self, round_index: int, inner_index: int
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split the available tracks for one inner fold.

        Args:
            round_index: Index of the held-out test fold, for example 0.
            inner_index: Index of the fold scored during search, for example 1.

        Returns:
            Training tracks from the other K-2 folds, and tracks in the scoring fold.

        Raises:
            ValueError: If either index is invalid or both refer to the same fold.
        """
        self._checked(round_index)
        if inner_index == round_index:
            raise ValueError(
                f"fold {inner_index} is the test fold of round {round_index}"
            )
        train_tracks = tuple(
            track
            for index, fold in enumerate(self.folds)
            if index not in (round_index, inner_index)
            for track in fold
        )
        return train_tracks, self.folds[self._checked(inner_index)]

    def _checked(self, index: int) -> int:
        """Return a fold index after checking its bounds."""
        if not 0 <= index < self.n_folds:
            raise ValueError(f"fold/round must be 0..{self.n_folds - 1}, got {index}")
        return index

"""Build folds and assign training and scoring tracks to individual cells."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from random import Random

from deepracer_genesis.datasets.splits import PRINTED_TRACKS
from deepracer_genesis.datasets.splits import base_circuit
from deepracer_genesis.experiment.cv import assert_no_reserved_units
from deepracer_genesis.experiment.stages import Pipeline


@dataclass(frozen=True)
class EarlyStop:
    """When to end a training that no longer gets better.

    Attributes:
        least_checks: Checks that every training gets, for example 3.
        patience: End after this many checks in a row without a gain.
        least_gain: Smallest gain over the best earlier check that counts, in laps:
            0.03 is 3 percent of a lap more for the average car.
    """

    least_checks: int = 3
    patience: int = 2
    least_gain: float = 0.03

    def __post_init__(self) -> None:
        """Check the three numbers.

        Raises:
            ValueError: If a number of checks is below 1 or the gain is negative.
        """
        if self.least_checks < 1 or self.patience < 1 or self.least_gain < 0:
            raise ValueError(
                "early stop: checks must be 1 or more, the gain not negative"
            )


@dataclass(frozen=True)
class Cell:
    """One training run and its evaluation.

    Attributes:
        method_name: Name of the method that runs this cell, for example "state".
        pipeline: What the method's pipeline function returned for this try, without
            tracks, seed and steps.
        seed: Training seed.
        steps: Environment steps to train for.
        train_tracks: Tracks used for training and checkpoint selection.
        score_tracks: Tracks used to score the trained policy.
        root: Output folder reserved for this cell.
        checks: Number of test drives spread over the steps, on the training tracks.
        stop: When these checks end the training early, or None for never.
    """

    method_name: str
    pipeline: Pipeline
    seed: int
    steps: int
    train_tracks: tuple[str, ...]
    score_tracks: tuple[str, ...]
    root: Path
    checks: int
    stop: EarlyStop | None

    def __post_init__(self) -> None:
        """Check that the policy is never scored on a track that it trained on.

        Raises:
            ValueError: If a track is in both lists, or if one of them is empty.
        """
        overlap = set(self.train_tracks) & set(self.score_tracks)
        if overlap:
            raise ValueError(f"cell trains on its scoring tracks: {sorted(overlap)}")
        if not self.train_tracks or not self.score_tracks:
            raise ValueError("a cell needs training and scoring tracks")


@dataclass(frozen=True)
class FoldPlan:
    """Track pool partitioned into folds.

    Attributes:
        tracks: Track pool, excluding reserved tracks.
        n_folds: Number of folds, for example 5.
        seed: Seed of the fold permutation, part of the campaign's identity.
    """

    tracks: tuple[str, ...]
    n_folds: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        """Check that the pool leaves out the tracks kept for the final test.

        Raises:
            ValueError: If a reserved track is in the pool.
        """
        assert_no_reserved_units(self.tracks, PRINTED_TRACKS)

    @cached_property
    def folds(self) -> tuple[tuple[str, ...], ...]:
        """Split the tracks into groups, once; tracks that look alike stay together.

        Returns:
            `n_folds` groups of track names, as equal in size as the pairs allow; the
            seed decides which track goes where.

        Raises:
            ValueError: If a track appears twice or there are too few for the folds.
        """
        relatives = _relatives(self.tracks)
        if len(set(self.tracks)) != len(self.tracks):
            raise ValueError("a track appears twice")
        if not 2 <= self.n_folds <= len(relatives):
            raise ValueError(f"cannot make {self.n_folds} folds of these tracks")
        Random(self.seed).shuffle(relatives)
        folds: list[list[str]] = [[] for _ in range(self.n_folds)]
        for family in sorted(relatives, key=len, reverse=True):
            min(folds, key=len).extend(family)
        return tuple(tuple(fold) for fold in folds)

    def test_fold(self, round_index: int | None) -> tuple[str, ...]:
        """Find the tracks held out from the search in one round.

        Args:
            round_index: Index of the held-out fold, for example 0. None is refused.

        Returns:
            Track names in the test fold.

        Raises:
            ValueError: If the index is outside the fold plan, or if the search used
                all folds: then only other tracks can give the final result.
        """
        if round_index is None:
            raise ValueError("the search used all folds; take other tracks as the test")
        return self.folds[self._checked(round_index)]

    def inner_fold_indices(
        self, round_index: int | None, count: int
    ) -> tuple[int, ...]:
        """Choose the next `count` folds, wrapping around after the last fold.

        Args:
            round_index: Index of the held-out fold, for example 4 in a five-fold plan,
                or None if all folds are used.
            count: Number of scoring folds to visit, for example 2.

        Returns:
            Scoring fold indices, for example (0, 1) in round 4 of five folds.

        Raises:
            ValueError: If the round is invalid or there are not that many folds.
        """
        folds = list(range(self.n_folds))
        if round_index is not None:
            self._checked(round_index)
            folds = folds[round_index + 1 :] + folds[:round_index]
        if not 1 <= count <= len(folds):
            raise ValueError(f"inner folds must be 1..{len(folds)}, got {count}")
        return tuple(folds[:count])

    def search_split(
        self, round_index: int | None, inner_index: int
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split the available tracks for one inner fold.

        Args:
            round_index: Index of the held-out test fold, for example 0, or None if all
                folds are used.
            inner_index: Index of the fold scored during search, for example 1.

        Returns:
            Training tracks from all other folds, and tracks in the scoring fold.

        Raises:
            ValueError: If either index is invalid or both refer to the same fold.
        """
        if round_index is not None:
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
        """Check the bounds of an index.

        Args:
            index: Number of a fold, or of the round that holds this fold out.

        Returns:
            The same index.

        Raises:
            ValueError: If the plan has no fold with this index.
        """
        if not 0 <= index < self.n_folds:
            raise ValueError(f"fold/round must be 0..{self.n_folds - 1}, got {index}")
        return index


def _relatives(tracks: Sequence[str]) -> list[list[str]]:
    """Put tracks with nearly the same shape together, for example dubai_open and _pro.

    Args:
        tracks: Names of the tracks.

    Returns:
        Families of one or more tracks, in the order of their first track.
    """
    families: defaultdict[str, list[str]] = defaultdict(list)
    for track in tracks:
        shape = base_circuit(track)
        for ending in ("_open", "_pro", "_mini"):
            shape = shape.removesuffix(ending)
        families[shape].append(track)
    return list(families.values())

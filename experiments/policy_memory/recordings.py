"""Sorts the recorded FULL errors by track, direction and place, apart for training and test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from experiments.feature_match.road_values import NAMES
from experiments.input_errors.gross import COLUMNS
from experiments.input_errors.gross import bridged
from experiments.input_errors.gross import drive_numbers
from experiments.input_errors.gross import spread_of_size_2
from experiments.input_errors.gross import widened
from experiments.input_errors.settings import GROSS_MARGIN
from experiments.input_errors.settings import GROSS_SPREADS
from experiments.policy_memory.inputs import ONLY_GROSS
from experiments.policy_memory.inputs import TEST
from experiments.policy_memory.inputs import TRAINING
from experiments.policy_memory.inputs import UNSEEN
from experiments.policy_memory.inputs import WITHOUT_GROSS
from experiments.policy_memory.inputs import error_file
from experiments.policy_memory.settings import BIN_M
from experiments.policy_memory.settings import DRIVES
from experiments.policy_memory.settings import LOOKS
from experiments.policy_memory.settings import PLACES
from experiments.policy_memory.settings import POLICIES
from experiments.policy_memory.settings import VALUES
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.speed_step.settings import UNSEEN_TRACKS

if TYPE_CHECKING:
    from collections.abc import Sequence

NO_MOMENT = -1


@dataclass(frozen=True)
class TrackDrives:
    """The recorded drives on one track, ordered by policy, then look.

    Attributes:
        errors: ``(moments, len(NAMES))`` all drives in a row; values never recorded are 0.
        ends: ``(moments,)`` True at the last moment of each drive.
        moments: ``(drives, places)`` which moment belongs to each 0.1 m; ``NO_MOMENT`` is a
            place that the drive did not reach.
        signs: ``(LOOKS,)`` the direction in which each look drove, 1 or -1.
    """

    errors: np.ndarray
    ends: np.ndarray
    moments: np.ndarray
    signs: np.ndarray


def moments_by_place(station: np.ndarray, sign: int, length_m: float) -> np.ndarray:
    """Finds the moment in which a car was at each piece of the road.

    Args:
        station: ``(moments,)`` metres along the middle of the road, during one lap or less.
        sign: 1 when driving along the track's points, -1 against them.
        length_m: Length of the track.

    Returns:
        ``(places,)`` number of the moment, ``NO_MOMENT`` where the car never was.
    """
    step = np.diff(station) * sign
    step = np.remainder(step + length_m / 2, length_m) - length_m / 2
    driven = np.maximum.accumulate(np.concatenate(([0.0], np.cumsum(step))))
    middle = (np.arange(int(np.ceil(length_m / BIN_M))) + 0.5) * BIN_M
    ahead = np.remainder((middle - station[0]) * sign, length_m)
    found = np.searchsorted(driven, ahead, side="right") - 1
    return np.where(ahead <= driven[-1], found, NO_MOMENT)


def drives_on(track: str) -> TrackDrives:
    """Reads the recorded drives of one track and their places."""
    with np.load(DRIVES / f"{track}_{VALUES}.npz") as saved:
        if tuple(saved["names"]) != NAMES:
            raise ValueError(f"{track} holds other values")
        errors, ends = np.nan_to_num(saved["errors"]), saved["ends"]
    first = np.concatenate(([0], np.flatnonzero(ends)[:-1] + 1))
    with np.load(PLACES / f"{track}.npz") as saved:
        signs, length_m = saved["sign"], float(saved["total"])
        rows = [
            moments_by_place(saved["station"][drive, :length], int(signs[drive]), length_m)
            for drive, length in enumerate(saved["length"])
        ]
    moments = np.stack(rows)
    moments = np.where(moments == NO_MOMENT, NO_MOMENT, moments + first[:, None])
    return TrackDrives(errors, ends, moments, signs[:LOOKS].astype(int))


def completed(moments: np.ndarray) -> np.ndarray:
    """Lets another drive go on where a drive ended too early.

    Args:
        moments: ``(drives, places)`` of drives in one direction, see ``TrackDrives``.

    Returns:
        The same; ``NO_MOMENT`` only where none of them ever was.
    """
    whole = moments.copy()
    for shift in range(1, len(moments)):
        whole = np.where(whole == NO_MOMENT, np.roll(moments, -shift, axis=0), whole)
    return whole


def split_looks(signs: np.ndarray) -> tuple[list[int], list[int]]:
    """Keeps half of the looks of every direction, rounded down, for the test only.

    Args:
        signs: See ``TrackDrives``.

    Returns:
        Numbers of the training looks and of the test looks.
    """
    training, test = [], []
    for sign in (-1, 1):
        looks = np.flatnonzero(signs == sign).tolist()
        kept = len(looks) // 2
        test += looks[len(looks) - kept :]
        training += looks[: len(looks) - kept]
    return training, test


def joined(
    tracks: Sequence[str], drives: Sequence[TrackDrives], looks: Sequence[Sequence[int]]
) -> dict[str, np.ndarray]:
    """Puts the chosen looks of all tracks into the form that ``PlaceErrors`` reads.

    Args:
        tracks: Names.
        drives: The recorded drives of each track.
        looks: The looks to use on each track.
    """
    places = max(one.moments.shape[1] for one in drives)
    moments_before = np.cumsum([0, *(len(one.errors) for one in drives)])
    nowhere = moments_before[-1]  # the row of zeros after all errors
    first, count = np.zeros((2, len(tracks), 2), dtype=np.int64)
    rows = []
    for number, (one, chosen) in enumerate(zip(drives, looks, strict=True)):
        by_look = one.moments.reshape(POLICIES, LOOKS, -1)
        for side, sign in enumerate((-1, 1)):
            first[number, side] = len(rows)
            own = [completed(by_look[:, look]) for look in chosen if one.signs[look] == sign]
            if own:  # where every drive of a look failed at one place, another look goes on
                whole = completed(np.concatenate(own))
                whole = np.where(whole == NO_MOMENT, nowhere, whole + moments_before[number])
                rows += list(np.pad(whole, ((0, 0), (0, places - whole.shape[1])), mode="edge"))
            count[number, side] = len(rows) - first[number, side]
    rows.append(np.full(places, nowhere))
    errors = np.concatenate([*(one.errors for one in drives), np.zeros((1, len(NAMES)))])
    return {
        "tracks": np.array(tracks),
        "errors": errors.astype(np.float32),
        "moments": np.stack(rows).astype(np.int32),
        "first": first,
        "count": count,
    }


def gross_forms(errors: np.ndarray, ends: np.ndarray) -> dict[str, np.ndarray]:
    """Changes the errors as in the test of the gross mistakes of 31 December.

    Args:
        errors: ``(moments, len(NAMES))``.
        ends: ``(moments,)`` True at the last moment of each drive.

    Returns:
        ``WITHOUT_GROSS``: a straight line across every gross zone. ``ONLY_GROSS``: no errors
        outside the zones.
    """
    drives = drive_numbers(ends)
    beyond = np.abs(errors[:, COLUMNS]) > GROSS_SPREADS * spread_of_size_2()
    zones = widened(beyond.any(axis=1), drives, GROSS_MARGIN)
    without, _ = bridged(errors, zones, drives)
    return {WITHOUT_GROSS: without, ONLY_GROSS: np.where(zones[:, None], errors, 0)}


def write_errors() -> list[str]:
    """Writes one file for each kind of recorded errors.

    Returns:
        Lines about what the files hold.
    """
    drives = [drives_on(track) for track in TRAINING_TRACKS]
    splits = [split_looks(one.signs) for one in drives]
    unseen = [drives_on(track) for track in UNSEEN_TRACKS]
    files = {
        TRAINING: joined(TRAINING_TRACKS, drives, [split[0] for split in splits]),
        TEST: joined(TRAINING_TRACKS, drives, [split[1] for split in splits]),
        UNSEEN: joined(UNSEEN_TRACKS, unseen, [range(LOOKS)] * len(unseen)),
    }
    ends = np.concatenate([one.ends for one in drives])
    for name, errors in gross_forms(files[TEST]["errors"][:-1], ends).items():
        zero = np.zeros((1, len(NAMES)), dtype=np.float32)
        files[name] = files[TEST] | {"errors": np.concatenate([errors, zero])}
    lines = []
    for name, arrays in files.items():
        error_file(name).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(error_file(name), **arrays)
        empty = (arrays["moments"][:-1] == len(arrays["errors"]) - 1).mean()
        lines.append(
            f"{name}: {len(arrays['moments']) - 1} drives, directions without one "
            f"{(arrays['count'] == 0).sum()} of {arrays['count'].size}, places without an error "
            f"{100 * empty:.2f} %"
        )
    return lines

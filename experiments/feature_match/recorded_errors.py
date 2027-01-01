"""Joins the network's errors from drives into the file that ``RecordedErrors`` replays."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from experiments.feature_match.road_values import NAMES


def first_drive(step: np.ndarray) -> np.ndarray:
    """Finds the moments of a car's first drive, each decision once.

    Args:
        step: Number of the decision at every recorded moment; it falls when a car starts again.

    Returns:
        Places of these moments, in time order.
    """
    change = np.diff(step, prepend=step[0] - 1)
    again = np.flatnonzero(change < 0)
    end = again[0] if len(again) else len(step)
    return np.flatnonzero(change[:end] > 0)


def join_drives(files: Iterable[Path], out: Path) -> str:
    """Writes the errors of all first drives one after the other.

    Args:
        files: Traces from ``PictureFeatures.save_trace``.
        out: The ``.npz`` file to write.

    Returns:
        One line for every value that the network read, see ``describe``.
    """
    drives = []
    for file in files:
        with np.load(file) as saved:
            if tuple(saved["names"]) != NAMES:
                raise ValueError(f"{file} holds other values")
            step, error = saved["step"], saved["error"]
        for car in range(step.shape[1]):
            drives.append(error[first_drive(step[:, car]), car])
    errors = np.concatenate(drives).astype(np.float32)
    ends = np.zeros(len(errors), dtype=bool)
    ends[np.cumsum([len(drive) for drive in drives]) - 1] = True
    np.savez_compressed(out, names=NAMES, errors=errors, ends=ends)
    return describe(errors, ends)


def describe(errors: np.ndarray, ends: np.ndarray) -> str:
    """Writes the bias, the spread and how alike neighbouring decisions are, for every value.

    Args:
        errors: ``(moments, len(NAMES))`` in metres, radians and m/s; a column of "not a number"
            is a value that the network did not read, and gets no line.
        ends: True at the last moment of each drive.
    """
    inside = np.flatnonzero(~ends[:-1])
    centred = errors - errors.mean(axis=0)
    alike = (centred[inside] * centred[inside + 1]).mean(axis=0) / centred.var(axis=0)
    rows = zip(NAMES, errors.mean(axis=0), errors.std(axis=0), alike, strict=True)
    lines = [f"{len(errors)} moments of {ends.sum()} drives"]
    lines += [
        f"{name:14} bias {bias:+.3f} spread {spread:.3f} next decision {same:.2f}"
        for name, bias, spread, same in rows
        if not np.isnan(bias)
    ]
    return "\n".join(lines)

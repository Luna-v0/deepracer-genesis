"""Finds the gross moments in recorded reading errors and takes them, or others, out."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import SETS
from experiments.input_errors.gaussian import ONLY_GROSS
from experiments.input_errors.gaussian import WITHOUT_GROSS
from experiments.input_errors.gaussian import WITHOUT_OTHERS
from experiments.input_errors.settings import FULL_ERRORS
from experiments.input_errors.settings import GROSS_FORMS
from experiments.input_errors.settings import GROSS_MARGIN
from experiments.input_errors.settings import GROSS_SEED
from experiments.input_errors.settings import GROSS_SPREADS
from experiments.input_errors.settings import NETWORK_ERRORS
from experiments.input_errors.settings import VALUES

COLUMNS = [NAMES.index(name) for name in SETS[VALUES]]
TRIES = 200  # random places for a run in its own drive, before it goes to another one


def spread_of_size_2() -> np.ndarray:
    """Measures the network's errors on plain pictures.

    Returns:
        ``(values,)`` twice their standard deviation, in metres.
    """
    with np.load(NETWORK_ERRORS) as saved:
        return 2 * saved["errors"][:, COLUMNS].astype(float).std(axis=0)


def drive_numbers(ends: np.ndarray) -> np.ndarray:
    """Numbers the drives.

    Args:
        ends: ``(moments,)`` True at the last moment of each drive.

    Returns:
        ``(moments,)`` number of the drive of every moment.
    """
    return np.cumsum(ends) - ends


def widened(moments: np.ndarray, drives: np.ndarray, margin: int) -> np.ndarray:
    """Adds the moments before and after, inside the same drive.

    Args:
        moments: ``(moments,)`` True at the chosen ones.
        drives: From ``drive_numbers``.
        margin: How many to add on each side.

    Returns:
        ``(moments,)`` True at the chosen ones and their neighbours.
    """
    wide = moments.copy()
    for shift in range(1, margin + 1):
        same = drives[shift:] == drives[:-shift]
        wide[shift:] |= moments[:-shift] & same
        wide[:-shift] |= moments[shift:] & same
    return wide


def runs_of(moments: np.ndarray, drives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finds the runs of chosen moments; a run ends with its drive.

    Args:
        moments: ``(moments,)`` True at the chosen ones.
        drives: From ``drive_numbers``.

    Returns:
        First moment and length of every run.
    """
    new_drive = np.diff(drives, prepend=-1) != 0
    before = np.concatenate(([False], moments[:-1])) & ~new_drive
    first = np.flatnonzero(moments & ~before)
    number = np.cumsum(moments & ~before)[moments] - 1
    return first, np.bincount(number, minlength=len(first))


def other_runs(
    zones: np.ndarray, drives: np.ndarray, random: np.random.Generator
) -> tuple[np.ndarray, int]:
    """Chooses other runs with the same lengths, which touch neither a zone nor each other.

    Args:
        zones: ``(moments,)`` True in the gross zones.
        drives: From ``drive_numbers``.
        random: Draws the places.

    Returns:
        ``(moments,)`` True in the other runs, and how many runs had to go to another drive.
    """
    first_of = np.flatnonzero(np.diff(drives, prepend=-1))
    end_of = np.append(first_of[1:], len(drives))
    taken, chosen, moved = zones.copy(), np.zeros_like(zones), 0
    first, length = runs_of(zones, drives)
    for longest in np.argsort(-length, kind="stable"):  # long runs need the most room
        size, drive, tries = length[longest], drives[first[longest]], 0
        while True:
            tries += 1
            here = drive if tries <= TRIES else random.integers(len(first_of))
            low, high = first_of[here], end_of[here]
            if high - low < size:
                continue
            start = random.integers(low, high - size + 1)
            if not taken[max(low, start - 1) : min(high, start + size + 1)].any():
                break
        taken[start : start + size] = chosen[start : start + size] = True
        moved += here != drive
    return chosen, moved


def bridged(errors: np.ndarray, out: np.ndarray, drives: np.ndarray) -> tuple[np.ndarray, int]:
    """Replaces moments by a straight line between the good ones before and after.

    Args:
        errors: ``(moments, values)`` recorded errors.
        out: ``(moments,)`` True at the moments to replace.
        drives: From ``drive_numbers``.

    Returns:
        The new errors, and how many drives have no good moment; those get no errors at all.
    """
    new, empty = errors.copy(), 0
    for drive in np.unique(drives[out]):
        low, high = np.searchsorted(drives, (drive, drive + 1))
        bad = out[low:high]
        if bad.all():
            new[low:high], empty = 0, empty + 1
            continue
        places = np.arange(low, high)
        for column in range(errors.shape[1]):
            line = np.interp(places[bad], places[~bad], errors[low:high, column][~bad])
            new[places[bad], column] = line
    return new, empty


def write_forms(out: Path = GROSS_FORMS) -> list[str]:
    """Writes the three changed forms of the errors recorded from FULL pictures.

    Args:
        out: Folder for one file per form.

    Returns:
        Lines about what was changed.
    """
    with np.load(FULL_ERRORS) as saved:
        every, ends = saved["errors"], saved["ends"]
    errors, drives, unit = every[:, COLUMNS], drive_numbers(ends), spread_of_size_2()
    gross = (np.abs(errors) > GROSS_SPREADS * unit).any(axis=1)
    zones = widened(gross, drives, GROSS_MARGIN)
    others, moved = other_runs(zones, drives, np.random.default_rng(GROSS_SEED))
    without_gross, empty = bridged(errors, zones, drives)
    without_others, _ = bridged(errors, others, drives)
    forms = {
        WITHOUT_GROSS: without_gross,
        WITHOUT_OTHERS: without_others,
        ONLY_GROSS: np.where(zones[:, None], errors, 0),
    }
    out.mkdir(parents=True, exist_ok=True)
    counts = (
        f"{len(gross)} moments in {drives[-1] + 1} drives; gross {100 * gross.mean():.2f} %; "
        f"zones {100 * zones.mean():.2f} % in {len(runs_of(zones, drives)[0])} runs; "
        f"others {100 * others.mean():.2f} %, {moved} of the runs moved to another drive; "
        f"{empty} drives without a good moment"
    )
    lines = [counts]
    for name, form in {"as recorded": errors, **forms}.items():
        spread = ", ".join(f"{100 * one:.1f}" for one in form.std(axis=0))
        still = (np.abs(form) > GROSS_SPREADS * unit).any(axis=1).mean()
        lines.append(f"{name}: spread of the values in cm {spread}; gross {100 * still:.2f} %")
        if name in forms:
            whole = every.copy()
            whole[:, COLUMNS] = form
            np.savez_compressed(out / f"{name}.npz", names=NAMES, errors=whole, ends=ends)
    return lines

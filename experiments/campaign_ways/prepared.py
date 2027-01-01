"""Finds the files that ``prepare.py`` made before the campaign, or says that they are missing.

One folder per set of training tracks: what is in it learned from these tracks only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

PROGRAM = "experiments/campaign_ways/prepare.py"
TRACKS_FILE = "tracks.txt"  # the training tracks of a folder, one per line


class NotPrepared(FileNotFoundError):
    """A file that ``prepare.py`` should have made is missing."""


def find_folder(prepared: Path, train_tracks: Sequence[str]) -> Path:
    """Find the folder of one set of training tracks.

    Args:
        prepared: ``PREPARED`` of ``question_1.py``.
        train_tracks: Track names in any order.

    Returns:
        For example ``prepared_1/set_2``.

    Raises:
        NotPrepared: If there is none. Files of other tracks must never be used: they could
            know a scoring track, and the score would be too good.
    """
    for folder in sorted(prepared.glob("set_*")):
        if (folder / TRACKS_FILE).read_text().split("\n") == sorted(train_tracks):
            return folder
    raise NotPrepared(f"{prepared} has nothing for these tracks. Run {PROGRAM} first")


def make_folder(prepared: Path, train_tracks: Sequence[str]) -> Path:
    """Find the folder of one set of training tracks, or create it.

    Args:
        prepared: See ``find_folder``.
        train_tracks: See ``find_folder``.

    Returns:
        The folder.
    """
    try:
        return find_folder(prepared, train_tracks)
    except NotPrepared:
        folder = prepared / f"set_{len(list(prepared.glob('set_*'))) + 1}"
        folder.mkdir(parents=True)
        (folder / TRACKS_FILE).write_text("\n".join(sorted(train_tracks)))
        return folder


def teacher_file(folder: Path, seed: int) -> Path:
    """Name the file of a teacher.

    Args:
        folder: From ``find_folder``.
        seed: Number of the repeat.

    Returns:
        The saved network.
    """
    return folder / f"teachers/s{seed}.pt"


def reader_file(folder: Path, seed: int) -> Path:
    """Name the file of a reader that drives together with a policy.

    Args:
        folder: From ``find_folder``.
        seed: Number of the repeat.

    Returns:
        The saved network.
    """
    return folder / f"readers/s{seed}.pt"


def errors_file(folder: Path) -> Path:
    """Name the file of the recorded reading errors that a policy replays while it learns.

    Args:
        folder: From ``find_folder``.

    Returns:
        The ``.npz`` file for ``RecordedErrors``.
    """
    return folder / "errors/errors.npz"


def existing(file: Path) -> Path:
    """Make sure that a prepared file is there.

    Args:
        file: From one of the functions above.

    Returns:
        The same path.

    Raises:
        NotPrepared: If it is missing.
    """
    if not file.exists():
        raise NotPrepared(f"{file} is missing. Run {PROGRAM} first")
    return file

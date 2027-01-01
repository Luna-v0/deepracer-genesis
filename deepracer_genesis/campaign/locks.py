"""Files that only one program at a time can hold, on one computer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from contextlib import contextmanager
from fcntl import LOCK_EX
from fcntl import LOCK_NB
from fcntl import flock
from multiprocessing import get_context
from pathlib import Path
from tempfile import gettempdir

from torch import cuda

from deepracer_genesis.campaign.definition import Campaign


class CardRefused(RuntimeError):
    """The graphics card is missing, or another worker uses it."""


@contextmanager
def file_lock(path: Path, *, wait: bool) -> Iterator[None]:
    """Hold a file for the length of a `with` block; a program that dies lets it go.

    Args:
        path: The file; it is created if needed and stays there, empty.
        wait: Wait until the file is free, instead of raising an error.

    Yields:
        Nothing; the file is held.

    Raises:
        BlockingIOError: If another program holds the file and `wait` is False.
    """
    with path.open("a") as file:
        flock(file, LOCK_EX if wait else LOCK_EX | LOCK_NB)
        yield


@contextmanager
def card_for_one_worker(campaign: Campaign) -> Iterator[None]:
    """Keep the graphics card for this worker, if the campaign uses one.

    Args:
        campaign: Tells whether its trainings use the card.

    Yields:
        Nothing; no other worker on this computer can take the card.

    Raises:
        CardRefused: If there is no card, or if another worker has it.
    """
    if not campaign.uses_graphics_card:
        yield
        return
    with ExitStack() as held:
        try:
            held.enter_context(file_lock(_card_file(_card_id()), wait=False))
        except BlockingIOError:
            raise CardRefused(
                "another worker already uses this graphics card; this one stops"
            ) from None
        yield


def _card_file(card: str) -> Path:
    """Name the file that stands for one graphics card.

    Args:
        card: The card's own number, the same for every program.

    Returns:
        A path in this computer's folder for temporary files.
    """
    return Path(gettempdir()) / f"deepracer-campaign-card-{card}.lock"


def _card_id() -> str:
    """Ask which card the trainings will use, without using its memory here.

    Returns:
        The number that the maker gave to the card.

    Raises:
        CardRefused: If this computer offers no graphics card.
    """
    with get_context("spawn").Pool(1) as other_process:
        card = other_process.apply(_read_card_id)
    if card is None:
        raise CardRefused(
            "no graphics card found; for trainings on the processor set "
            "uses_graphics_card=False in the campaign"
        )
    return card


def _read_card_id() -> str | None:
    """Read the number of the first card that PyTorch may use.

    Returns:
        The number, or None without a card.
    """
    if not cuda.is_available():
        return None
    return str(cuda.get_device_properties(0).uuid)

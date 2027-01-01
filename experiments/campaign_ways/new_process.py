"""Runs one step of a training in a new program, because Genesis cannot free its memory."""

from __future__ import annotations

from collections.abc import Callable
from multiprocessing import get_context
from multiprocessing import parent_process
from os import _exit
from threading import Thread

ORPHANED = 70  # exit code of a step whose starter died


def in_new_process(work: Callable[..., None], *values: object) -> None:
    """Do some work in a new program and wait for it.

    Args:
        work: A function at the top level of a module.
        *values: What it gets; they are copied into the new program.

    Raises:
        RuntimeError: If the work fails; its own error is in the output above.
    """
    process = get_context("spawn").Process(target=_run, args=(work, values))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{work.__name__} ended with exit code {process.exitcode}")


def _run(work: Callable[..., None], values: tuple[object, ...]) -> None:
    """Do the work, and end at once when the program that waits for it is gone.

    Args:
        work: See ``in_new_process``.
        values: See ``in_new_process``.
    """
    # The campaign kills a try that takes too long; its steps must not keep the card.
    Thread(target=_end_with_parent, daemon=True).start()
    work(*values)


def _end_with_parent() -> None:
    """Wait for the starting program to end, then end this one."""
    parent_process().join()
    _exit(ORPHANED)

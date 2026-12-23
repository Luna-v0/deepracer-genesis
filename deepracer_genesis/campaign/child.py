"""Spawn and supervise the process that runs a training cell."""

from __future__ import annotations

import os
import signal
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing import parent_process
from pickle import PicklingError
from threading import Thread
from time import monotonic

from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment.records import RECORD_NAME
from deepracer_genesis.experiment.records import EvalRecord

LOG_FILE = "child.log"
RESULT_DIR = "result"


class CellFailed(RuntimeError):
    """The cell crashed, timed out, or left no usable record."""


@dataclass(frozen=True)
class CellOutcome:
    """Outcome of a finished training cell.

    Attributes:
        record: Evaluation record returned by the method's cell function.
        seconds: Wall-clock elapsed time including process startup.
    """

    record: EvalRecord
    seconds: float


def run_in_child(
    run_cell: Callable[[Cell], EvalRecord], cell: Cell, timeout_s: float
) -> CellOutcome:
    """Run a cell with a wall-clock limit and capture its output in child.log.

    Args:
        run_cell: Method's top-level function returning an EvalRecord for a cell.
        cell: Settings and output folder for one training and scoring run.
        timeout_s: Seconds left in the trial's budget.

    Returns:
        The cell's evaluation record and time spent in the child.

    Raises:
        CellFailed: If the process fails to start, fails to finish, or writes no record.
    """
    record_file = cell.root / RESULT_DIR / RECORD_NAME
    try:
        cell.root.mkdir(parents=True, exist_ok=True)
        record_file.unlink(missing_ok=True)
        seconds = _spawn_cell(run_cell, cell, timeout_s)
        return CellOutcome(EvalRecord.load(record_file), seconds)
    except (OSError, AttributeError, PicklingError, TypeError, ValueError) as error:
        raise CellFailed(f"cell at {cell.root} failed: {error}") from error


def _spawn_cell(
    run_cell: Callable[[Cell], EvalRecord], cell: Cell, timeout_s: float
) -> float:
    """Wait for a spawned cell and kill it if the deadline expires."""
    # Isolate CUDA aborts and hangs so only the current cell fails.
    child = get_context("spawn").Process(target=_run_cell, args=(run_cell, cell))
    started = monotonic()
    try:
        child.start()
        child.join(max(0.0, timeout_s - (monotonic() - started)))
        if child.exitcode is None:
            raise CellFailed(f"time limit of {timeout_s:.0f} s reached; child killed")
        if child.exitcode != 0:
            raise CellFailed(
                f"child exited with code {child.exitcode}; see {cell.root / LOG_FILE}"
            )
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
    return monotonic() - started


def _run_cell(run_cell: Callable[[Cell], EvalRecord], cell: Cell) -> None:
    """Redirect cell output and write its record from the spawned process."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_IGN)
    Thread(target=_exit_with_worker, daemon=True).start()
    with (cell.root / LOG_FILE).open("ab", buffering=0) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    record = run_cell(cell)
    if not isinstance(record, EvalRecord):
        raise TypeError(f"run_cell returned {type(record).__name__}, not EvalRecord")
    record.save(cell.root / RESULT_DIR)


def _exit_with_worker() -> None:
    """Watch the parent process handle and exit when the worker dies."""
    worker_process = parent_process()
    assert worker_process is not None
    worker_process.join()
    os._exit(70)

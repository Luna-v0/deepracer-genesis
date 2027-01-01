"""Spawn and supervise the process that runs a training cell."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing import parent_process
from multiprocessing.process import BaseProcess
from os import _exit
from os import dup2
from pathlib import Path
from pickle import PicklingError
from signal import SIG_IGN
from signal import SIGINT
from signal import SIGTERM
from signal import signal
from threading import Thread
from time import monotonic

from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment.records import RECORD_NAME
from deepracer_genesis.experiment.records import EvalRecord

LOG_FILE = "child.log"
RESULT_DIR = "result"
STDOUT, STDERR = 1, 2  # file numbers that the operating system fixes
ORPHANED = 70  # exit code of a child whose worker died

Train = Callable[[Sequence[Cell]], list[EvalRecord]]


class CellFailed(RuntimeError):
    """The cell crashed, timed out, or left no usable record."""


@dataclass(frozen=True)
class CellOutcome:
    """Outcome of a finished training cell.

    Attributes:
        record: Evaluation record returned by the method's train function.
        seconds: The cell's share of the elapsed time, process startup included.
        log: File with everything that the training printed.
    """

    record: EvalRecord
    seconds: float
    log: Path


def run_in_child(
    train: Train, cells: Sequence[Cell], timeout_s: float
) -> list[CellOutcome]:
    """Train cells in one new process, so that a crash or a hang cannot stop the worker.

    Args:
        train: The method's train function. It must be defined at the top level of a
            module, so that the new process can import it.
        cells: The cells that train together, at least one. The output of all of them
            goes to the folder of the first.
        timeout_s: Seconds left for these cells; the child is killed after them.

    Returns:
        One outcome for each cell, in the same order.

    Raises:
        CellFailed: If the process fails to start or to finish, or misses a record.
    """
    started = monotonic()
    log = cells[0].root / LOG_FILE
    if timeout_s <= 0:
        raise CellFailed(f"no time left for {cells[0].root}")
    with _errors_fail_the_cells(cells):
        for cell in cells:
            _prepare_folder(cell)
        with _started_child(train, cells) as child:
            _wait_until(child, started + timeout_s)
            _check_exit(child, log, timeout_s)
        records = [EvalRecord.load(_record_file(cell)) for cell in cells]
    seconds = (monotonic() - started) / len(cells)
    return [CellOutcome(record, seconds, log) for record in records]


@contextmanager
def _errors_fail_the_cells(cells: Sequence[Cell]) -> Iterator[None]:
    """Turn errors of the disk, of pickling and of a broken record into CellFailed.

    Args:
        cells: The cells that are running; the first folder goes into the message.

    Raises:
        CellFailed: For each of these errors in the `with` block.
    """
    try:
        yield
    except (OSError, AttributeError, PicklingError, TypeError, ValueError) as error:
        raise CellFailed(f"cell at {cells[0].root} failed: {error}") from error


def _record_file(cell: Cell) -> Path:
    """Name the file in which the child leaves its evaluation record.

    Args:
        cell: The cell that the child runs.

    Returns:
        The path inside the cell's folder; the file may not exist yet.
    """
    return cell.root / RESULT_DIR / RECORD_NAME


def _prepare_folder(cell: Cell) -> None:
    """Create the cell's folder without a record from an earlier attempt.

    Args:
        cell: The cell that will run next.

    Raises:
        OSError: If the folder cannot be written.
    """
    cell.root.mkdir(parents=True, exist_ok=True)
    _record_file(cell).unlink(missing_ok=True)


@contextmanager
def _started_child(train: Train, cells: Sequence[Cell]) -> Iterator[BaseProcess]:
    """Start the cells' process and make sure that it is gone afterwards.

    Args:
        train: The method's train function, which the child calls.
        cells: The cells to run; they are copied into the child.

    Yields:
        The running process.
    """
    child = get_context("spawn").Process(target=_child_main, args=(train, cells))
    try:
        child.start()
        yield child
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def _wait_until(child: BaseProcess, deadline: float) -> None:
    """Wait until the child ends or the time is over, whichever comes first.

    Args:
        child: The running process.
        deadline: Moment on the `monotonic` clock, in seconds.
    """
    child.join(max(0.0, deadline - monotonic()))


def _check_exit(child: BaseProcess, log: Path, timeout_s: float) -> None:
    """Fail the cells if their process still runs or ended with an error.

    Args:
        child: The process, after waiting for it.
        log: File with its output; its last line goes into the message.
        timeout_s: Seconds that the child was allowed, for the message.

    Raises:
        CellFailed: If the child is still running or its exit code is not 0.
    """
    if child.exitcode is None:
        raise CellFailed(f"time limit of {timeout_s:.0f} s reached; child killed")
    if child.exitcode != 0:
        raise CellFailed(
            f"child exited with code {child.exitcode}: {_last_line(log)} (see {log})"
        )


def _last_line(log: Path) -> str:
    """Read the end of a log; after an error in Python it is the error itself.

    Args:
        log: The file; it is missing if the child died before it could write.

    Returns:
        The last line with text, or a remark that there is none.
    """
    if not log.exists():
        return "it wrote nothing"
    lines = log.read_text(errors="replace").strip().splitlines()
    return lines[-1] if lines else "it wrote nothing"


# Everything below runs inside the new process.


def _child_main(train: Train, cells: Sequence[Cell]) -> None:
    """Train the cells and leave their records for the worker; the child starts here.

    Args:
        train: The method's train function.
        cells: The cells to run together.

    Raises:
        ValueError: If the train function returned another number of records.
    """
    _leave_stopping_to_the_worker()
    _write_output_to(cells[0].root / LOG_FILE)
    for record, cell in zip(train(cells), cells, strict=True):
        _save(record, cell)


def _leave_stopping_to_the_worker() -> None:
    """Ignore stop signals, but end as soon as the worker is gone."""
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    Thread(target=_exit_with_worker, daemon=True).start()


def _write_output_to(log_file: Path) -> None:
    """Send everything that is printed, also by compiled libraries, to a file.

    Args:
        log_file: The file; new output is added at its end.
    """
    with log_file.open("ab", buffering=0) as log:
        dup2(log.fileno(), STDOUT)
        dup2(log.fileno(), STDERR)


def _save(record: EvalRecord, cell: Cell) -> None:
    """Write the evaluation record that the worker will read.

    Args:
        record: What the method's function returned.
        cell: The cell that it belongs to.

    Raises:
        TypeError: If the method returned something else than a record.
    """
    if not isinstance(record, EvalRecord):
        raise TypeError(f"train returned {type(record).__name__}, not EvalRecord")
    record.save(cell.root / RESULT_DIR)


def _exit_with_worker() -> None:
    """Wait for the worker to die, then end this process at once."""
    worker_process = parent_process()
    assert worker_process is not None
    worker_process.join()
    _exit(ORPHANED)

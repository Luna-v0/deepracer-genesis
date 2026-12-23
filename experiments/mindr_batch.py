"""Run a list of ``MindrRun`` side by side, each in a fresh process with its own log."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from multiprocessing import get_context
from os import nice

from experiments.mindr_train import MindrRun
from experiments.mindr_train import train_and_test


def run_logged(run: MindrRun) -> str:
    """Runs one entry with its output in ``<out>/<name>.log``.

    Args:
        run: The run's settings.

    Returns:
        The run's name.
    """
    nice(10)
    run.out.mkdir(parents=True, exist_ok=True)
    log_file = run.out / f"{run.name}.log"
    with log_file.open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        train_and_test(run)
    return run.name


def run_batch(runs: Sequence[MindrRun], parallel: int) -> None:
    """Runs every entry, in order, and prints one line as each one ends.

    Args:
        runs: The runs, most important first.
        parallel: How many runs share the machine at once.

    Raises:
        Exception: The first failed run's own error, after the others have ended.
    """
    # A new process per run: Genesis keeps global state that one process cannot reset.
    with ProcessPoolExecutor(parallel, get_context("spawn"), max_tasks_per_child=1) as pool:
        for name in pool.map(run_logged, runs):
            print(f"finished {name}", flush=True)
    print("ALL END", flush=True)

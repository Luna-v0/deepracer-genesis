"""Run one cell in a child process, so a crash or a hang cannot take the worker down.

A CUDA out-of-memory error can abort the process; the worker only sees its exit code.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from deepracer_genesis.campaign.files import load_campaign
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment.records import RECORD_NAME
from deepracer_genesis.experiment.records import EvalRecord

CELL_FILE = "cell.json"
RESULT_DIR = "result"
LOG_FILE = "child.log"


class CellFailed(RuntimeError):
    """The cell's child crashed, hung or wrote no usable record."""


@dataclass(frozen=True)
class CellOutcome:
    """What the worker keeps of a finished cell.

    Attributes:
        record: The EvalRecord returned by the pipeline's `run_cell`.
        seconds: Wall-clock seconds of the child process.
    """

    record: EvalRecord
    seconds: float


def run_in_child(campaign_file: Path, cell: Cell, timeout_s: float) -> CellOutcome:
    """Run `cell` in a fresh Python process and wait at most `timeout_s` seconds.

    Raises:
        CellFailed: If the child exits non-zero, is killed at the time limit, or
            leaves no record.
    """
    cell.root.mkdir(parents=True, exist_ok=True)
    cell_file = cell.root / CELL_FILE
    cell_file.write_text(cell.to_json())
    command = [
        sys.executable,
        "-m",
        "deepracer_genesis.campaign.child",
        str(campaign_file),
        str(cell_file),
    ]
    started = time.monotonic()
    with open(cell.root / LOG_FILE, "ab") as log:
        # Own process group: the time limit kills the child and anything it started.
        child = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = child.wait(timeout=max(timeout_s, 0.0))
        except subprocess.TimeoutExpired:
            raise CellFailed(
                f"time limit of {timeout_s:.0f} s reached; child killed"
            ) from None
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    seconds = time.monotonic() - started
    if code != 0:
        raise CellFailed(f"child exited with code {code}; see {cell.root / LOG_FILE}")
    record_file = cell.root / RESULT_DIR / RECORD_NAME
    if not record_file.is_file():
        raise CellFailed(f"child exited cleanly but wrote no {record_file}")
    return CellOutcome(EvalRecord.load(record_file), seconds)


def _die_with_parent(parent: int, poll_s: float = 1.0) -> None:
    """Exit as soon as the worker that started this process is gone."""
    while os.getppid() == parent:
        time.sleep(poll_s)
    os._exit(70)


def main(argv: list[str] | None = None) -> int:
    """Child entry point: run one cell and save the record it returns."""
    parser = argparse.ArgumentParser(prog="python -m deepracer_genesis.campaign.child")
    parser.add_argument("campaign_file", type=Path)
    parser.add_argument("cell_file", type=Path)
    args = parser.parse_args(argv)
    threading.Thread(target=_die_with_parent, args=(os.getppid(),), daemon=True).start()
    campaign = load_campaign(args.campaign_file)
    cell = Cell.from_json(args.cell_file.read_text())
    record = campaign.pipelines[cell.pipeline].run_cell(cell)
    if not isinstance(record, EvalRecord):
        raise TypeError(f"run_cell returned {type(record).__name__}, not EvalRecord")
    record.save(cell.root / RESULT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())

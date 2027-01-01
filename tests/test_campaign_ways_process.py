"""A step of a training runs in its own program, and never outlives the one that started it."""

from __future__ import annotations

from multiprocessing import get_context
from os import getpid
from pathlib import Path
from time import monotonic
from time import sleep

import pytest

from experiments.campaign_ways.new_process import in_new_process


def write_number_and_wait(file: Path) -> None:
    file.write_text(str(getpid()))
    sleep(60)


def fail() -> None:
    raise ValueError("this error is wanted")


def wait_until(happened) -> bool:
    end = monotonic() + 30
    while not happened() and monotonic() < end:
        sleep(0.1)
    return happened()


def is_running(pid: str) -> bool:
    status = Path(f"/proc/{pid}/status")
    return status.exists() and "zombie" not in status.read_text()


def test_an_error_reaches_the_caller():
    with pytest.raises(RuntimeError, match="fail ended with exit code 1"):
        in_new_process(fail)


def test_the_step_ends_with_the_killed_program(tmp_path):
    file = tmp_path / "pid"
    starter = get_context("spawn").Process(target=in_new_process, args=(write_number_and_wait, file))
    starter.start()
    assert wait_until(lambda: file.exists() and file.read_text())
    starter.kill()
    assert wait_until(lambda: not is_running(file.read_text()))

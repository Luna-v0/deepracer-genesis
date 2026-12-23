"""Run a campaign script with real spawned cells on a local SQLite test database."""

from __future__ import annotations

import os
from pathlib import Path
from signal import SIGINT
from signal import SIGTERM
from socket import gethostname
from subprocess import STDOUT
from subprocess import Popen
from subprocess import run
from sys import executable
from time import monotonic
from time import sleep

import pytest
from optuna import load_study
from optuna.trial import TrialState
from psutil import STATUS_ZOMBIE
from psutil import NoSuchProcess
from psutil import Process

FIXTURE = Path(__file__).parent / "campaign_fixtures" / "fake_campaign.py"
STUDY_NAME = "fake.search.sleepy.r0"


def _campaign_script(folder: Path, *, cap: int = 1) -> Path:
    script = folder / "campaign.py"
    source = FIXTURE.read_text().split('\nif __name__ == "__main__":')[0]
    script.write_text(
        source
        + f"""

if __name__ == "__main__":
    from dataclasses import replace
    from contextlib import nullcontext
    from unittest.mock import patch

    from deepracer_genesis.campaign.storage import open_storage
    from deepracer_genesis.campaign.version import CodeVersion
    from deepracer_genesis.campaign.worker import run_worker

    CAMPAIGN = replace(CAMPAIGN, rounds=(0,), trials_per_study={cap})
    storage = open_storage("sqlite:///campaign.sqlite", CAMPAIGN, allow_sqlite=True)
    with (
        patch("deepracer_genesis.campaign.worker.startup_storage",
              return_value=nullcontext(storage)),
        patch("deepracer_genesis.campaign.worker.capture_code_version",
              return_value=CodeVersion("g1", False, "s1", False, "h1")),
    ):
        run_worker(CAMPAIGN, config_file=Path(__file__))
"""
    )
    return script


def _trials(folder: Path):
    return load_study(
        study_name=STUDY_NAME, storage=f"sqlite:///{folder / 'campaign.sqlite'}"
    ).trials


def test_run_worker_as_a_real_script(tmp_path):
    script = _campaign_script(tmp_path)
    result = run(
        [executable, str(script)],
        cwd=tmp_path,
        timeout=60,
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "FAKE_CELL_MODE": "ok"},
    )
    assert result.returncode == 0, result.stderr
    (trial,) = _trials(tmp_path)
    assert trial.state == TrialState.COMPLETE and trial.value == 0.5
    assert trial.user_attrs["worker"].startswith(f"{gethostname()}-")
    assert len(trial.user_attrs["cells"]) == 2
    for cell in trial.user_attrs["cells"]:
        root = tmp_path / cell["run_dir"]
        assert "running cell pid=" in (root / "child.log").read_text()
        assert (root / "result" / "eval_record.json").is_file()


def _wait_for_cell(folder: Path, worker: Popen) -> int:
    runs = folder / "runs/campaigns/fake" / f"{gethostname()}-{worker.pid}"
    cell_log = runs / STUDY_NAME / "trial0/cell0/child.log"
    deadline = monotonic() + 45
    while monotonic() < deadline and worker.poll() is None:
        if cell_log.exists() and "running cell pid=" in (
            content := cell_log.read_text()
        ):
            return int(content.split("running cell pid=")[1].splitlines()[0])
        sleep(0.05)
    pytest.fail("worker did not start the first cell")


@pytest.mark.skipif(
    os.name != "posix", reason="sends a signal to a POSIX process group"
)
@pytest.mark.parametrize("signum", [SIGINT, SIGTERM])
def test_stop_signal_finishes_the_current_trial(tmp_path, signum):
    script = _campaign_script(tmp_path, cap=2)
    env = {**os.environ, "FAKE_CELL_MODE": "ok", "FAKE_CELL_SECONDS": "1"}
    with (
        (tmp_path / "worker.log").open("w") as log,
        Popen(
            [executable, str(script)],
            env=env,
            cwd=tmp_path,
            stdout=log,
            stderr=STDOUT,
            start_new_session=True,
        ) as worker,
    ):
        try:
            _wait_for_cell(tmp_path, worker)
            os.killpg(
                worker.pid, signum
            )  # Like Ctrl-C in a terminal shared with its child.
            assert worker.wait(timeout=45) == 0
        finally:
            if worker.poll() is None:
                worker.kill()
    (trial,) = _trials(tmp_path)
    assert trial.state == TrialState.COMPLETE
    assert len(trial.user_attrs["cells"]) == 2


def test_cell_exits_when_its_worker_is_killed(tmp_path):
    script = _campaign_script(tmp_path)
    env = {**os.environ, "FAKE_CELL_MODE": "hang"}
    with (
        (tmp_path / "worker.log").open("w") as log,
        Popen(
            [executable, str(script)],
            env=env,
            cwd=tmp_path,
            stdout=log,
            stderr=STDOUT,
        ) as worker,
    ):
        try:
            child = Process(_wait_for_cell(tmp_path, worker))
            worker.kill()
            worker.wait(timeout=10)
            _assert_exits(child)
        finally:
            if worker.poll() is None:
                worker.kill()


def _assert_exits(child: Process) -> None:
    """Wait for exit even when the orphan has not been reaped yet."""
    deadline = monotonic() + 5
    while monotonic() < deadline:
        try:
            if child.status() == STATUS_ZOMBIE:
                return
        except NoSuchProcess:
            return
        sleep(0.05)
    pytest.fail(f"cell {child.pid} survived the death of its worker")

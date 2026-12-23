"""End-to-end rehearsal: three campaign script workers on a real Postgres in Docker.

One worker is killed with SIGKILL mid-trial; the other two must finish the campaign.
"""

import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from socket import gethostname

import optuna
import pytest
from campaign_fixtures.fake_campaign import CAMPAIGN
from optuna.trial import TrialState

from deepracer_genesis.campaign.report import show_status
from deepracer_genesis.campaign.storage import startup_storage

CAMPAIGN_FILE = Path(__file__).parent / "campaign_fixtures" / "fake_campaign.py"
IMAGE = "postgres:16"

pytestmark = pytest.mark.docker


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(["docker", "info"], check=False, capture_output=True).returncode
        == 0
    )


@pytest.fixture(scope="module")
def postgres():
    """A throwaway Postgres on a random localhost port; yields (url, password)."""
    if not _docker_ready():
        pytest.skip("Docker is not installed or its daemon is not reachable")
    password = secrets.token_urlsafe(16)
    name = f"campaign-test-{secrets.token_hex(4)}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "-e",
            "POSTGRES_USER=hpo",
            "-e",
            "POSTGRES_DB=hpo",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "-p",
            "127.0.0.1::5432",
            IMAGE,
        ],
        check=True,
        capture_output=True,
    )
    try:
        port = (
            subprocess.run(
                ["docker", "port", name, "5432/tcp"],
                check=True,
                capture_output=True,
                text=True,
            )
            .stdout.split(":")[-1]
            .strip()
        )
        url = f"postgresql+psycopg://hpo@127.0.0.1:{port}/hpo"
        deadline = time.monotonic() + 60
        while (
            subprocess.run(
                ["docker", "exec", name, "pg_isready", "-U", "hpo", "-h", "127.0.0.1"],
                check=False,
                capture_output=True,
            ).returncode
            != 0
        ):
            if time.monotonic() > deadline:
                pytest.fail("Postgres did not start within 60 s")
            time.sleep(0.5)
        yield url, password
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)


def _start_worker(stack, tmp_path, env, label):
    log = stack.enter_context((tmp_path / f"{label}.log").open("w"))
    worker = subprocess.Popen(
        [sys.executable, str(CAMPAIGN_FILE.resolve())],
        cwd=tmp_path,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    stack.callback(_reap, worker)
    return worker


def _reap(worker):
    if worker.poll() is None:
        worker.kill()
    worker.wait()


def _wait_for(predicate, timeout_s, description):
    deadline = time.monotonic() + timeout_s
    while not (result := predicate()):
        if time.monotonic() > deadline:
            pytest.fail(f"timed out waiting for {description}")
        time.sleep(0.2)
    return result


def _running_trial(storage, worker_name):
    for study_name in optuna.get_all_study_names(storage):
        study = optuna.load_study(study_name=study_name, storage=storage)
        for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            if trial.user_attrs.get("worker") == worker_name:
                return study_name, trial.number
    return None


def test_three_workers_one_killed_against_real_postgres(
    postgres, tmp_path, monkeypatch, capsys
):
    url, password = postgres
    monkeypatch.setenv("HPO_STORAGE_URL", url)
    monkeypatch.setenv("PGPASSWORD", password)
    env = {**os.environ, "FAKE_CELL_SECONDS": "1.5", "CUDA_VISIBLE_DEVICES": "-1"}
    with startup_storage(CAMPAIGN) as storage:
        assert not optuna.get_all_study_names(storage)

    with ExitStack() as stack:
        doomed = _start_worker(
            stack, tmp_path, {**env, "FAKE_CELL_MODE": "hang"}, "doomed"
        )
        doomed_name = f"{gethostname()}-{doomed.pid}"
        killed = _wait_for(
            lambda: _running_trial(storage, doomed_name), 120, "doomed's first trial"
        )
        study_name, trial_number = killed
        root = tmp_path / CAMPAIGN.runs_root / CAMPAIGN.name / doomed_name
        log = root / study_name / f"trial{trial_number}/cell0/child.log"
        _wait_for(
            lambda: log.exists() and "running cell pid=" in log.read_text(),
            60,
            "doomed's cell",
        )
        doomed.send_signal(signal.SIGKILL)
        doomed.wait(timeout=10)
        workers = {
            label: _start_worker(stack, tmp_path, env, label) for label in ("w1", "w2")
        }
        for label, worker in workers.items():
            assert worker.wait(timeout=600) == 0, (
                tmp_path / f"{label}.log"
            ).read_text()

    show_status(CAMPAIGN)
    assert "fake-gpu" in capsys.readouterr().out
    live_workers = {f"{gethostname()}-{worker.pid}" for worker in workers.values()}
    _check_results(storage, live_workers)
    _check_retry(storage, killed, live_workers)


def _check_results(storage, live_workers):
    run_dirs = []
    names = optuna.get_all_study_names(storage)
    assert set(names) == {"fake.search.sleepy.r0", "fake.search.sleepy.r1"}
    for study_name in names:
        trials = optuna.load_study(study_name=study_name, storage=storage).get_trials()
        finished = [
            trial
            for trial in trials
            if trial.state in (TrialState.COMPLETE, TrialState.PRUNED)
        ]
        assert len(finished) == CAMPAIGN.trials_per_study, study_name
        assert not [
            trial
            for trial in trials
            if trial.state in (TrialState.RUNNING, TrialState.WAITING)
        ]
        params = [tuple(sorted(trial.params.items())) for trial in finished]
        assert len(set(params)) == len(params), study_name
        assert {trial.user_attrs["worker"] for trial in finished} <= live_workers
        for trial in finished:
            if trial.state == TrialState.COMPLETE:
                assert trial.value is not None and len(trial.user_attrs["cells"]) == 2
            run_dirs.extend(cell["run_dir"] for cell in trial.user_attrs["cells"])
    assert len(set(run_dirs)) == len(run_dirs)


def _check_retry(storage, killed, live_workers):
    study = optuna.load_study(study_name=killed[0], storage=storage)
    dead = study.trials[killed[1]]
    assert dead.state == TrialState.FAIL
    retries = [
        trial
        for trial in study.trials
        if trial.system_attrs.get("failed_trial") == dead.number
    ]
    assert len(retries) == 1
    assert retries[0].state in (TrialState.COMPLETE, TrialState.PRUNED)
    assert retries[0].params == dead.params
    assert retries[0].user_attrs["worker"] in live_workers

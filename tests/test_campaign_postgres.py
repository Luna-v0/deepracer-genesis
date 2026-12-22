"""End-to-end rehearsal: three `dr-hpo work` processes on a real Postgres in Docker.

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

import optuna
import pytest
from optuna.trial import TrialState

from deepracer_genesis.campaign.files import load_campaign
from deepracer_genesis.campaign.storage import open_storage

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
    name = f"dr-hpo-test-{secrets.token_hex(4)}"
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


def _dr_hpo(env, *args, **popen):
    command = [sys.executable, "-m", "deepracer_genesis.campaign.cli", *args]
    return subprocess.Popen(command, env=env, **popen)


def _wait_for(predicate, timeout_s, what):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail(f"timed out waiting for {what}")
        time.sleep(0.2)


def test_three_workers_one_killed_against_real_postgres(postgres, tmp_path):
    url, password = postgres
    env = {
        **os.environ,
        "HPO_STORAGE_URL": url,
        "PGPASSWORD": password,
        "FAKE_CELL_SECONDS": "1.5",
        "FAKE_TRIALS": "4",
        "CUDA_VISIBLE_DEVICES": "",
    }
    campaign = load_campaign(CAMPAIGN_FILE)
    # This worktree is not committed while the tests run, hence --allow-dirty.
    created = subprocess.run(
        [
            sys.executable,
            "-m",
            "deepracer_genesis.campaign.cli",
            "create",
            str(CAMPAIGN_FILE),
            "--allow-dirty",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert created.returncode == 0, created.stderr
    os.environ["PGPASSWORD"] = password  # for this process's own reads below
    storage = open_storage(url, heartbeat_interval_s=1, grace_period_s=4)
    names = [n for n in optuna.get_all_study_names(storage)]

    def running_trial_of(worker):
        for name in names:
            for t in optuna.load_study(study_name=name, storage=storage).get_trials(
                deepcopy=False, states=(TrialState.RUNNING,)
            ):
                if t.user_attrs.get("worker") == worker:
                    return name, t.number
        return None

    with ExitStack() as stack:
        logs = {
            w: stack.enter_context(open(tmp_path / f"{w}.log", "w"))
            for w in ("doomed", "w1", "w2")
        }
        workers = {
            w: _dr_hpo(
                env,
                "work",
                str(CAMPAIGN_FILE),
                "--worker",
                w,
                "--runs-root",
                str(tmp_path / "runs"),
                stdout=logs[w],
                stderr=subprocess.STDOUT,
            )
            for w in logs
        }
        _wait_for(
            lambda: running_trial_of("doomed") is not None, 120, "doomed's first trial"
        )
        time.sleep(1.0)  # well inside its first cell
        killed = running_trial_of("doomed")
        workers["doomed"].send_signal(signal.SIGKILL)
        workers["doomed"].wait()
        for w in ("w1", "w2"):
            code = workers[w].wait(timeout=600)
            assert code == 0, (tmp_path / f"{w}.log").read_text()

    status = subprocess.run(
        [
            sys.executable,
            "-m",
            "deepracer_genesis.campaign.cli",
            "status",
            str(CAMPAIGN_FILE),
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    print(status.stdout)
    assert status.returncode == 0 and "fake-gpu" in status.stdout

    run_dirs = []
    for name in names:
        trials = optuna.load_study(study_name=name, storage=storage).get_trials()
        finished = [
            t for t in trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)
        ]
        # global cap respected, nothing left running or queued
        assert len(finished) == campaign.trials_per_study, name
        assert not [
            t for t in trials if t.state in (TrialState.RUNNING, TrialState.WAITING)
        ]
        # no duplicate trials: distinct parameters, each finished by a live worker
        params = [tuple(sorted(t.params.items())) for t in finished]
        assert len(set(params)) == len(params), name
        assert {t.user_attrs["worker"] for t in finished} <= {"w1", "w2"}
        # results complete: a value and one scored cell per inner fold
        for t in finished:
            if t.state == TrialState.COMPLETE:
                assert t.value is not None and len(t.user_attrs["cells"]) == 2
            run_dirs += [c["run_dir"] for c in t.user_attrs["cells"]]
    assert len(set(run_dirs)) == len(run_dirs)

    # the killed worker's trial failed once and was retried once, with its parameters
    study = optuna.load_study(study_name=killed[0], storage=storage)
    dead = study.trials[killed[1]]
    assert dead.state == TrialState.FAIL
    retries = [
        t for t in study.trials if t.system_attrs.get("failed_trial") == dead.number
    ]
    assert len(retries) == 1
    assert retries[0].state in (TrialState.COMPLETE, TrialState.PRUNED)
    assert retries[0].params == dead.params
    assert retries[0].user_attrs["worker"] in {"w1", "w2"}

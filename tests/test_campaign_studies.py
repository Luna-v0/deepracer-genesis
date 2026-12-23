"""Storage, studies, the trial objective and the worker loop, on SQLite."""

import logging
import time
from contextlib import nullcontext
from dataclasses import replace
from threading import Event

import optuna
import pytest
from campaign_fixtures.fake_campaign import CAMPAIGN
from optuna.storages import RDBStorage
from optuna.trial import TrialState

from deepracer_genesis.campaign import studies
from deepracer_genesis.campaign import trial as trial_module
from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.child import CellOutcome
from deepracer_genesis.campaign.report import read_status
from deepracer_genesis.campaign.storage import StorageConfigError
from deepracer_genesis.campaign.storage import check_url
from deepracer_genesis.campaign.storage import masked
from deepracer_genesis.campaign.storage import open_storage
from deepracer_genesis.campaign.trial import TrialRunner
from deepracer_genesis.campaign.version import CodeVersion
from deepracer_genesis.campaign.worker import work
from deepracer_genesis.experiment.records import EvalRecord

optuna.logging.set_verbosity(optuna.logging.WARNING)

CODE = CodeVersion("g1", False, "s1", False, "h1")


@pytest.fixture
def campaign(tmp_path):
    return replace(CAMPAIGN, runs_root=tmp_path / "runs", allow_dirty=False)


@pytest.fixture
def storage(tmp_path, campaign):
    return open_storage(
        f"sqlite:///{tmp_path / 'db.sqlite'}",
        campaign,
        allow_sqlite=True,
    )


def _record(cell, speed, rule="first_per_env"):
    metrics = {"mean_speed_mps": speed, "halt_rate": 0.0, "episode_rule": rule}
    return EvalRecord(
        holdout={t: dict(metrics) for t in cell.score_tracks},
        provenance={"gpu": {"name": "fake-gpu"}},
    )


@pytest.fixture
def fake_child(monkeypatch):
    """Replace the child process: score hp x, or what `plan` says per call."""
    calls = []

    def run(run_cell, cell, timeout_s):
        calls.append(cell)
        return CellOutcome(_record(cell, float(cell.hp["x"])), seconds=36.0)

    monkeypatch.setattr(trial_module, "run_in_child", run)
    return calls


# --- storage ----------------------------------------------------------------


def test_url_rules(monkeypatch):
    monkeypatch.delenv("PGSSLMODE", raising=False)
    with pytest.raises(StorageConfigError, match="SQLite"):
        check_url("sqlite:///x.db")
    assert check_url("sqlite:///x.db", allow_sqlite=True)
    with pytest.raises(StorageConfigError, match="psycopg"):
        check_url("postgresql://hpo@localhost/hpo")
    assert check_url("postgresql+psycopg://hpo@localhost:5432/hpo")
    with pytest.raises(StorageConfigError, match="sslmode"):
        check_url("postgresql+psycopg://hpo@db.example.org/hpo")
    assert check_url("postgresql+psycopg://hpo@db.example.org/hpo?sslmode=require")
    monkeypatch.setenv("PGSSLMODE", "verify-full")
    assert check_url("postgresql+psycopg://hpo@db.example.org/hpo")


def test_masked_url_hides_the_password():
    text = masked("postgresql+psycopg://hpo:s3cret@db.example.org/hpo")
    assert "s3cret" not in text and "hpo" in text


def test_a_failed_heartbeat_is_logged_and_the_next_one_is_sent(
    storage, monkeypatch, caplog
):
    study = optuna.create_study(storage=storage)
    trial_id = study.ask()._trial_id
    real, failures = RDBStorage.record_heartbeat, iter([True])

    def flaky(self, tid):
        if next(failures, False):
            raise optuna.exceptions.StorageInternalError("connection lost")
        real(self, tid)

    monkeypatch.setattr(RDBStorage, "record_heartbeat", flaky)
    with caplog.at_level(logging.WARNING):
        storage.record_heartbeat(trial_id)  # fails, must not raise
    assert "heartbeat of trial" in caplog.text
    storage.record_heartbeat(trial_id)  # the next beat goes through
    assert storage._get_stale_trial_ids(study._study_id) == []


# --- studies ----------------------------------------------------------------


def test_create_is_idempotent_and_queues_the_baseline_once(campaign, storage):
    names = studies.create_studies(campaign, storage, CODE)
    assert names == ["fake.search.sleepy.r0", "fake.search.sleepy.r1"]
    studies.create_studies(campaign, storage, CODE)
    for name in names:
        study = optuna.load_study(study_name=name, storage=storage)
        assert study.user_attrs["code"] == CODE.to_dict()
        waiting = study.get_trials(states=(TrialState.WAITING,))
        assert [t.system_attrs["fixed_params"] for t in waiting] == [{"x": 0.5}]


def test_create_refuses_dirty_code_and_other_code(campaign, storage):
    with pytest.raises(studies.CampaignRefused, match="dirty"):
        studies.create_studies(campaign, storage, replace(CODE, genesis_dirty=True))
    studies.create_studies(campaign, storage, CODE)
    with pytest.raises(studies.CampaignRefused, match="other code"):
        studies.create_studies(campaign, storage, replace(CODE, config_repo_sha="s2"))


def test_worker_check_lists_every_reason(campaign, storage):
    with pytest.raises(studies.CampaignRefused, match="missing study"):
        studies.check_worker(campaign, storage, CODE)
    studies.create_studies(campaign, storage, CODE)
    studies.check_worker(campaign, storage, CODE)
    with pytest.raises(studies.CampaignRefused) as refused:
        studies.check_worker(
            campaign,
            storage,
            replace(CODE, campaign_sha256="h2", config_repo_dirty=True),
        )
    message = str(refused.value)
    assert message.count("campaign file hash differs") == 2 and "dirty" in message


def test_allow_dirty_is_recorded_and_lets_dirty_workers_join(campaign, storage):
    dirty = replace(CODE, genesis_dirty=True)
    studies.create_studies(replace(campaign, allow_dirty=True), storage, dirty)
    studies.check_worker(campaign, storage, dirty)


def test_pause_and_resume_reach_every_study(campaign, storage, monkeypatch):
    monkeypatch.setattr(
        studies, "startup_storage", lambda campaign: nullcontext(storage)
    )
    studies.create_studies(campaign, storage, CODE)
    studies.pause(campaign)
    assert all(load.paused for load in studies.study_loads(campaign, storage))
    studies.resume(campaign)
    assert not any(load.paused for load in studies.study_loads(campaign, storage))


def test_startup_finishes_an_interrupted_study_only_with_the_pinned_code(
    campaign, storage
):
    study = optuna.create_study(study_name="fake.search.sleepy.r0", storage=storage)
    study.set_user_attr("initializing", True)
    study.set_user_attr("code", CODE.to_dict())
    study.enqueue_trial({"x": 0.5})
    with pytest.raises(studies.CampaignRefused, match="initialization is incomplete"):
        studies.check_worker(campaign, storage, CODE)
    with pytest.raises(studies.CampaignRefused, match="other code"):
        studies.create_studies(campaign, storage, replace(CODE, campaign_sha256="h2"))
    studies.create_studies(campaign, storage, CODE)
    studies.check_worker(campaign, storage, CODE)
    (baseline,) = study.get_trials(states=(TrialState.WAITING,))
    assert baseline.system_attrs["fixed_params"] == {"x": 0.5}


def test_study_loads_reap_a_dead_trial_in_any_study_and_queue_it_once(
    campaign, storage
):
    studies.create_studies(campaign, storage, CODE)
    study = optuna.load_study(study_name="fake.search.sleepy.r1", storage=storage)
    dead = study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
    storage.record_heartbeat(dead._trial_id)
    time.sleep(campaign.grace_period_s + 1)
    studies.study_loads(campaign, storage)
    assert study.trials[dead.number].state == TrialState.FAIL
    retries = [
        t
        for t in study.get_trials(states=(TrialState.WAITING,))
        if t.system_attrs.get("failed_trial") == dead.number
    ]
    assert len(retries) == 1 and retries[0].params == dead.params


# --- one trial --------------------------------------------------------------


def _runner(campaign, tmp_path):
    return TrialRunner(campaign, tmp_path / "runs", "test-worker")


def test_trial_runs_its_cells_in_fold_order_and_stores_them(
    campaign, storage, tmp_path, fake_child
):
    studies.create_studies(campaign, storage, CODE)
    study = studies.open_study(campaign, "fake.search.sleepy.r0", storage)
    study.optimize(_runner(campaign, tmp_path), n_trials=1)
    (trial,) = study.trials
    assert trial.value == pytest.approx(0.5)  # the baseline came first
    plan = campaign.plan
    assert [c.score_tracks for c in fake_child] == [plan.folds[1], plan.folds[2]]
    assert sorted(trial.intermediate_values) == [0, 1]
    cells = trial.user_attrs["cells"]
    assert [c["gpu"] for c in cells] == ["fake-gpu", "fake-gpu"]
    assert all(c["seconds"] == 36.0 for c in cells)
    hidden = set(plan.test_fold(0))
    assert not any(hidden & set(c["train_tracks"] + c["score_tracks"]) for c in cells)


def test_a_bad_trial_is_pruned_after_its_first_cell(
    campaign, storage, tmp_path, fake_child
):
    campaign = replace(campaign, pruner_startup_trials=1)
    studies.create_studies(campaign, storage, CODE)
    study = studies.open_study(campaign, "fake.search.sleepy.r0", storage)
    runner = _runner(campaign, tmp_path)
    study.optimize(runner, n_trials=1)  # baseline, x = 0.5
    study.enqueue_trial({"x": 0.01})
    study.optimize(runner, n_trials=1)
    assert study.trials[1].state == TrialState.PRUNED
    assert len(fake_child) == 3


def test_a_record_that_counts_restarts_fails_the_trial(
    campaign, storage, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        trial_module,
        "run_in_child",
        lambda run_cell, cell, timeout_s: CellOutcome(
            _record(cell, 1.0, rule="all_finished"), 1.0
        ),
    )
    studies.create_studies(campaign, storage, CODE)
    study = studies.open_study(campaign, "fake.search.sleepy.r0", storage)
    runner = _runner(campaign, tmp_path)
    study.optimize(runner, n_trials=1, catch=(CellFailed,))
    assert study.trials[0].state == TrialState.FAIL
    assert runner.last_failed and "first_per_env" in study.trials[0].user_attrs["error"]


def test_a_trial_over_the_cap_gives_way(campaign, storage, tmp_path, fake_child):
    campaign = replace(campaign, trials_per_study=1)
    studies.create_studies(campaign, storage, CODE)
    study = studies.open_study(campaign, "fake.search.sleepy.r0", storage)
    study.ask()  # another worker holds the only slot
    runner = _runner(campaign, tmp_path)
    study.optimize(runner, n_trials=1, catch=(trial_module.Withdrawn,))
    assert study.trials[-1].user_attrs[studies.WITHDRAWN] is True
    assert not runner.last_failed and fake_child == []


def test_a_retried_trial_overwrites_the_dead_attempts_cells(
    campaign, storage, tmp_path, fake_child
):
    studies.create_studies(campaign, storage, CODE)
    study = studies.open_study(campaign, "fake.search.sleepy.r0", storage)
    study.get_trials()  # baseline waiting; give it stale cells as a retry would have
    waiting = study.get_trials(states=(TrialState.WAITING,))[0]
    storage.set_trial_user_attr(
        waiting._trial_id, "cells", [{"seconds": 1, "stale": 1}]
    )
    study.optimize(_runner(campaign, tmp_path), n_trials=1)
    assert all("stale" not in c for c in study.trials[0].user_attrs["cells"])


# --- the worker loop --------------------------------------------------------


def test_worker_fills_every_study_to_its_cap_then_stops(
    campaign, storage, tmp_path, fake_child
):
    studies.create_studies(campaign, storage, CODE)
    assert work(campaign, storage) == 0
    for load in studies.study_loads(campaign, storage):
        assert load.live == campaign.trials_per_study and load.running == 0
    status = read_status(campaign, storage)
    rows, gpus = status.studies, status.gpus
    assert [row.counts["complete"] for row in rows] == [4, 4]
    assert gpus[0].gpu == "fake-gpu" and gpus[0].cells == 16
    assert gpus[0].hours == pytest.approx(16 * 36 / 3600)


def test_worker_stops_after_failures_in_a_row(campaign, storage, tmp_path, monkeypatch):
    def crash(run_cell, cell, timeout_s):
        raise CellFailed("child exited with code -6")

    monkeypatch.setattr(trial_module, "run_in_child", crash)
    studies.create_studies(campaign, storage, CODE)
    assert work(campaign, storage) == 3
    failed = sum(row.counts["fail"] for row in read_status(campaign, storage).studies)
    assert failed == campaign.max_failures_in_a_row


def test_worker_honours_a_stop_and_a_pause(campaign, storage, tmp_path, fake_child):
    studies.create_studies(campaign, storage, CODE)
    stop = Event()
    stop.set()
    assert work(campaign, storage, stop) == 0
    studies.set_paused(campaign, storage, True)
    assert work(campaign, storage) == 0
    assert fake_child == []

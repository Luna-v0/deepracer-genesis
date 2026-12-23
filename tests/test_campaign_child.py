"""One child process per cell: a crash or a hang fails the cell, never the worker."""

import time

import pytest
from campaign_fixtures.fake_campaign import run_cell

from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.child import run_in_child
from deepracer_genesis.campaign.plan import Cell


def _cell(root):
    return Cell("sleepy", {"x": 0.25}, 0, 10, ("a", "b"), ("c", "d"), root)


def test_child_returns_the_record_of_run_cell(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CELL_MODE", "ok")
    outcome = run_in_child(run_cell, _cell(tmp_path / "cell0"), timeout_s=60)
    assert set(outcome.record.holdout) == {"c", "d"}
    assert outcome.record.holdout["c"]["mean_speed_mps"] == 0.25
    assert outcome.record.extra["train_tracks"] == ["a", "b"]
    assert outcome.seconds > 0
    assert "running cell pid=" in (tmp_path / "cell0" / "child.log").read_text()


def test_an_aborting_child_fails_the_cell_and_the_parent_survives(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_CELL_MODE", "abort")
    with pytest.raises(CellFailed, match="exited with code -6"):
        run_in_child(run_cell, _cell(tmp_path / "cell0"), timeout_s=60)


def test_an_exception_in_run_cell_is_logged_and_fails_the_cell(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CELL_MODE", "raise")
    with pytest.raises(CellFailed, match="exited with code 1"):
        run_in_child(run_cell, _cell(tmp_path / "cell0"), timeout_s=60)
    assert "deliberate failure" in (tmp_path / "cell0" / "child.log").read_text()


def test_a_hanging_child_is_killed_at_the_time_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CELL_MODE", "hang")
    started = time.monotonic()
    with pytest.raises(CellFailed, match="time limit"):
        run_in_child(run_cell, _cell(tmp_path / "cell0"), timeout_s=8)
    assert time.monotonic() - started < 20

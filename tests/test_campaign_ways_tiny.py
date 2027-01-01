"""All ways train, stop, check and score a few cars on the processor, as the campaign calls them."""

from __future__ import annotations

from json import loads
from pathlib import Path

import pytest

from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.scoring import drive_score
from experiments.campaign_ways import check_card
from experiments.campaign_ways import copying
from experiments.campaign_ways import question_1
from experiments.campaign_ways.check_card import Check
from experiments.campaign_ways.scoring import record

pytestmark = pytest.mark.smoke
TINY = Check(
    groups=(("Bowtie_track",), ("Monaco",)),
    score_tracks=("China_track", "Austin"),
    copies=2,
    drivers=2,
    recorders=2,
    recording_cars=2,
    cars=4,
    backend="cpu",
    reader_steps=0,
)


@pytest.fixture(autouse=True)
def own_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(question_1, "BEST_READER", question_1.READER_FIRST)


def assert_scored(cells):
    for cell in cells:
        found = record(cell)
        assert set(found.holdout) == set(TINY.score_tracks)
        assert drive_score(found) >= 0
        assert found.train["total_env_steps"] == cell.steps
        assert found.holdout["Austin"]["clean_completion_rate"] <= 1.0
        laps = loads((cell.root / "drives.json").read_text())["Austin"]
        assert len(laps["end"]) == 16
        assert found.train["checks"]["last"] == check_card.CHECKS


def test_end_to_end():
    check_card.check_end_to_end(TINY)
    chain = TINY.small(question_1.end_to_end(Fixed(question_1.BY_REWARD_FIRST)))
    assert_scored(TINY.cells("end_to_end", chain, 1))


def test_copying_with_teachers():
    check_card.check_teachers(TINY)
    check_card.check_copying(TINY)
    chain = TINY.small(question_1.copying(Fixed(check_card.COPYING)))
    cells = TINY.cells("copying", chain, 2)
    assert_scored(cells)
    assert copying.own_teacher(cells[0]).parent == copying.own_teacher(cells[1]).parent


def test_driver_with_reader():
    check_card.check_driver(TINY)
    chain = TINY.small(question_1.driver_with_reader(Fixed(question_1.DRIVER_FIRST)))
    assert_scored(TINY.cells("driver_with_reader", chain, 2))
    assert Path("driver_with_reader_0/driver.pt").exists()

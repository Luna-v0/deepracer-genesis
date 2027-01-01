"""The whole campaign in its order with tiny trainings on the processor, from search to table.

About 35 minutes with two cores; the clean laps of such trainings are 0 %.
"""

from __future__ import annotations

from dataclasses import replace
from os import chdir
from pathlib import Path

import pytest

from deepracer_genesis.campaign.definition import Method
from experiments.campaign_ways import question_1
from experiments.campaign_ways.chain import with_values
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.road_reader import STORED
from experiments.campaign_ways.stages import CopyTeacher
from experiments.campaign_ways.stages import LearnFromPictures
from experiments.campaign_ways.stages import RecordedPictures

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not STORED.corpus.exists(), reason="needs the stored pictures"),
]
TRACKS, NOT_TRAINED = ("Bowtie_track", "China_track", "Monaco"), ("Austin",)
CARS, READER_STEPS = 4, 2
STEPS = 2 * 24 * CARS  # two rounds, one per check


def tiny(chain):
    chain = with_values(chain, CopyTeacher, least_clean=0.0)
    chain = with_values(chain, LearnFromPictures, steps=READER_STEPS)
    if not isinstance(chain.stages[0], RecordedPictures):
        chain = with_values(chain, type(chain.stages[0]), num_envs=CARS, backend="cpu")
    return chain


class Tiny:
    """A pipeline function of the campaign with a few cars."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __call__(self, pick):
        return tiny(self.pipeline(pick))


def shrink_question_1():
    """Make the campaign tiny before the other programs read it."""
    question_1.BEST_READER = question_1.READER_FIRST
    question_1.road_reader = Tiny(question_1.road_reader)
    methods = dict(question_1.METHODS)
    methods["driver_with_reader"] = Method(
        question_1.driver_with_reader, question_1.driver_way.train, question_1.DRIVER_FIRST,
        together=2,
    )
    question_1.METHODS = {
        name: replace(own, pipeline=Tiny(own.pipeline), tries=1, computers=None)
        for name, own in methods.items()
    }
    question_1.TEACHER = tiny(question_1.TEACHER)
    question_1.RECORDING_DRIVER = tiny(question_1.RECORDING_DRIVER)
    question_1.RECORDING_DRIVERS, question_1.RECORDING_CARS = 2, 2
    question_1.FINAL_SEEDS, question_1.FINAL_STOP = (3, 4), None
    question_1.UNSEEN_TRACKS_OPENED = True  # another track stands in for them
    question_1.CAMPAIGN = replace(
        question_1.CAMPAIGN,
        database="sqlite:///tries.sqlite", methods=question_1.METHODS, tracks=TRACKS, n_folds=3,
        inner_folds=3,
        search_steps=STEPS, checks=2, stop=None, uses_graphics_card=False,
    )


def whole_campaign(folder: Path) -> None:
    chdir(folder)
    shrink_question_1()
    from experiments.speed_step import settings  # only now: the rest copies the names it reads

    settings.TRAINING_TRACKS, settings.UNSEEN_TRACKS = TRACKS, NOT_TRAINED
    from deepracer_genesis.campaign.worker import run_worker
    from experiments.campaign_ways import choose_reader
    from experiments.campaign_ways import choose_winners
    from experiments.campaign_ways import drive_teachers
    from experiments.campaign_ways import final_drives
    from experiments.campaign_ways import final_table
    from experiments.campaign_ways import finals
    from experiments.campaign_ways import prepare

    record_errors = prepare.record_errors
    prepare.record_errors = lambda recording, file: record_errors(
        replace(recording, backend="cpu"), file
    )
    choose_reader.DRIVES = tiny(choose_reader.DRIVES)
    prepare.prepare_campaign()
    drive_teachers.main()
    run_worker(question_1.CAMPAIGN)
    choose_reader.main()
    for _ in range(2):  # the second time everything is there
        for way in choose_winners.DRIVING_WAYS:
            choose_winners.choose(way)
            finals.train(way)
        for test in final_drives.TESTS:
            final_drives.drive(test)
        final_table.main()


def test_the_whole_campaign(tmp_path):
    in_new_process(whole_campaign, tmp_path)
    text = (tmp_path / "runs/campaigns/question_1/end/table.txt").read_text()
    assert "THIS DECIDES" in text
    assert "not driven yet" not in text
    assert "of 2 work" in text

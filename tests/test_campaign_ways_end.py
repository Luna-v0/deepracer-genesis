"""The end of the campaign, with invented numbers: who goes on, who wins, what the table says."""

from __future__ import annotations

from dataclasses import replace
from json import dumps
from json import loads
from pathlib import Path

import numpy as np
import pytest
import torch
from optuna import load_study
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState
from optuna.trial import create_trial

from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.storage import startup_storage
from deepracer_genesis.campaign.studies import create_studies
from experiments.campaign_ways import choose_reader
from experiments.campaign_ways import drive_teachers
from experiments.campaign_ways import final_drives
from experiments.campaign_ways import final_table
from experiments.campaign_ways import finalists
from experiments.campaign_ways import finals
from experiments.campaign_ways import full_length
from experiments.campaign_ways import question_1
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.choose_reader import DRIVES
from experiments.campaign_ways.finalists import Result
from experiments.campaign_ways.finalists import Try
from experiments.campaign_ways.finalists import best_tries
from experiments.campaign_ways.finalists import winner
from experiments.campaign_ways.prepare import tracks_of
from experiments.campaign_ways.prepare import training_groups
from experiments.campaign_ways.question_1 import BY_REWARD_FIRST
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.question_1 import COPYING_FIRST
from experiments.campaign_ways.question_1 import DYNAMICS_SMALL
from experiments.campaign_ways.question_1 import PULL
from experiments.campaign_ways.question_1 import FINAL_SEEDS
from experiments.campaign_ways.question_1 import METHODS
from experiments.campaign_ways.question_1 import SEEDS
from experiments.campaign_ways.scoring import track_groups
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.speed_step.settings import UNSEEN_TRACKS

WAYS = ("end_to_end", "copying")
FIRST = {"end_to_end": BY_REWARD_FIRST, "copying": COPYING_FIRST}


def tries(*scores):
    return [Try(number, {}, (), own) for number, own in enumerate(scores)]


@pytest.fixture
def end(tmp_path, monkeypatch):
    for module in (finalists, finals, final_table):
        monkeypatch.setattr(module, "END", tmp_path)
    monkeypatch.setattr(final_table, "TABLE_FILE", tmp_path / "table.txt")
    for module in (final_drives, final_table):
        monkeypatch.setattr(module, "DRIVING_WAYS", WAYS)
    monkeypatch.setattr(final_table, "PAIRS", (WAYS,))
    for way in WAYS:
        (tmp_path / way).mkdir()
        finalists.save_winner(way, Try(7, FIRST[way], (), ()))
    return tmp_path


def test_best_tries_are_sorted_by_their_mean():
    given = tries((1.5, 1.1), (1.4, 1.4), (1.2, 1.2), (1.9, 0.0))
    assert [own.number for own in best_tries(given, 3)] == [1, 0, 2]


def test_one_failure_is_bad_luck_two_are_not():
    good, better, failed = Result(0.99, 1.5), Result(0.99, 1.6), Result(0.4, 0.2)
    usual = {7: [good] * 4, 8: [good] * 4}
    assert winner({1: [good] * 4, 2: [better, better, better, failed]} | usual) == 2
    assert winner({1: [good] * 4, 2: [better, better, failed, failed]} | usual) == 1
    assert winner({1: [failed] * 4, 2: [good, failed, failed, failed]}) == 2


def test_a_failure_on_a_hard_group_is_no_advantage():
    def on_groups(change, clean=(1, 1, 1, 1)):
        middle = (1.6, 1.6, 1.6, 1.2)  # the last group is harder for everyone
        return [Result(own, score + change) for own, score in zip(clean, middle, strict=True)]

    unlucky = on_groups(-0.05, clean=(1, 1, 1, 0))  # its other three have the higher mean
    assert winner({1: on_groups(0.0), 2: on_groups(-0.1), 3: unlucky}) == 1


def test_without_failures_the_best_mean_wins():
    scores = {1: (1.5, 1.5, 1.5, 1.5), 2: (1.2, 1.6, 1.6, 1.7), 3: (1.0, 1.0, 1.9, 1.9)}
    assert winner({n: [Result(1.0, one) for one in own] for n, own in scores.items()}) == 2


def test_tries_are_read_from_a_finished_search_only(tmp_path, monkeypatch):
    address = f"sqlite:///{tmp_path / 'tries.sqlite'}"
    methods = {"end_to_end": replace(METHODS["end_to_end"], tries=3)}
    campaign = replace(CAMPAIGN, database=address, methods=methods)
    monkeypatch.setattr(finalists, "CAMPAIGN", campaign)
    with startup_storage(campaign) as storage:
        name = create_studies(campaign, storage)[0]
        study = load_study(study_name=name, storage=storage)
    cells = [{"run_dir": "a", "score": 1.0}, {"run_dir": "b", "score": 2.0}]
    settings = {"params": {"entropy": 0.001}, "distributions": {"entropy": FloatDistribution(0, 1)}}
    done = create_trial(value=1.5, user_attrs={"cells": cells}, **settings)
    early = create_trial(state=TrialState.PRUNED, user_attrs={"cells": cells[:1]}, **settings)
    study.add_trials([done, early, create_trial(state=TrialState.FAIL)])
    with pytest.raises(ValueError, match="2 of 3 tries"):
        finalists.finished_tries("end_to_end")
    study.add_trial(done)
    found = finalists.finished_tries("end_to_end")
    assert [own.scores for own in found] == [(1.0, 2.0)] * 2
    assert found[0].folders == (Path("a"), Path("b"))
    assert found[0].settings == {"entropy": 0.001}


def test_the_rehearsal_is_switched_off():
    assert not question_1.REHEARSAL
    assert (CAMPAIGN.name, CAMPAIGN.search_steps, len(CAMPAIGN.tracks)) == (
        "question_1", 6_635_520, 47
    )
    assert [CAMPAIGN.tries_of(way) for way in CAMPAIGN.methods] == [24, 24, 12]


def test_every_setting_is_trained_once_without_each_group():
    search = SearchStudy(CAMPAIGN.name, "copying", CAMPAIGN.rounds[0])
    cells = CAMPAIGN.cells(search, METHODS["copying"].pipeline(Fixed(COPYING_FIRST)), Path("try"))
    assert [cell.score_tracks for cell in cells] == list(CAMPAIGN.plan.folds)
    for cell in cells:
        assert set(cell.train_tracks) == set(TRAINING_TRACKS) - set(cell.score_tracks)
        assert cell.seed in SEEDS  # prepare.py makes a teacher and a reader for each
    assert [set(tracks_of(groups)) for groups in training_groups()] == [
        set(cell.train_tracks) for cell in cells
    ]


def test_three_readers_drive_on_all_groups_and_the_best_driver_is_named(
    tmp_path, monkeypatch, capsys
):
    given = [
        Try(n, {"steps": n}, tuple(tmp_path / f"{n}_{group}" for group in range(4)), (-error,) * 4)
        for n, error in enumerate((2.0, 2.1, 2.2, 9.0))
    ]
    driven = []
    monkeypatch.setattr(choose_reader, "finished_tries", lambda way: given)
    monkeypatch.setattr(choose_reader, "drive", lambda own, inner: driven.append((own, inner)))
    monkeypatch.setattr(choose_reader, "mean_error", lambda folder: 2.0)
    monkeypatch.setattr(
        choose_reader, "result_of",
        lambda folder: Result(1.0, 1.5 + 0.1 * (folder.parent.name[0] == "1")),
    )
    choose_reader.main()
    assert driven == [([own.folders[group] for own in given[:3]], group) for group in range(4)]
    assert "BEST_READER = {'steps': 1}" in capsys.readouterr().out


def test_finals_use_all_tracks_and_seeds_that_the_search_never_had(end):
    cells = finals.final_cells("end_to_end")
    assert len({cell.seed for cell in cells}) == 12
    assert not set(FINAL_SEEDS) & set(SEEDS)
    assert cells[0].train_tracks == TRAINING_TRACKS
    assert cells[0].stop.least_checks == 5


def test_a_final_training_writes_down_its_time_card_and_code(end, monkeypatch):
    def learn(cells):
        for cell in cells:
            cell.root.mkdir(parents=True)
            (cell.root / finals.DRIVER_FILE).touch()

    monkeypatch.setitem(finals.LEARN, "end_to_end", learn)
    monkeypatch.setattr(finals, "SEEDS_HERE", FINAL_SEEDS[:1])
    monkeypatch.setattr(finals, "in_new_process", lambda work, *values: work(*values))
    finals.train("end_to_end")
    facts = loads((finals.final_cells("end_to_end")[0].root / finals.HOURS_FILE).read_text())
    assert 0 <= facts["hours"] < 0.1 and not facts["continued"]
    assert {"gpu", "code", "host"} <= set(facts["provenance"])


def test_the_long_trainings_tell_whether_the_rule_ends_too_early(monkeypatch):
    monkeypatch.setattr(question_1, "BEST_READER", question_1.READER_FIRST)
    cells = [full_length.first_cell(way) for way in full_length.FIRST]
    assert {cell.train_tracks for cell in cells} == {tracks_of(training_groups()[0])}
    assert {cell.stop for cell in cells} == {None}
    short = CAMPAIGN.stop
    slow = [0.5, 0.52, 0.52, 0.6, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9]
    assert full_length.lost(slow, short, cells[0]) == (3, pytest.approx(0.38))
    quick = [0.9, 0.95, 0.95, 0.94, 0.96, 0.95, 0.95, 0.95, 0.95, 0.95]
    assert full_length.lost(quick, short, cells[0]) == (4, pytest.approx(0.01))


def test_a_test_only_changes_the_cars(end):
    cell = finals.final_cells("end_to_end")[0]
    trained = description(cell.pipeline, ("Monaco",))
    for test in final_drives.TESTS:
        found = description(final_drives.driver_in(test, cell).cell.pipeline, ("Monaco",))
        assert replace(found, action_dr=trained.action_dr) == trained
        assert (found == trained) == (test.actions == DYNAMICS_SMALL)


def test_unseen_tracks_stay_closed():
    assert not final_drives.UNSEEN_TRACKS_OPENED
    assert {test.tracks for test in final_drives.TESTS if test.unseen} == {UNSEEN_TRACKS}
    assert not set(UNSEEN_TRACKS) & set(TRAINING_TRACKS)


def test_twelve_drivers_fill_simulators_of_two_tracks():
    groups = track_groups([None] * 12, TRAINING_TRACKS)
    assert [len(own) for own in groups] == [2] * 23 + [1]
    assert sum(groups, ()) == TRAINING_TRACKS


def test_the_policy_that_tests_readers_drives_with_our_camera_and_cars():
    spec = description(DRIVES, ("Monaco",))
    copied = METHODS["copying"].pipeline(Fixed(COPYING_FIRST))
    camera = description(copied, ("Monaco",))
    assert spec.action_dr == camera.action_dr
    assert spec.obs_dr == camera.obs_dr


def write_drives(test, lost):
    """Every driver has 20 laps on every track; ``lost`` of them leave the road."""
    for way in WAYS:
        for cell in finals.final_cells(way):
            cell.root.mkdir(parents=True, exist_ok=True)
            (cell.root / "checks.json").write_text(dumps({"steps": 3_000_000}))
            hours = {"hours": 1.5, "trained_together": 3}
            (cell.root / finals.HOURS_FILE).write_text(dumps(hours))
            gone = lost(way, cell.seed)
            laps = {"end": [1] * gone + [0] * (20 - gone), "seconds": [28.0 + cell.seed / 100] * 20}
            (cell.root / test.file).write_text(dumps({track: laps for track in test.tracks}))


def test_table_with_a_failed_training(end, capsys):
    trained, _, _, unseen, _, _ = final_drives.TESTS

    def lost(way, seed):
        failed = way == "end_to_end" and seed == FINAL_SEEDS[4]
        return 20 if failed else int(way == "end_to_end")

    write_drives(trained, lost)
    write_drives(unseen, lost)
    final_table.main()
    text = capsys.readouterr().out
    assert "end_to_end         11 of 12 work, 95 % interval 62% to 100%" in text
    assert "mean length 3.00 M steps, 0.50 h" in text
    assert "clean laps  87.1 % (working trainings only 95.0)" in text
    assert "BASIC, 47 training tracks: not driven yet" in text
    assert f"DYNAMICS-SMALL+{PULL}, 12 unseen tracks: THIS DECIDES" in text
    assert "end_to_end against copying: not decided" in text  # by the means, one failure
    assert "0.0000, decided" in text  # by the order of the trainings
    assert "only the 7 tracks without a relative" in text


def test_ways_that_never_finish_a_lap_do_not_end_the_table(end, capsys):
    write_drives(final_drives.TESTS[0], lambda way, seed: 20 * (way == "end_to_end"))
    final_table.main()
    assert "end_to_end against copying: drives fewer clean laps" in capsys.readouterr().out


def test_teachers_commands_go_to_their_own_cars():
    cars = torch.tensor([[0, 2], [1, 3]])
    teachers = [lambda seen: seen + 1, lambda seen: seen - 1]
    seen = torch.zeros((4, 2))
    assert drive_teachers.own_commands(teachers, cars, seen)[:, 0].tolist() == [1, -1, 1, -1]


def test_teachers_table_names_the_weak_tracks():
    laps = {
        "Monaco": {"end": [0, 0], "seconds": [20.0, 22.0]},
        "Austin": {"end": [0, 1], "seconds": [30.0, 5.0]},
    }
    line = drive_teachers.lines("t", laps, {"all": ["Monaco", "Austin"]})[0]
    assert "clean  75.0 %, clean lap 24.00 s; below 100 %: Austin 50" in line
    assert np.isnan(drive_teachers.clean_and_time({"a": {"end": [1], "seconds": [1.0]}}, ["a"])[1])

"""The pure core: fold plan, naming, score, study choice, code check."""

from dataclasses import fields
from dataclasses import replace
from itertools import chain
from pathlib import Path

import pytest

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.definition import Method
from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.plan import FoldPlan
from deepracer_genesis.campaign.scoring import hpo_score
from deepracer_genesis.campaign.scoring import track_score
from deepracer_genesis.campaign.selection import StudyLoad
from deepracer_genesis.campaign.selection import decide
from deepracer_genesis.campaign.selection import within_cap
from deepracer_genesis.campaign.version import CodeVersion
from deepracer_genesis.campaign.version import refusals

TRACKS = tuple(f"track{i}" for i in range(12))


def _cells(plan, round_index, inner=4, seeds=(0, 1)):
    campaign = _campaign(fold_seed=plan.seed, inner_folds=inner, search_seeds=seeds)
    study = SearchStudy(campaign.name, "state", round_index)
    return campaign.cells(study, {"lr": 1e-3}, Path("/tmp/x"))


# --- fold plan --------------------------------------------------------------


def test_every_track_is_in_exactly_one_fold():
    plan = FoldPlan(TRACKS)
    flat = list(chain.from_iterable(plan.folds))
    assert sorted(flat) == sorted(TRACKS)
    assert len(plan.folds) == 5


@pytest.mark.parametrize("round_index", range(5))
def test_no_search_cell_ever_sees_the_test_fold(round_index):
    plan = FoldPlan(TRACKS)
    hidden = set(plan.test_fold(round_index))
    for cell in _cells(plan, round_index):
        assert not hidden & set(cell.train_tracks)
        assert not hidden & set(cell.score_tracks)
        assert not set(cell.train_tracks) & set(cell.score_tracks)
        # every other track is used: K-2 folds train, one fold scores
        assert set(cell.train_tracks) | set(cell.score_tracks) == set(TRACKS) - hidden


def test_cell_has_no_field_that_could_carry_the_test_fold():
    assert {field.name for field in fields(Cell)} == {
        "method_name",
        "hp",
        "seed",
        "steps",
        "train_tracks",
        "score_tracks",
        "root",
    }


def test_inner_folds_follow_the_round():
    plan = FoldPlan(TRACKS)
    assert plan.inner_folds(0, 2) == (1, 2)
    assert plan.inner_folds(4, 2) == (0, 1)
    with pytest.raises(ValueError, match="inner folds"):
        plan.inner_folds(0, 5)
    with pytest.raises(ValueError, match="test fold"):
        plan.search_split(2, 2)


def test_cells_are_fold_major_with_their_own_folders():
    cells = _cells(FoldPlan(TRACKS), 0, inner=2, seeds=(0, 1))
    assert [c.seed for c in cells] == [0, 1, 0, 1]
    assert cells[0].score_tracks == cells[1].score_tracks != cells[2].score_tracks
    assert len({c.root for c in cells}) == 4


def test_plan_is_identical_across_constructions():
    assert FoldPlan(TRACKS, seed=3).folds == FoldPlan(TRACKS, seed=3).folds
    assert FoldPlan(TRACKS, seed=3).folds != FoldPlan(TRACKS, seed=4).folds


@pytest.mark.parametrize("reserved", ["reinvent_base", "Oval_track", "di_track"])
def test_reserved_tracks_are_refused(reserved):
    with pytest.raises(ValueError, match="reserved"):
        FoldPlan((*TRACKS[:9], reserved))


def test_cell_refuses_overlap():
    with pytest.raises(ValueError, match="scoring tracks"):
        Cell("p", {}, 0, 1, ("a", "b"), ("b",), Path("/r"))


# --- campaign definition ----------------------------------------------------


def _campaign(**changes):
    fields = {
        "name": "c0",
        "methods": {"state": Method(lambda cell: None, {"x": (1, 2)})},
        "tracks": TRACKS,
        "trials_per_study": 3,
        "search_steps": 10,
        "trial_timeout_s": 60,
    }
    return Campaign(**{**fields, **changes})


def test_campaign_validates_worker_settings():
    assert _campaign().runs_root == Path("runs/campaigns")
    assert _campaign().allow_dirty is False


def test_campaign_validates_names_rounds_and_heartbeat():
    assert _campaign().plan.folds == FoldPlan(TRACKS).folds
    with pytest.raises(ValueError):
        _campaign(name="bad.name")
    with pytest.raises(ValueError):
        _campaign(rounds=(5,))
    with pytest.raises(ValueError, match="grace"):
        _campaign(heartbeat_interval_s=60, grace_period_s=60)
    with pytest.raises(ValueError, match="baseline"):
        Method(lambda cell: None, {"x": (1, 2)}, baseline={"y": 1})


# --- naming -----------------------------------------------------------------


def test_study_names_round_trip_and_refuse_bad_parts():
    name = SearchStudy("c0", "state", 3).database_name
    assert name == "c0.search.state.r3"
    key = SearchStudy.from_database_name(name)
    assert (key.campaign_name, key.method_name, key.round_index) == ("c0", "state", 3)
    assert SearchStudy.from_database_name("c0.final.state") is None
    with pytest.raises(ValueError):
        SearchStudy("c0", "a.b", 0)
    with pytest.raises(ValueError):
        SearchStudy("c0", "state", -1)


# --- HPO score --------------------------------------------------------------


def _metrics(speed, halt_rate, rule="first_per_env"):
    return {"mean_speed_mps": speed, "halt_rate": halt_rate, "episode_rule": rule}


def test_score_matches_the_proposal_examples():
    assert track_score(_metrics(1.0, 0.0)) == pytest.approx(1.0)
    assert track_score(_metrics(2.0, 0.2)) == pytest.approx(0.667, abs=1e-3)
    assert track_score(_metrics(2.0, 1.0)) == pytest.approx(0.182, abs=1e-3)


def test_score_refuses_records_that_count_restarts():
    with pytest.raises(ValueError, match="first_per_env"):
        track_score(_metrics(1.0, 0.0, rule="all_finished"))
    with pytest.raises(ValueError, match="first_per_env"):
        track_score({"mean_speed_mps": 1.0, "halt_rate": 0.0})


def test_hpo_score_averages_the_scoring_tracks_only():
    holdout = {"a": _metrics(1.0, 0.0), "b": _metrics(2.0, 1.0), "c": _metrics(9.0, 0)}
    assert hpo_score(holdout, ["a", "b"]) == pytest.approx((1.0 + 2 / 11) / 2)
    with pytest.raises(ValueError, match="no metrics"):
        hpo_score(holdout, ["a", "z"])
    with pytest.raises(ValueError):
        hpo_score(holdout, [])
    with pytest.raises(ValueError, match="non-finite"):
        hpo_score({"a": _metrics(float("nan"), 0.0)}, ["a"])


# --- study choice and cap ---------------------------------------------------


def test_worker_serves_the_open_study_with_fewest_trials():
    loads = [
        StudyLoad("b", live=2, running=1, cap=5),
        StudyLoad("a", live=2, running=0, cap=5),
        StudyLoad("c", live=1, running=0, cap=5, paused=True),
        StudyLoad("d", live=5, running=0, cap=5),
    ]
    assert decide(loads).study_name == "a"


def test_worker_waits_while_trials_run_and_stops_when_all_done():
    full = [
        StudyLoad("a", live=3, running=1, cap=3),
        StudyLoad("b", live=3, running=0, cap=3),
    ]
    assert decide(full).study_name is None and not decide(full).done
    finished = [replace(load, running=0) for load in full]
    assert decide(finished).done
    paused = [StudyLoad("a", live=1, running=1, cap=3, paused=True)]
    assert decide(paused).done


def test_later_trial_gives_way_at_the_cap():
    assert within_cap([0, 1, 2, 4], trial_number=4, cap=4)
    assert not within_cap([0, 1, 2, 4, 5], trial_number=5, cap=4)
    assert within_cap([0, 1, 2, 4, 5], trial_number=4, cap=4)


# --- code version -----------------------------------------------------------


CLEAN = CodeVersion("g1", False, "s1", False, "h1")


def test_clean_identical_code_may_join():
    assert refusals(CLEAN) == []
    assert refusals(CLEAN, CLEAN) == []


def test_dirty_or_unknown_trees_are_refused_unless_allowed():
    dirty = replace(CLEAN, config_repo_dirty=True)
    assert any("dirty" in r for r in refusals(dirty, CLEAN))
    assert refusals(dirty, CLEAN, allow_dirty=True) == []
    unknown = replace(CLEAN, genesis_sha=None, genesis_dirty=None)
    assert any("commit unknown" in r for r in refusals(unknown, allow_dirty=True))


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (replace(CLEAN, genesis_sha="zzz"), CLEAN.genesis_sha),
        (replace(CLEAN, config_repo_sha="zzz"), CLEAN.config_repo_sha),
        (replace(CLEAN, campaign_sha256="zzz"), CLEAN.campaign_sha256),
    ],
)
def test_any_mismatch_is_refused_and_names_both_values(other, expected):
    (reason,) = refusals(other, CLEAN)
    assert "zzz" in reason and expected in reason


def test_code_version_round_trips_as_dict():
    assert CodeVersion.from_dict(CLEAN.to_dict()) == CLEAN

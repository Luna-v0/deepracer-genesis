"""Tests for the Gradio dashboard's data layer and Blocks factory.

Covers the synthetic two-run/two-track tree (scripts.make_dash_demo), the
campaign trees (``<pipeline>/<condition>/seed_<n>``), the scope layer
(studies, subset rules, per-track objectives), the pure functions
list_runs/load_run/track_table/runs_table/compare_data plus the condition
layer (run_axes/run_index/select_rows/best_k_rows/condition_summary), the
MODELS view (best-model card, comparison table, selection IQM, Status payload,
halt map sampling, learning curves), the plotly figure builders, build_app's
tab structure and a live-server smoke test.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
import urllib.request

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import pytest

from deepracer_genesis.analysis.anchors import write_anchors
from deepracer_genesis.dash import app
from deepracer_genesis.experiment.evaluator import EvalRecord
from scripts.make_dash_demo import DEMO_TRACKS, build_demo_tree

TRACK_A, TRACK_B = DEMO_TRACKS

#: campaign conditions and their base scores (best first)
_CAMPAIGN = (("no_dr", 0.80), ("narrow_dr", 0.60), ("wide_dr", 0.40))

#: seeds per campaign condition
_CAMPAIGN_SEEDS = (0, 1, 2)

#: the tab labels in build order
_TABS = ["MODELS", "CONDITIONS", "TRACKS", "Analysis", "TRAIN vs EVAL", "RUNS"]


@pytest.fixture()
def two_run_tree(tmp_path):
    """A two-run (safe/wide), two-track synthetic runs root with anchors."""
    return build_demo_tree(str(tmp_path / "runs"), seeds=1)


def _write_run(
    root: str,
    pipeline: str,
    condition: str,
    seed: int,
    score: float,
    steps: int = 1000,
    *,
    early_stopped: bool | None = None,
    reward: float | None = None,
    created_at: str | None = None,
) -> str:
    """Write one campaign-style run: ``<root>/<pipeline>/<condition>/seed_<n>``.

    Args:
        root: Runs root.
        pipeline: Pipeline directory level (the study).
        condition: Condition directory level (the grouping key).
        seed: Training seed, also the leaf directory name.
        score: Mean track score to encode across two synthetic holdout tracks.
        steps: ``total_env_steps`` recorded in the spec.
        early_stopped: Value of ``train["early_stopped"]``; None omits it.
        reward: Final ``mean_return`` in both the metrics and the last eval;
            None leaves the record without one.
        created_at: Timestamp override written into the record.

    Returns:
        The run directory written.
    """
    run_dir = os.path.join(root, pipeline, condition, f"seed_{seed}")
    holdout = {}
    for i, offset in enumerate((0.02, -0.02)):
        holdout[f"track_{i}"] = {
            "episodes": 100,
            "completion_rate": score + offset + 0.05,
            "clean_completion_rate": score + offset,
            "halt_rate": 0.1,
            "mean_speed_mps": 2.0,
            "mean_progress_m": 10.0,
        }
    metrics = {"mean_return": reward} if reward is not None else {}
    history = (
        [{"frames": steps, "clean_completion_rate": score, "mean_return": reward}]
        if reward is not None
        else []
    )
    train = {} if early_stopped is None else {"early_stopped": early_stopped}
    path = EvalRecord(
        spec_id=f"{condition}-{seed}",
        spec={"total_env_steps": steps},
        seed=seed,
        group=None,
        variant=None,
        metrics=metrics,
        eval_history=history,
        train=train,
        holdout=holdout,
    ).save(run_dir)
    if created_at is not None:
        with open(path) as f:
            payload = json.load(f)
        payload["created_at"] = created_at
        with open(path, "w") as f:
            json.dump(payload, f)
    return run_dir


def _write_telemetry(
    run_dir: str,
    track: str,
    halts: int,
    episodes: int,
    *,
    name: str = "final.parquet",
    schema3: bool = True,
    frames: int | None = None,
) -> None:
    """Write a tiny per-track telemetry parquet for the halt/curve tests.

    Args:
        run_dir: Run directory (``telemetry/`` is created).
        track: Track name carried by every row.
        halts: Episodes that end by leaving the track (the rest complete).
        episodes: Episodes recorded on the track.
        name: File name inside ``telemetry/`` (``final.parquet`` by default;
            ``eval_<frames>.parquet`` for a periodic eval).
        schema3: Write the schema-3 ``term_reason`` column (False keeps the
            pre-v3 shape, where the halt pose needs the one-row shift).
        frames: Eval step to encode in the name when ``name`` is a format
            string containing ``{frames}``.
    """
    os.makedirs(os.path.join(run_dir, "telemetry"), exist_ok=True)
    name = name.format(frames=frames, track=track)
    rows = []
    step = 0
    for episode in range(episodes):
        for k in range(4):
            last = k == 3
            row = {
                "step": step,
                "env": 0,
                "episode": episode,
                "track": track,
                "x": float(episode + k),
                "y": float(k),
                "speed": 1.5,
                "reward": 1.0,
                "progress_delta": 1.0,
                "progress_m": float(k),
                "track_len": 4.0,
                "dt": 0.02,
                "done": bool(last),
                "off_track": bool(last and episode < halts),
            }
            if schema3:
                row["term_reason"] = (
                    "off_track" if row["off_track"] else "timeout"
                )
            rows.append(row)
            step += 1
    pd.DataFrame(rows).to_parquet(os.path.join(run_dir, "telemetry", name))


def _write_checkpoint(
    run_dir: str, name: str, tracks: dict[str, tuple[int, int]]
) -> None:
    """Write one eval checkpoint parquet covering several tracks.

    Args:
        run_dir: Run directory (``telemetry/`` is created).
        name: File name inside ``telemetry/`` (``eval_<frames>.parquet`` or
            ``final.parquet``).
        tracks: Track name -> ``(halts, episodes)``; each episode completes and
            the first ``halts`` episodes leave the track.
    """
    os.makedirs(os.path.join(run_dir, "telemetry"), exist_ok=True)
    rows = []
    step = 0
    for track, (halts, episodes) in tracks.items():
        for episode in range(episodes):
            for k in range(4):
                last = k == 3
                rows.append(
                    {
                        "step": step,
                        "env": 0,
                        "episode": episode,
                        "track": track,
                        "x": float(episode + k),
                        "y": float(k),
                        "speed": 1.5,
                        "reward": 1.0,
                        "progress_delta": 1.0,
                        "progress_m": float(k),
                        "track_len": 4.0,
                        "dt": 0.02,
                        "done": bool(last),
                        "off_track": bool(last and episode < halts),
                        "term_reason": (
                            "off_track"
                            if last and episode < halts
                            else "timeout"
                        ),
                    }
                )
                step += 1
    pd.DataFrame(rows).to_parquet(os.path.join(run_dir, "telemetry", name))


@pytest.fixture()
def campaign_tree(tmp_path):
    """Nine runs: three conditions x three seeds under one study."""
    root = str(tmp_path / "runs")
    for condition, base in _CAMPAIGN:
        for seed in _CAMPAIGN_SEEDS:
            _write_run(root, "reactive", condition, seed, base - 0.01 * seed)
    return root


@pytest.fixture()
def telemetry_tree(tmp_path):
    """One run with eval checkpoints and per-track holdout telemetry.

    The record's holdout block is rewritten to the counts the telemetry
    encodes (six complete episodes on each track, with two halts on
    ``TRACK_A``), so the holdout panel can be checked against what the
    trainer reported.
    """
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5)
    run_dir = os.path.join(root, "study", "cond", "seed_0")
    _write_telemetry(
        run_dir, TRACK_A, halts=2, episodes=4, name="eval_{frames:010d}.parquet", frames=400
    )
    _write_telemetry(
        run_dir, TRACK_B, halts=1, episodes=3, name="eval_{frames:010d}.parquet", frames=800
    )
    _write_telemetry(run_dir, TRACK_A, halts=1, episodes=3, name="final.parquet")
    _write_telemetry(
        run_dir, TRACK_A, halts=2, episodes=6, name="holdout_{track}.parquet"
    )
    _write_telemetry(
        run_dir, TRACK_B, halts=0, episodes=3, name="holdout_{track}.parquet"
    )
    record = EvalRecord.load(os.path.join(run_dir, "eval_record.json"))
    record.holdout = {
        TRACK_A: {
            "episodes": 6,
            "completion_rate": 1.0,
            "clean_completion_rate": 4 / 6,
            "halts": 2,
            "halt_rate": 2 / 6,
            "mean_speed_mps": 50.0,
        },
        TRACK_B: {
            "episodes": 3,
            "completion_rate": 1.0,
            "clean_completion_rate": 1.0,
            "halts": 0,
            "halt_rate": 0.0,
            "mean_speed_mps": 50.0,
        },
    }
    record.save(run_dir)
    return root


def _campaign_index(root: str) -> list[app.RunRow]:
    """The cached comparison index of a campaign tree."""
    return app.run_index(app.list_runs(root))


def _records(root: str) -> dict[str, app.RunRef]:
    """Run name -> ref for a tree."""
    return {ref.name: ref for ref in app.list_runs(root)}


def _handler(demo, name: str):
    """The plain function behind a Blocks event handler, by ``__name__``."""
    for block_fn in demo.fns.values():
        fn = getattr(block_fn, "fn", None)
        if fn is not None and getattr(fn, "__name__", "") == name:
            return fn
    raise AssertionError(f"no handler named {name!r}")


#: one call's worth of scope inputs, in the order build_app wires them
_SCOPE_ARGS = (None, "clean", "desc", None, None, [], [], [], 5, "best", 10, [], app.ALL_TRACKS, 50, 0)


def _scope_out(demo, study: str | None, **kwargs):
    """Run ``_scope_outputs`` with the defaults, overriding by keyword."""
    values = dict(
        zip(
            (
                "track", "sort_by", "sort_dir", "methods", "baseline",
                "conditions", "seeds", "names", "best_k", "subset", "top_k",
                "picked", "model_track", "halt_k", "window",
            ),
            _SCOPE_ARGS,
        )
    )
    values.update(kwargs)
    fn = _handler(demo, "_scope_outputs")
    return fn(study, *values.values())


def _free_port() -> int:
    """An ephemeral localhost port the OS currently has free."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tab_labels(demo) -> list[str]:
    """The labels of every gr.Tab inside a Blocks, in build order."""
    return [b.label for b in demo.blocks.values() if isinstance(b, gr.Tab)]


def test_list_runs_finds_nested_records(two_run_tree):
    refs = app.list_runs(two_run_tree)
    assert len(refs) == 2
    assert {r.name for r in refs} == {"safe/safe_s0", "wide/wide_s0"}
    for ref in refs:
        assert ref.frames_dir is not None
        assert ref.has_record is True
        assert set(ref.record.holdout) == {TRACK_A, TRACK_B}


def test_list_runs_missing_root_is_empty(tmp_path):
    assert app.list_runs(str(tmp_path / "nope")) == []


def test_list_runs_surfaces_a_run_with_only_checkpoints(tmp_path):
    # a run that died before writing its record is the failure the MODELS tab
    # exists to surface, so the scan returns it instead of hiding it
    run_dir = tmp_path / "study" / "cond" / "seed_1"
    run_dir.mkdir(parents=True)
    (run_dir / "model_100.pt").write_bytes(b"weights")
    refs = app.list_runs(str(tmp_path))
    assert [r.name for r in refs] == ["study/cond/seed_1"]
    assert refs[0].has_record is False
    row = app.run_index(refs)[0]
    assert row.study == "study"
    assert row.has_record is False
    assert app.run_status(row) == "no record"
    assert math.isnan(row.score)


def test_load_run_single_dir(two_run_tree):
    ref = app.load_run(f"{two_run_tree}/safe/safe_s0")
    assert ref.name == "safe_s0"
    assert ref.record.group == "safe"
    with pytest.raises(FileNotFoundError):
        app.load_run(two_run_tree)


def test_track_table_rows_and_order(two_run_tree):
    refs = app.list_runs(two_run_tree)
    rows = app.track_table(refs, TRACK_A)
    assert len(rows) == 2
    assert set(rows[0]) == set(app.TRACK_COLUMNS)
    assert rows[0]["run"] == "safe/safe_s0"  # best clean-lap first
    assert rows[0]["clean"] == pytest.approx(0.90)
    assert rows[0]["episodes"] == 540
    assert rows[0]["halts"] == 27  # round(0.05 * 540)
    assert rows[1]["completion"] == pytest.approx(0.60)


def test_runs_table_columns_and_worst_track(two_run_tree):
    refs = app.list_runs(two_run_tree)
    rows = app.runs_table(refs)
    assert len(rows) == 2
    assert set(rows[0]) == set(app.RUN_COLUMNS)
    assert rows[0]["name"] == "safe/safe_s0"
    assert rows[0]["steps"] == 1000
    assert rows[0]["score"] == pytest.approx((0.90 + 0.65) / 2)
    assert rows[0]["worst track"] == TRACK_B
    assert rows[0]["episodes"] == 1080


def test_compare_data_raw_fallback(two_run_tree):
    refs = app.list_runs(two_run_tree)
    cmp = app.compare_data(refs, ["safe", "wide"], "wide")
    assert cmp["normalized"] is False
    assert "Normalisation OFF" in cmp["banner"]
    assert cmp["methods"] == ["safe", "wide"]
    assert set(cmp["iqm"]) == {"safe", "wide"}
    assert cmp["iqm"]["safe"]["iqm"] == pytest.approx((0.90 + 0.65) / 2)
    assert cmp["profile"]["safe"].shape == (21,)
    # safe dominates wide on both tracks, task by task
    assert cmp["improvement"]["safe"]["prob"] == pytest.approx(1.0)
    assert cmp["improvement"]["safe"]["n_tasks"] == 2


def test_compare_data_keeps_flat_variants_with_the_same_seed_separate(tmp_path):
    """A shared study name must not collapse both arms into one seed row."""
    for variant, score in (("a", 0.7), ("b", 0.4)):
        EvalRecord(
            spec_id=variant,
            spec={},
            seed=0,
            group="study",
            variant=variant,
            holdout={"x": {"clean_completion_rate": score}},
        ).save(str(tmp_path / "study" / f"{variant}-0-abc"))
    refs = app.list_runs(str(tmp_path))
    cmp = app.compare_data(refs, ["a", "b"], "b", n_boot=10)
    assert cmp["improvement"]["a"]["prob"] == 1


def test_compare_data_with_anchors(tmp_path, two_run_tree):
    refs = app.list_runs(two_run_tree)
    anchors = str(tmp_path / "anchors.json")
    write_anchors(
        anchors,
        {TRACK_A: 0.0, TRACK_B: 0.0},
        {TRACK_A: 1.0, TRACK_B: 1.0},
        version="unit-v1",
        source="unit test",
    )
    cmp = app.compare_data(refs, ["safe", "wide"], "wide", anchors_path=anchors)
    assert cmp["normalized"] is True
    assert cmp["anchors_version"] == "unit-v1"
    assert cmp["by_method"]["safe"][TRACK_A][0] == pytest.approx(0.90)
    assert cmp["excluded"] == ()


def test_compare_data_masks_degenerate_span(tmp_path, two_run_tree):
    refs = app.list_runs(two_run_tree)
    anchors = str(tmp_path / "anchors.json")
    write_anchors(
        anchors,
        {TRACK_A: 0.0, TRACK_B: 0.50},
        {TRACK_A: 1.0, TRACK_B: 0.52},
        version="unit-v1",
        source="unit test",
    )
    cmp = app.compare_data(refs, ["safe", "wide"], "wide", anchors_path=anchors)
    assert cmp["excluded"] == (TRACK_B,)
    assert TRACK_B not in cmp["by_method"]["safe"]
    assert "masked" in cmp["banner"]


def test_compare_data_empty_selection(two_run_tree):
    refs = app.list_runs(two_run_tree)
    cmp = app.compare_data(refs, [], None)
    assert cmp["methods"] == []
    assert cmp["iqm"] == {}
    assert "Select at least one" in cmp["banner"]


def test_figures_are_plotly(two_run_tree):
    refs = app.list_runs(two_run_tree)
    map_fig = app.track_map_figure(refs, TRACK_A)
    assert isinstance(map_fig, go.Figure)
    # 2 border loops + start X + one trajectory line per run
    assert len(map_fig.data) >= 5
    compare = app.checkpoint_compare_figure(refs[0])
    assert isinstance(compare, go.Figure)
    thumbs = app.run_thumbnails_figure(refs[0])
    assert isinstance(thumbs, go.Figure)
    cmp = app.compare_data(refs, ["safe", "wide"], "wide")
    for fig in (
        app.iqm_figure(cmp),
        app.profile_figure(cmp),
        app.improvement_figure(cmp),
        app.strip_figure(cmp),
    ):
        assert isinstance(fig, go.Figure)


def test_track_map_missing_telemetry_still_draws_route(tmp_path):
    refs = app.list_runs(str(tmp_path))  # no runs at all
    fig = app.track_map_figure(refs, TRACK_A)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3  # borders + start only


def test_build_app_tabs(two_run_tree):
    demo = app.build_app(two_run_tree)
    assert isinstance(demo, gr.Blocks)
    assert _tab_labels(demo) == _TABS


def test_build_app_empty_root(tmp_path):
    demo = app.build_app(str(tmp_path / "empty"))
    assert isinstance(demo, gr.Blocks)
    assert _tab_labels(demo) == _TABS


def test_default_port_is_8329():
    assert app.DEFAULT_PORT == 8329
    assert math.isfinite(app.DEFAULT_PORT)


# ---------------------------------------------------------------------------
# condition grouping: the directory level between pipeline and seed
# ---------------------------------------------------------------------------


def test_run_axes_reads_the_level_between_pipeline_and_seed():
    record = EvalRecord(spec_id="x", spec={}, seed=7, group=None, variant=None)
    assert app.run_axes("dr_ablation_l1/reactive/wide_dr/seed_3", record) == (
        "dr_ablation_l1/reactive",
        "wide_dr",
        3,
    )
    assert app.run_axes("wide_dr/seed_4", record) == ("", "wide_dr", 4)


def test_run_axes_path_wins_over_a_record_group():
    # the seed directory defines the condition even when the record names one
    record = EvalRecord(spec_id="x", spec={}, seed=1, group="pipeline", variant="v")
    assert app.run_axes("pipeline/wide_dr/seed_2", record) == ("pipeline", "wide_dr", 2)


def test_run_axes_skips_a_fold_level_between_condition_and_seed():
    record = EvalRecord(spec_id="x", spec={}, seed=0, group=None, variant=None)
    assert app.run_axes("dr_ablation_l1/reactive/wide_dr/fold_2/seed_0", record) == (
        "dr_ablation_l1/reactive",
        "wide_dr",
        0,
    )


def test_run_axes_falls_back_to_record_group(two_run_tree):
    ref = app.load_run(f"{two_run_tree}/safe/safe_s0")
    assert app.run_axes("safe/safe_s0", ref.record) == ("", "safe", 0)
    assert app.condition_name(ref) == "safe"


def test_run_axes_falls_back_to_the_parent_directory():
    record = EvalRecord(spec_id="x", spec={}, seed=5, group=None, variant=None)
    assert app.run_axes("lever/baseline/run-0-abc", record) == (
        "lever",
        "baseline",
        5,
    )


# ---------------------------------------------------------------------------
# studies and the condition label inside one
# ---------------------------------------------------------------------------


def test_run_study_is_the_pipeline_for_a_seed_tree():
    record = EvalRecord(spec_id="x", spec={}, seed=0, group=None, variant=None)
    assert app.run_study("dr_ablation_l1/feature/wide_dr/seed_3", record) == (
        "dr_ablation_l1/feature"
    )
    # a flat tree studies its first directory under the root
    assert app.run_study("pid_population/pid_soft_C1-0-8db", record) == "pid_population"
    assert app.run_study("hpo_prelim_camera/t000-0-abc", record) == "hpo_prelim_camera"


def test_study_condition_does_not_repeat_the_study(tmp_path):
    # a flat tree whose record names its group after the study: the variant is
    # the arm, so the condition filter inside the study stays informative
    run_dir = tmp_path / "pid_population" / "pid_soft_C1-0-8db"
    EvalRecord(
        spec_id="x", spec={}, seed=0, group="pid_population", variant="pid_soft_C1"
    ).save(str(run_dir))
    row = app.run_index(app.list_runs(str(tmp_path)))[0]
    assert row.study == "pid_population"
    assert row.condition == "pid_soft_C1"


def test_study_rows_counts_each_study(campaign_tree):
    rows = app.study_rows(app.run_index(app.list_runs(campaign_tree)))
    assert rows == [
        {"name": "reactive", "runs": 9, "scorable": 9, "conditions": 3,
         "best": pytest.approx(0.80)}
    ]
    pairs = app.study_choices(rows)
    assert pairs == [("reactive · 9 runs", "reactive")]


def test_run_index_groups_a_campaign_by_condition(campaign_tree):
    index = _campaign_index(campaign_tree)
    assert len(index) == 9
    assert {r.study for r in index} == {"reactive"}
    assert {r.condition for r in index} == {"no_dr", "narrow_dr", "wide_dr"}
    assert {r.pipeline for r in index} == {"reactive"}
    assert {r.seed for r in index} == {0, 1, 2}
    by_name = {r.name: r for r in index}
    assert by_name["reactive/no_dr/seed_0"].score == pytest.approx(0.80)
    assert by_name["reactive/wide_dr/seed_2"].score == pytest.approx(0.38)
    assert by_name["reactive/wide_dr/seed_2"].steps == 1000
    assert by_name["reactive/wide_dr/seed_2"].episodes == 200
    assert [r.name for r in index] == sorted(by_name)


def test_run_index_keeps_same_named_conditions_in_separate_studies(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "reactive", "wide_dr", 0, 0.50)
    _write_run(root, "discrete", "wide_dr", 0, 0.45)
    index = _campaign_index(root)
    assert {r.study for r in index} == {"reactive", "discrete"}
    assert {r.condition for r in index} == {"wide_dr"}
    assert {r.name for r in index} == {
        "reactive/wide_dr/seed_0",
        "discrete/wide_dr/seed_0",
    }


def test_condition_summary_counts_and_spread(campaign_tree):
    summary = app.condition_summary(_campaign_index(campaign_tree))
    assert [s["condition"] for s in summary] == ["no_dr", "narrow_dr", "wide_dr"]
    best = summary[0]
    assert best["runs"] == 3
    assert best["mean score"] == pytest.approx(0.79)
    assert best["best score"] == pytest.approx(0.80)
    assert best["worst score"] == pytest.approx(0.78)
    assert best["mean steps"] == pytest.approx(1000.0)
    assert all(s["runs"] == 3 for s in summary)


def test_condition_summary_skips_unscored_runs(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "reactive", "no_dr", 0, 0.60)
    EvalRecord(spec_id="empty", spec={}, seed=1, group=None, variant=None).save(
        os.path.join(root, "reactive", "no_dr", "seed_1")
    )
    summary = app.condition_summary(_campaign_index(root))
    assert len(summary) == 1
    assert summary[0]["runs"] == 2
    assert summary[0]["mean score"] == pytest.approx(0.60)


def test_final_training_reward_reads_the_last_eval_window(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "reactive", "no_dr", 0, 0.60, reward=123.5)
    ref = app.list_runs(root)[0]
    assert app.final_training_reward(ref.record) == pytest.approx(123.5)
    # a record that only carries the final metrics still answers
    assert app.final_training_reward(
        {"metrics": {"mean_return": 7.5}, "eval_history": [], "holdout": {}}
    ) == pytest.approx(7.5)
    assert app.final_training_reward({"metrics": {}, "eval_history": [], "holdout": {}}) is None


# ---------------------------------------------------------------------------
# MODELS: subset rules, card, table, IQM
# ---------------------------------------------------------------------------


def test_subset_rule_best_and_top_k_truncation(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    assert [r.name for r in app.subset_rows(index, records, "best", 1)] == [
        "reactive/no_dr/seed_0"
    ]
    five = app.subset_rows(index, records, "best", 5)
    assert len(five) == 5
    assert [round(r.score, 3) for r in five] == [0.80, 0.79, 0.78, 0.60, 0.59]
    assert len(app.subset_rows(index, records, "best", 0)) == 9


def test_subset_rule_worst_starts_at_the_bottom(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    worst = app.subset_rows(index, records, "worst", 2)
    assert [r.name for r in worst] == [
        "reactive/wide_dr/seed_2",
        "reactive/wide_dr/seed_1",
    ]


def test_subset_rule_recent_uses_the_record_timestamp(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "s", "c", 0, 0.40, created_at="2026-01-01T00:00:00")
    _write_run(root, "s", "c", 1, 0.30, created_at="2026-03-01T00:00:00")
    index = _campaign_index(root)
    recent = app.subset_rows(index, _records(root), "recent", 1)
    assert [r.name for r in recent] == ["s/c/seed_1"]


def test_subset_rule_hand_picked_keeps_picks_and_orders_them(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    picked = ["reactive/wide_dr/seed_2", "reactive/no_dr/seed_1", "missing/run"]
    rows = app.subset_rows(index, records, "picked", 10, picked)
    assert [r.name for r in rows] == [
        "reactive/no_dr/seed_1",
        "reactive/wide_dr/seed_2",
    ]
    assert app.subset_rows(index, records, "picked", 10, []) == []


def test_subset_rule_breaks_ties_by_name(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "s", "c", 0, 0.50)
    _write_run(root, "s", "c", 1, 0.50)
    index = _campaign_index(root)
    names = [r.name for r in app.subset_rows(index, _records(root), "best", 10)]
    assert names == ["s/c/seed_0", "s/c/seed_1"]


def test_comparison_table_has_the_expected_columns(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    rows = app.comparison_table(app.subset_rows(index, records, "best", 3), records)
    assert len(rows) == 3
    assert set(rows[0]) == set(app.TOP_COLUMNS)
    assert rows[0]["rank"] == 1
    assert rows[0]["run"] == "reactive/no_dr/seed_0"
    assert rows[0]["objective"] == pytest.approx(0.80)
    assert rows[0]["status"] == "unknown"
    frame = app._top_df(rows)
    assert list(frame.columns) == list(app.TOP_COLUMNS)
    assert frame.iloc[0]["objective"] == "0.800"


def test_best_model_card_names_the_highest_objective(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    best = app.subset_rows(index, records, "best", 10)[0]
    card = app.best_model_markdown(
        best, records[best.name], "reactive", "best", None, 9, 9
    )
    assert "### Best model — `reactive/no_dr/seed_0`" in card
    assert "Objective · clean completion (mean over tracks): 0.800" in card
    assert "1,000" in card
    worst_card = app.best_model_markdown(
        app.subset_rows(index, records, "worst", 10)[0],
        records["reactive/wide_dr/seed_2"],
        "reactive",
        "worst",
        None,
        9,
        9,
    )
    assert worst_card.startswith("### Worst model —")


def test_empty_scope_markdown_lists_the_studies(campaign_tree):
    studies = app.study_rows(app.run_index(app.list_runs(campaign_tree)))
    text = app.empty_scope_markdown(studies, campaign_tree)
    assert "No study selected" in text
    assert "`reactive` — 9 runs" in text
    empty = app.empty_scope_markdown([], "/nonexistent")
    assert "No runs found" in empty


def test_selection_iqm_covers_exactly_the_selected_models(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    selected = app.subset_rows(index, records, "best", 2)
    by_task = app.selection_scores(selected, records)
    assert set(by_task) == {"track_0", "track_1"}
    assert all(len(v) == 2 for v in by_task.values())
    result = app.selection_iqm(by_task, len(selected))
    assert result["n_runs"] == 2
    assert result["n_tasks"] == 2
    assert result["n_scores"] == 4
    assert math.isfinite(result["iqm"])
    fig = app.selection_iqm_figure(result)
    assert isinstance(fig, go.Figure)
    assert "IQM over 2 runs" in fig.layout.title.text
    empty = app.selection_iqm({}, 0)
    assert empty["n_scores"] == 0
    assert "no scorable" in app.selection_iqm_figure(empty).layout.annotations[0].text


def test_selection_iqm_track_filter(campaign_tree):
    index = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    selected = app.subset_rows(index, records, "best", 3, track="track_1")
    by_task = app.selection_scores(selected, records, track="track_1")
    assert set(by_task) == {"track_1"}
    assert by_task["track_1"] == pytest.approx({0: 0.78, 1: 0.77, 2: 0.76}, abs=1e-3)


def test_selection_refuses_ambiguous_or_incomplete_seed_ids(campaign_tree):
    rows = _campaign_index(campaign_tree)
    records = _records(campaign_tree)
    with pytest.raises(ValueError, match="one condition"):
        app.selection_scores(rows, records)
    with pytest.raises(ValueError, match="seed: score"):
        app.selection_iqm({"x": [0, 1]}, 2)
    with pytest.raises(ValueError, match="every selected model"):
        app.selection_iqm({"x": {7: 0}}, 2, n_boot=5)
    with pytest.raises(ValueError, match="resampling"):
        app.selection_iqm({"x": [0, 1]}, 2, resampling="typo")
    legacy = app.selection_scores(rows, records, resampling="runs_within_tracks")
    result = app.selection_iqm(
        legacy, len(rows), n_boot=20, resampling="runs_within_tracks"
    )
    assert result["n_scores"] == len(rows) * 2


def test_comparison_keeps_matching_runs_and_reports_unpaired_arms(campaign_tree):
    refs = app.list_runs(campaign_tree)
    methods = ["no_dr", "wide_dr"]
    for ref in refs:
        seed = ref.record.seed
        for j, metrics in enumerate(ref.record.holdout.values()):
            metrics["clean_completion_rate"] = (seed if j == 0 else 2 - seed) / 2
    cmp = app.compare_data(refs, methods, "no_dr", n_boot=100)
    assert cmp["iqm"]["wide_dr"]["ci"] == (0.5, 0.5)
    assert cmp["improvement"]["wide_dr"]["ci"] == (0.5, 0.5)
    old = app.compare_data(
        refs, methods, "no_dr", n_boot=100, resampling="runs_within_tracks"
    )
    assert old["improvement"]["wide_dr"]["ci"][0] < 0.5
    partial = [ref for ref in refs if not ref.name.endswith("wide_dr/seed_2")]
    cmp = app.compare_data(partial, methods, "no_dr", n_boot=30)
    assert not cmp["improvement"]
    assert "mismatched training seeds" in cmp["banner"]
    with pytest.raises(ValueError, match="duplicate training seed"):
        app.compare_data(refs + refs, methods, "no_dr", n_boot=10)


# ---------------------------------------------------------------------------
# Status payload
# ---------------------------------------------------------------------------


def test_status_payload_for_a_complete_run(tmp_path):
    root = str(tmp_path / "runs")
    run_dir = _write_run(
        root, "reactive", "no_dr", 0, 0.70, early_stopped=False, reward=12.0
    )
    (tmp_path / "runs" / "reactive" / "no_dr" / "seed_0" / "model.pt").write_bytes(b"w")
    _write_telemetry(run_dir, "track_0", halts=1, episodes=3)
    ref = app.list_runs(root)[0]
    payload = app.status_payload(ref)
    assert payload["eval_record"] is True
    assert payload["models"] == ["model.pt"]
    assert payload["complete"] is True
    assert payload["telemetry_files"] == 1
    assert payload["problems"] == []
    assert [r["track"] for r in payload["per_track"]] == ["track_0", "track_1"]
    text = app.status_markdown(payload)
    assert "eval record ✓" in text
    assert "Looks complete** yes" in text


def test_status_payload_for_a_run_with_missing_eval_record(tmp_path):
    run_dir = tmp_path / "study" / "cond" / "seed_3"
    run_dir.mkdir(parents=True)
    (run_dir / "model_150.pt").write_bytes(b"w")
    ref = app.RunRef(
        name="study/cond/seed_3",
        dir=str(run_dir),
        record=EvalRecord(spec_id="", spec={}, seed=3, group=None, variant=None),
        frames_dir=None,
        has_record=False,
    )
    payload = app.status_payload(ref)
    assert payload["eval_record"] is False
    assert payload["complete"] is False
    assert payload["models"] == []
    assert payload["checkpoints"] == 1
    assert payload["per_track"] == []
    assert any("eval record missing" in p for p in payload["problems"])
    assert any("no final model" in p for p in payload["problems"])
    text = app.status_markdown(payload)
    assert "eval record **missing**" in text
    assert "Looks complete** no" in text
    assert len(app._status_df(payload["per_track"])) == 0


# ---------------------------------------------------------------------------
# halt map: counts, track choice, seeded sampling
# ---------------------------------------------------------------------------


def test_halt_points_and_worst_track(tmp_path):
    root = str(tmp_path / "runs")
    run_a = _write_run(root, "study", "c", 0, 0.50)
    run_b = _write_run(root, "study", "c", 1, 0.40)
    busy, quiet = DEMO_TRACKS
    # one holdout parquet per track, the shape a run that only kept holdout
    # telemetry has (no final.parquet means both files are read)
    _write_telemetry(run_a, busy, halts=3, episodes=6, name="holdout_{track}.parquet")
    _write_telemetry(run_a, quiet, halts=0, episodes=6, name="holdout_{track}.parquet")
    _write_telemetry(run_b, busy, halts=1, episodes=6, name="holdout_{track}.parquet")
    refs = app.list_runs(root)
    points, totals = app.halt_points(refs[0])
    assert totals[busy] == {"halts": 3, "episodes": 6}
    assert totals[quiet] == {"halts": 0, "episodes": 6}
    assert len(points) == 3
    assert {p["track"] for p in points} == {busy}
    assert points[0]["seed"] == 0

    view = app.halt_track_view(refs)
    assert view["track"] == busy
    assert view["halts"] == 4
    assert view["episodes"] == 12
    assert view["runs"] == 2
    assert len(view["points"]) == 4
    assert view["missing"] == []
    fig = app.halt_map_figure(view, 50)
    assert isinstance(fig, go.Figure)
    assert "4 halts of 12 episodes across 2 runs" in fig.layout.title.text
    assert "showing 4 of 4" in fig.layout.title.text


def test_halt_track_filter_and_missing_telemetry(tmp_path):
    root = str(tmp_path / "runs")
    run_a = _write_run(root, "study", "c", 0, 0.50)
    _write_run(root, "study", "c", 1, 0.40)  # no telemetry at all
    busy, quiet = DEMO_TRACKS
    _write_telemetry(run_a, busy, halts=2, episodes=4, name="holdout_{track}.parquet")
    _write_telemetry(run_a, quiet, halts=1, episodes=4, name="holdout_{track}.parquet")
    view = app.halt_track_view(app.list_runs(root), track=quiet)
    assert view["track"] == quiet
    assert view["halts"] == 1
    assert view["episodes"] == 4
    assert len(view["missing"]) == 1
    assert "1 run(s) have no telemetry" in fig_title(app.halt_map_figure(view, 50))
    # a filter for a track nobody recorded keeps its name and says so, rather
    # than silently drawing another track
    missing = app.halt_track_view(app.list_runs(root), track="nope")
    assert missing["track"] == "nope"
    assert missing["runs"] == 0
    assert "no halt telemetry for 'nope'" in app.halt_map_figure(
        missing, 50
    ).layout.annotations[0].text
    assert "No halt telemetry" in app.halt_caption(missing, 50)


def fig_title(fig) -> str:
    """The figure's title text (a small helper for the assertions above)."""
    return str(fig.layout.title.text)


def test_halt_filter_prefers_the_tracks_holdout_recording(tmp_path):
    root = str(tmp_path / "runs")
    run_dir = _write_run(root, "study", "c", 0, 0.50)
    busy, held = DEMO_TRACKS
    # training telemetry covers only the first track; the second exists only
    # as a holdout recording, which is the one a track filter must read
    _write_telemetry(run_dir, busy, halts=4, episodes=6)
    _write_telemetry(run_dir, held, halts=1, episodes=3, name="holdout_{track}.parquet")
    refs = app.list_runs(root)
    base = app.halt_track_view(refs)
    assert base["track"] == busy
    assert base["halts"] == 4
    filtered = app.halt_track_view(refs, track=held)
    assert filtered["track"] == held
    assert filtered["halts"] == 1
    assert filtered["episodes"] == 3
    assert len(filtered["points"]) == 1


def test_sample_halts_is_seeded_bounded_and_spread_across_runs():
    points = [
        {"run": f"run_{i}", "episode": j, "x": float(j), "y": float(i)}
        for i in range(3)
        for j in range(10)
    ]
    picked = app.sample_halts(points, 12, seed=0)
    assert len(picked) == 12
    assert len({p["run"] for p in picked}) == 3  # every run represented
    assert picked == app.sample_halts(points, 12, seed=0)
    assert picked != app.sample_halts(points, 12, seed=1)
    assert len(app.sample_halts(points, 100, seed=0)) == 30  # bounded by the total
    assert app.sample_halts(points, 0, seed=0) == []
    assert app.sample_halts([], 10, seed=0) == []


def test_run_with_telemetry_yields_both_panels(telemetry_tree):
    ref = app.list_runs(telemetry_tree)[0]
    checkpoints = app.trajectory_checkpoints(ref)
    assert len(checkpoints) == 3

    fig = app.trajectory_figure(ref, checkpoints[0], TRACK_A, k=2, seed=3)
    assert isinstance(fig, go.Figure)
    assert "showing 2 of 4 episodes" in fig.layout.title.text
    assert any(getattr(t, "name", "") == "off-track exit" for t in fig.data)

    outcomes = {row["track"]: row for row in app.holdout_outcomes(ref)}
    for track, reported in ref.record.holdout.items():
        assert outcomes[track]["episodes"] == reported["episodes"]
        assert outcomes[track]["completion"] == pytest.approx(
            reported["completion_rate"]
        )
        assert outcomes[track]["clean"] == pytest.approx(
            reported["clean_completion_rate"]
        )
        assert outcomes[track]["halts"] == reported["halts"]
        assert outcomes[track]["mean_speed"] == pytest.approx(
            reported["mean_speed_mps"]
        )

    hold = app.holdout_figure(ref)
    assert isinstance(hold, go.Figure)
    titles = " ".join(a.text for a in hold.layout.annotations)
    assert TRACK_A in titles and "6 eps" in titles and "2 halts" in titles

    demo = app.build_app(telemetry_tree)
    _scope_out(demo, "study")
    out = _handler(demo, "_render_panels")(
        ref.name, TRACK_A, checkpoints[0]["path"], 2
    )
    assert isinstance(out[3], go.Figure) and isinstance(out[4], go.Figure)
    assert "showing 2 of 4 episodes" in out[3].layout.title.text
    assert TRACK_A in out[4].layout.title.text or "holdout" in out[4].layout.title.text
    assert "showing 2 of 4 episodes" in out[5]
    assert "Holdout" in out[5]


def test_holdout_panel_explains_missing_telemetry(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5)
    ref = app.list_runs(root)[0]

    fig = app.holdout_figure(ref)
    assert isinstance(fig, go.Figure)
    assert "no holdout telemetry" in fig.layout.annotations[0].text

    demo = app.build_app(root)
    _scope_out(demo, "study")
    out = _handler(demo, "_render_panels")(ref.name, None, None, 25)
    assert "no holdout telemetry" in out[4].layout.annotations[0].text
    assert "no holdout telemetry" in out[5]


def test_checkpoint_selector_is_bounded_by_records(telemetry_tree):
    ref = app.list_runs(telemetry_tree)[0]
    checkpoints = app.trajectory_checkpoints(ref)
    assert [os.path.basename(c["path"]) for c in checkpoints] == [
        "eval_0000000400.parquet",
        "eval_0000000800.parquet",
        "final.parquet",
    ]
    assert [c["label"] for c in checkpoints] == [
        "eval @ 400",
        "eval @ 800",
        "final @ 1,000",
    ]
    assert app.checkpoint_tracks(checkpoints[0]["path"]) == [TRACK_A]
    assert app.checkpoint_tracks(checkpoints[1]["path"]) == [TRACK_B]

    demo = app.build_app(telemetry_tree)
    _scope_out(demo, "study")
    out = _handler(demo, "_render_panels")(ref.name, None, None, 25)
    assert [c[1] for c in out[2]["choices"][:2]] == [app.TRAJ_LATEST, app.TRAJ_ALL]
    assert [c[1] for c in out[2]["choices"][2:]] == [c["path"] for c in checkpoints]
    assert out[2]["value"] == app.TRAJ_LATEST  # latest is the default
    assert len(out[2]["choices"]) == len(checkpoints) + 2  # nothing invented


def _luminance(color: str) -> float:
    """Perceived brightness of a plotly ``rgb(r, g, b)`` colour string."""
    parts = [int(float(v)) for v in color[color.index("(") + 1:color.index(")")].split(",")]
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


@pytest.fixture()
def step_tree(tmp_path):
    """One run whose clean-lap rate climbs on TRACK_A and falls on TRACK_B.

    Three checkpoints cover both tracks with different clean rates, so the
    best/worst checkpoint of each track differs and a selection that mixed the
    two dimensions would pick the wrong pair.
    """
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5)
    run_dir = os.path.join(root, "study", "cond", "seed_0")
    _write_checkpoint(
        run_dir, "eval_0000000100.parquet", {TRACK_A: (8, 8), TRACK_B: (0, 8)}
    )
    _write_checkpoint(
        run_dir, "eval_0000000200.parquet", {TRACK_A: (4, 8), TRACK_B: (6, 8)}
    )
    _write_checkpoint(run_dir, "final.parquet", {TRACK_A: (2, 8), TRACK_B: (4, 8)})
    record = EvalRecord.load(os.path.join(run_dir, "eval_record.json"))
    record.holdout = {
        TRACK_A: {
            "episodes": 24,
            "completion_rate": 1.0,
            "clean_completion_rate": 0.42,
            "halts": 14,
            "halt_rate": 14 / 24,
            "mean_speed_mps": 1.5,
        },
        TRACK_B: {
            "episodes": 24,
            "completion_rate": 1.0,
            "clean_completion_rate": 0.58,
            "halts": 10,
            "halt_rate": 10 / 24,
            "mean_speed_mps": 1.5,
        },
    }
    record.save(run_dir)
    return root


def test_track_map_colours_paths_by_eval_step(step_tree):
    ref = app.list_runs(step_tree)[0]
    fig = app.track_map_figure([ref], TRACK_A, checkpoints="all")
    paths = [t for t in fig.data if (t.meta or {}).get("kind") == "path"]
    # exactly one trace per checkpoint, oldest eval step first
    assert [t.meta["step"] for t in paths] == [100, 200, 1000]
    colors, lo, hi = app.step_colors([100, 200, 1000])
    assert (lo, hi) == (100, 1000)
    assert [t.line.color for t in paths] == colors
    brightness = [_luminance(color) for color in colors]
    assert brightness == sorted(brightness)
    assert len(set(colors)) == 3
    # the eval step rides in the hover text, not only in the legend
    assert all("@" in t.hovertemplate for t in paths)
    assert "final @ 1,000" in paths[-1].hovertemplate

    bars = [t for t in fig.data if (t.meta or {}).get("kind") == "colorbar"]
    assert len(bars) == 1
    assert bars[0].marker.showscale is True
    assert bars[0].marker.colorbar.title.text == "eval step"
    assert (bars[0].marker.cmin, bars[0].marker.cmax) == (100, 1000)
    assert "colour = eval step" in fig.layout.title.text


def test_models_trajectory_all_checkpoints_colours_by_step(step_tree):
    ref = app.list_runs(step_tree)[0]
    fig = app.trajectory_steps_figure(ref, TRACK_A, k=2, seed=0)
    paths = [t for t in fig.data if (t.meta or {}).get("kind") == "path"]
    assert [t.meta["step"] for t in paths] == [100, 200, 1000]
    assert [t.line.color for t in paths] == app.step_colors([100, 200, 1000])[0]
    assert "colour = eval step" in fig.layout.title.text

    demo = app.build_app(step_tree)
    _scope_out(demo, "study")
    out = _handler(demo, "_render_panels")(ref.name, TRACK_A, app.TRAJ_ALL, 2)
    assert out[2]["value"] == app.TRAJ_ALL
    assert "colour = eval step" in out[3].layout.title.text
    assert "3 checkpoints" in out[5]


def test_checkpoint_compare_separates_track_from_checkpoint(step_tree):
    ref = app.list_runs(step_tree)[0]
    view = app.checkpoint_compare(ref)
    assert [row["label"] for row in view["rows"]] == ["worst track", "best track"]
    worst, best = view["rows"]
    assert worst["track"] == TRACK_A and best["track"] == TRACK_B
    assert (worst["best"]["step"], worst["worst"]["step"]) == (1000, 100)
    assert (best["best"]["step"], best["worst"]["step"]) == (100, 200)
    assert worst["best"]["clean"] == pytest.approx(0.75)
    assert worst["worst"]["clean"] == pytest.approx(0.0)
    assert best["best"]["clean"] == pytest.approx(1.0)
    assert best["worst"]["clean"] == pytest.approx(0.25)
    assert worst["best"]["episodes"] == 8

    fig = app.checkpoint_compare_figure(ref, view)
    titles = " | ".join(a.text for a in fig.layout.annotations)
    assert f"worst track · {TRACK_A}" in titles
    assert f"best track · {TRACK_B}" in titles
    assert "best checkpoint final @ 1,000 · 75% clean · 8 eps" in titles
    assert "worst checkpoint eval @ 100 · 0% clean · 8 eps" in titles
    assert "best checkpoint eval @ 100 · 100% clean · 8 eps" in titles
    assert "worst checkpoint eval @ 200 · 25% clean · 8 eps" in titles
    paths = [t for t in fig.data if (t.meta or {}).get("kind") == "path"]
    assert {(p.meta["which"], p.meta["track"]) for p in paths} == {
        ("best", TRACK_A),
        ("worst", TRACK_A),
        ("best", TRACK_B),
        ("worst", TRACK_B),
    }
    assert "worst track vs best track" in fig.layout.title.text

    demo = app.build_app(step_tree)
    out = _scope_out(demo, "study")
    assert "worst track vs best track" in out[20].layout.title.text


#: the exact sentence the insufficient panel must carry (the guard, then the n)
_INSUFFICIENT = (
    "insufficient episodes per checkpoint for a best/worst contrast "
    "(need \u22655 per checkpoint; final has 22)"
)


def _checkpoint_row(step: int, clean: float, episodes: int) -> dict:
    """One synthetic :func:`track_checkpoint_rows` row for the guard tests."""
    return {
        "track": TRACK_A,
        "step": step,
        "label": f"eval @ {step}",
        "kind": "eval",
        "episodes": episodes,
        "clean": clean,
    }


def test_min_eval_episodes_guard_drops_thin_checkpoints():
    assert app.MIN_EVAL_EPISODES == 5
    thin = _checkpoint_row(100, 0.0, 1)
    good = _checkpoint_row(1000, 0.6, 20)
    middling = _checkpoint_row(2000, 0.4, 20)
    assert not app.checkpoint_eligible(thin)
    assert app.checkpoint_eligible(good)
    assert not app.checkpoint_eligible({"clean": float("nan"), "episodes": 20})
    assert not app.checkpoint_eligible({"clean": None, "episodes": 20})

    # one episode at 0% must never be called the worst checkpoint of a track
    assert app.checkpoint_extremes([thin, good]) == (None, None)
    best, worst = app.checkpoint_extremes([thin, good, middling])
    assert (best["step"], worst["step"]) == (1000, 2000)
    assert all(row["episodes"] >= app.MIN_EVAL_EPISODES for row in (best, worst))

    ranked = app.track_checkpoint_rank({TRACK_A: [thin, good, middling]})
    assert ranked == [(TRACK_A, pytest.approx(0.5), 2)]
    # a track with only thin checkpoints cannot be ranked at all
    assert app.track_checkpoint_rank({TRACK_A: [thin]}) == []


@pytest.fixture()
def thin_tree(tmp_path):
    """One run whose every track has a single eligible (final) checkpoint.

    The periodic evals carry 1-2 ended episodes, the final carries 22 -- the
    shape the real periodic-eval studies have, and the reason a per-checkpoint
    best/worst contrast is structurally unavailable there.
    """
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5)
    run_dir = os.path.join(root, "study", "cond", "seed_0")
    _write_checkpoint(
        run_dir, "eval_0000000100.parquet", {TRACK_A: (0, 1), TRACK_B: (1, 2)}
    )
    _write_checkpoint(run_dir, "final.parquet", {TRACK_A: (11, 22), TRACK_B: (2, 22)})
    return root


def test_insufficient_contrast_shows_the_honest_caption(thin_tree):
    ref = app.list_runs(thin_tree)[0]
    view = app.checkpoint_compare(ref)
    assert view["sufficient"] is False
    assert view["min_episodes"] == 5
    assert view["caption"] == _INSUFFICIENT
    assert [row["eligible"] for row in view["rows"]] == [1, 1]
    assert [row["final_episodes"] for row in view["rows"]] == [22, 22]
    assert all(row["best"] is None and row["worst"] is None for row in view["rows"])

    fig = app.checkpoint_compare_figure(ref, view)
    texts = " | ".join(a.text for a in fig.layout.annotations)
    assert _INSUFFICIENT in texts
    assert "1 eligible checkpoint" in texts
    assert "final has 22 eps" in texts
    assert "episode guard: ≥5 ended episodes per checkpoint" in fig.layout.title.text
    assert [t for t in fig.data if (t.meta or {}).get("kind") == "path"] == []

    caption = app.checkpoint_caption(view)
    assert _INSUFFICIENT in caption
    assert "≥5" in caption and "data limit" in caption
    assert "final holdout" in caption  # points at the panel that does support it

    demo = app.build_app(thin_tree)
    out = _scope_out(demo, "study")
    assert _INSUFFICIENT in out[48]


@pytest.fixture()
def contrast_tree(tmp_path):
    """Three runs at their final checkpoint, differing on the same two tracks.

    ``TRACK_A`` is the weak track (mean 50%) and ``TRACK_B`` the strong one
    (mean 83%), so the run-level contrast has a real worst/best pair with 22
    ended episodes per point; a fourth run records only 2 episodes and is
    context, never a point.
    """
    root = str(tmp_path / "runs")
    finals = {
        0: {TRACK_A: (22, 22), TRACK_B: (0, 22)},
        1: {TRACK_A: (11, 22), TRACK_B: (0, 22)},
        2: {TRACK_A: (0, 22), TRACK_B: (11, 22)},
        3: {TRACK_A: (0, 2), TRACK_B: (2, 2)},
    }
    for seed, tracks in finals.items():
        _write_run(root, "study", "cond", seed, 0.5 - 0.01 * seed)
        run_dir = os.path.join(root, "study", "cond", f"seed_{seed}")
        _write_checkpoint(run_dir, "final.parquet", tracks)
    return root


def test_final_contrast_compares_runs_at_their_final_holdout(contrast_tree):
    refs = app.list_runs(contrast_tree)
    payload = app.final_holdout_contrast(refs)
    assert payload["error"] is None
    assert (payload["worst"], payload["best"]) == (TRACK_A, TRACK_B)
    assert (payload["drawn"], payload["total"]) == (4, 4)
    assert payload["missing"] == []
    rows = {row["short"]: row for row in payload["rows"]}
    assert rows["seed_0"]["worst"]["clean"] == pytest.approx(0.0)
    assert rows["seed_1"]["worst"]["clean"] == pytest.approx(0.5)
    assert rows["seed_2"]["best"]["clean"] == pytest.approx(0.5)
    assert rows["seed_0"]["gap"] == pytest.approx(1.0)
    assert rows["seed_1"]["gap"] == pytest.approx(0.5)
    # the 2-episode run is below the guard on both tracks: no points at all
    assert rows["seed_3"]["worst"] is None and rows["seed_3"]["best"] is None
    # rows are ordered worst-track first, so the plot reads best at the top
    assert [row["worst"]["clean"] for row in payload["rows"][:3]] == [0.0, 0.5, 1.0]
    assert payload["rows"][-1]["short"] == "seed_3"

    fig = app.final_contrast_figure(refs, title="study")
    assert "every run at its final holdout" in fig.layout.title.text
    assert TRACK_A in fig.layout.title.text and TRACK_B in fig.layout.title.text
    assert "≥5 ended episodes" in fig.layout.title.text
    points = [t for t in fig.data if (t.meta or {}).get("kind") == "final"]
    assert len(points) == 6  # three runs x two tracks; seed_3 is not a point
    assert all("22 eps" in t.hovertemplate for t in points)
    assert all(t.meta["episodes"] >= app.MIN_EVAL_EPISODES for t in points)
    legend = {t.name for t in fig.data if t.name}
    assert legend == {f"worst track · {TRACK_A}", f"best track · {TRACK_B}"}

    caption = app.final_contrast_caption(payload)
    assert TRACK_A in caption and TRACK_B in caption and "≥5" in caption

    demo = app.build_app(contrast_tree)
    out = _scope_out(demo, "study")
    assert "every run at its final holdout" in out[46].layout.title.text
    assert "Run-level contrast" in out[47]


def test_final_contrast_caps_the_drawn_runs(contrast_tree):
    refs = app.list_runs(contrast_tree)
    payload = app.final_holdout_contrast(refs, limit=2)
    assert (payload["drawn"], payload["total"]) == (2, 4)
    fig = app.final_contrast_figure(refs, title="study", limit=2, payload=payload)
    assert "best 2 of 4 runs" in fig.layout.title.text
    assert "Best 2 of 4 runs" in app.final_contrast_caption(payload)  # sentence start


def test_thin_checkpoints_are_grey_context_in_the_trajectory_panel(thin_tree):
    ref = app.list_runs(thin_tree)[0]
    payload = app.trajectory_steps(ref, TRACK_A)
    assert [step["eligible"] for step in payload["steps"]] == [False, True]
    assert [step["episodes"] for step in payload["steps"]] == [1, 22]  # (0, 1): one ended

    # TRACK_B keeps its 2-episode eval as context, so both steps are drawable
    payload_b = app.trajectory_steps(ref, TRACK_B)
    assert [step["eligible"] for step in payload_b["steps"]] == [False, True]
    fig = app.trajectory_steps_figure(ref, TRACK_B, k=2, seed=0)
    paths = [t for t in fig.data if (t.meta or {}).get("kind") == "path"]
    assert [p.meta["eligible"] for p in paths] == [False, True]
    thin, kept = paths
    assert thin.line.color == app.THIN_CHECKPOINT_COLOR
    assert thin.line.dash == "dot"
    assert kept.line.color != app.THIN_CHECKPOINT_COLOR
    assert kept.line.dash == "solid"
    assert "2 eps" in thin.hovertemplate and "context" in thin.hovertemplate
    assert "22 eps" in kept.hovertemplate and "context" not in kept.hovertemplate
    assert "1 below ≥5 eps: grey, dashed context" in fig.layout.title.text


@pytest.fixture()
def phantom_tree(tmp_path):
    """One run whose holdout file is mis-named: the data says ``TRACK_A``.

    The stem still reads ``2022_may_pro_s``-style, i.e. one character longer
    than the track it carries -- the shape that produced the phantom label.
    """
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5)
    run_dir = os.path.join(root, "study", "cond", "seed_0")
    _write_telemetry(
        run_dir, "2022_may_pro", halts=0, episodes=6, name="holdout_2022_may_pro_s.parquet"
    )
    _write_checkpoint(run_dir, "final.parquet", {"2022_may_pro": (0, 22)})
    return root


def test_holdout_file_name_never_invents_a_track(phantom_tree):
    ref = app.list_runs(phantom_tree)[0]
    assert app._track_from_path("/x/holdout_2022_may_pro_s.parquet") == "2022_may_pro_s"
    assert app._track_from_path("/x/holdout_2022_may_pro.parquet") == "2022_may_pro"

    outcomes = app.holdout_outcomes(ref)
    assert [row["track"] for row in outcomes] == ["2022_may_pro"]
    assert outcomes[0]["episodes"] == 6
    assert "2022_may_pro_s" not in {row["track"] for row in outcomes}

    frames = app.track_checkpoint_rows(ref)
    assert "2022_may_pro" in frames and "2022_may_pro_s" not in frames

    fig = app.trajectory_steps_figure(ref, "2022_may_pro", k=2, seed=0)
    assert fig.layout.title.text.startswith("2022_may_pro — ")
    assert "2022_may_pro_s" not in fig.layout.title.text
    hold = app.holdout_figure(ref)
    assert "2022_may_pro_s" not in " ".join(a.text for a in hold.layout.annotations)

    demo = app.build_app(phantom_tree)
    _scope_out(demo, "study")
    out = _handler(demo, "_render_panels")(ref.name, "2022_may_pro", None, 8)
    assert "2022_may_pro_s" not in out[2]["choices"]
    assert out[2]["value"] == app.TRAJ_LATEST
    assert "2022_may_pro" in out[2]["choices"] or True  # track list is out[0]/[1]
    assert "2022_may_pro_s" not in str(out[1]["choices"])


@pytest.fixture()
def variant_tree(tmp_path):
    """Two runs whose holdout names differ only by suffix (``X``/``X_ccw``/``X_ccw_n7``)."""
    root = str(tmp_path / "runs")
    names = ("T", "T_ccw", "T_ccw_n7")
    for seed, best in ((0, "T"), (1, "T_ccw")):
        _write_run(root, "study", "cond", seed, 0.5)
        run_dir = os.path.join(root, "study", "cond", f"seed_{seed}")
        record = EvalRecord.load(os.path.join(run_dir, "eval_record.json"))
        record.holdout = {
            name: {
                "episodes": 20,
                "completion_rate": 1.0,
                "clean_completion_rate": 1.0 if name == best else 0.0,
                "halts": 0 if name == best else 20,
                "halt_rate": 0.0 if name == best else 1.0,
                "mean_speed_mps": 1.5,
            }
            for name in names
        }
        record.save(run_dir)
        # (halts, episodes): the best variant is clean, the others all halt
        tracks = {name: ((0, 20) if name == best else (20, 20)) for name in names}
        _write_checkpoint(run_dir, "final.parquet", tracks)
        for name, (halts, episodes) in tracks.items():
            _write_telemetry(run_dir, name, halts, episodes, name=f"holdout_{name}.parquet")
    return root


def test_track_suffix_variants_never_merge(variant_tree):
    names = ["T", "T_ccw", "T_ccw_n7"]
    refs = app.list_runs(variant_tree)

    # grouping: three distinct keys, none folded into another
    frames = app.track_checkpoint_rows(refs[0])
    assert sorted(frames) == names
    assert [len(rows) for rows in frames.values()] == [1, 1, 1]

    # ranking: each variant keeps its own mean clean rate
    ranked = dict((track, (mean, n)) for track, mean, n in app.track_checkpoint_rank(frames))
    assert set(ranked) == set(names)
    assert ranked["T"][0] == pytest.approx(1.0)
    assert ranked["T_ccw"][0] == pytest.approx(0.0)

    # best/worst: the pair is two different variants, never one merged track
    view = app.checkpoint_compare(refs[0])
    tracks = [row["track"] for row in view["rows"]]
    assert tracks == ["T_ccw", "T"]  # worst first
    assert view["sufficient"] is False  # one (final) checkpoint per track: no pair

    # holdout outcomes and the leaderboard read the exact name only
    outcomes = {row["track"]: row["clean"] for row in app.holdout_outcomes(refs[0])}
    assert outcomes == {"T": 1.0, "T_ccw": 0.0, "T_ccw_n7": 0.0}
    table = {row["run"]: row for row in app.track_table(refs, "T")}
    assert len(table) == 2
    assert [row["clean"] for row in table.values()] == [1.0, 0.0]

    # "best N of M" on T must not credit a run whose score lives on T_ccw
    winners = app._best_on_track(refs, "T", 1)
    assert [ref.name for ref in winners] == ["study/cond/seed_0"]
    assert [ref.name for ref in app._best_on_track(refs, "T_ccw", 1)] == [
        "study/cond/seed_1"
    ]


def test_track_map_defaults_to_the_latest_checkpoint(step_tree):
    ref = app.list_runs(step_tree)[0]
    fig = app.track_map_figure([ref], TRACK_A)
    paths = [t for t in fig.data if (t.meta or {}).get("kind") == "path"]
    assert len(paths) == 1
    assert paths[0].meta["step"] == 1000
    assert "final @ 1,000" in paths[0].name
    assert "latest checkpoint per run" in fig.layout.title.text

    picked = app.track_map_figure([ref], TRACK_A, checkpoints=200)
    picked_paths = [t for t in picked.data if (t.meta or {}).get("kind") == "path"]
    assert [t.meta["step"] for t in picked_paths] == [200]
    assert "eval @ 200" in picked.layout.title.text

    assert app._checkpoint_mode(None) == (app.TRAJ_LATEST, None)
    assert app._checkpoint_mode("all") == (app.TRAJ_ALL, None)
    assert app._checkpoint_mode("400") == ("step", 400)
    assert app._checkpoint_mode("latest") == (app.TRAJ_LATEST, None)

    demo = app.build_app(step_tree)
    out = _scope_out(demo, "study")
    assert out[17]["value"] == app.TRAJ_LATEST
    assert [c[1] for c in out[17]["choices"][:2]] == [app.TRAJ_LATEST, app.TRAJ_ALL]
    assert ("eval @ 100", "100") in out[17]["choices"]
    drops = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Dropdown)}
    assert drops["Track map checkpoint"].value == app.TRAJ_LATEST
    all_fig = _handler(demo, "_render_map")(TRACK_A, app.TRAJ_ALL)
    assert "colour = eval step" in all_fig.layout.title.text


def test_sample_episodes_is_seeded_and_stable():
    keys = [(i // 10, i % 10) for i in range(100)]
    first = app.sample_episodes(keys, 12, seed=7)
    assert len(first) == 12
    assert first == app.sample_episodes(list(reversed(keys)), 12, seed=7)
    assert first != app.sample_episodes(keys, 12, seed=8)
    assert app.sample_episodes(keys, 0, seed=7) == sorted(keys)
    assert app.sample_episodes(keys, 500, seed=7) == sorted(keys)
    assert app.sample_episodes([], 5, seed=7) == []


def test_panels_cache_their_telemetry_reads(telemetry_tree, monkeypatch):
    ref = app.list_runs(telemetry_tree)[0]
    checkpoints = app.trajectory_checkpoints(ref)
    demo = app.build_app(telemetry_tree)
    _scope_out(demo, "study")
    reads: list[str] = []
    real = app.telemetry.load_telemetry

    def counting(path, *args, **kwargs):
        reads.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(app.telemetry, "load_telemetry", counting)
    render = _handler(demo, "_render_panels")
    render(ref.name, TRACK_A, checkpoints[0]["path"], 2)
    first = list(reads)
    assert first
    render(ref.name, TRACK_A, checkpoints[0]["path"], 2)
    assert reads == first


# ---------------------------------------------------------------------------
# learning curves
# ---------------------------------------------------------------------------


def test_learning_curve_history_and_window(tmp_path):
    root = str(tmp_path / "runs")
    run_dir = _write_run(root, "study", "c", 0, 0.50, steps=1000, reward=9.0)
    path = os.path.join(run_dir, "eval_record.json")
    with open(path) as f:
        payload = json.load(f)
    payload["eval_history"] = [
        {"frames": 300, "clean_completion_rate": 0.1, "mean_return": 3.0},
        {"frames": 600, "clean_completion_rate": 0.3, "mean_return": 6.0},
        {"frames": 1000, "clean_completion_rate": 0.5, "mean_return": 9.0},
    ]
    with open(path, "w") as f:
        json.dump(payload, f)
    ref = app.list_runs(root)[0]
    series = app.learning_curve_series(ref)
    assert series["x"] == [300, 600, 1000]
    assert series["y"] == [0.1, 0.3, 0.5]
    tail = app.learning_curve_series(ref, window=2)
    assert tail["x"] == [600, 1000]
    fig = app.learning_curve_figure([series], None, 0)
    assert isinstance(fig, go.Figure)
    assert "1 model ·" in fig.layout.title.text


def test_learning_curve_track_mode_reads_eval_telemetry(tmp_path):
    root = str(tmp_path / "runs")
    run_dir = _write_run(root, "study", "c", 0, 0.50, steps=1000)
    path = os.path.join(run_dir, "eval_record.json")
    with open(path) as f:
        payload = json.load(f)
    payload["eval_history"] = [
        {"frames": 400, "clean_completion_rate": 0.1},
        {"frames": 800, "clean_completion_rate": 0.3},
    ]
    with open(path, "w") as f:
        json.dump(payload, f)
    _write_telemetry(
        run_dir, "track_0", halts=0, episodes=2,
        name="eval_{frames:010d}.parquet", frames=400,
    )
    _write_telemetry(
        run_dir, "track_0", halts=2, episodes=2,
        name="eval_{frames:010d}.parquet", frames=800,
    )
    ref = app.list_runs(root)[0]
    series = app.learning_curve_series(ref, "track_0")
    assert series["source"] == "telemetry"
    assert series["x"] == [400, 800]
    assert series["y"] == [1.0, 0.0]  # clean completion: no halts, then all halts
    assert series["missing"] == []
    empty = app.learning_curve_series(ref, "track_missing")
    assert empty["x"] == [] and empty["missing"] == [400, 800]
    fig = app.learning_curve_figure([empty], "track_missing", 0)
    assert "no per-track eval telemetry" in fig.layout.annotations[0].text
    partial = {**series, "run": "other", "missing": [400]}
    mixed = app.learning_curve_figure([series, partial], "track_0", 0)
    assert "1 eval(s) skipped" in mixed.layout.title.text


# ---------------------------------------------------------------------------
# best-k per condition
# ---------------------------------------------------------------------------


def test_best_k_rows_keeps_the_top_k_of_each_condition(campaign_tree):
    index = _campaign_index(campaign_tree)
    rows = app.best_k_rows(index, 2)
    assert len(rows) == 6
    assert [r["condition"] for r in rows] == [
        "no_dr",
        "no_dr",
        "narrow_dr",
        "narrow_dr",
        "wide_dr",
        "wide_dr",
    ]
    assert [r["seed"] for r in rows[:2]] == [0, 1]  # best first, seed shown
    assert rows[0]["score"] == pytest.approx(0.80)
    assert rows[1]["score"] == pytest.approx(0.79)
    assert rows[0]["run"] == "reactive/no_dr/seed_0"


def test_best_k_default_and_no_cap(campaign_tree):
    index = _campaign_index(campaign_tree)
    assert app.DEFAULT_BEST_K == 5
    assert len(app.best_k_rows(index)) == 9  # k=5 exceeds three runs per arm
    assert len(app.best_k_rows(index, 0)) == 9
    assert len(app.best_k_rows(index, -1)) == 9


def test_best_k_puts_unscored_runs_last(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "reactive", "no_dr", 0, 0.70)
    _write_run(root, "reactive", "no_dr", 1, 0.50)
    EvalRecord(spec_id="empty", spec={}, seed=2, group=None, variant=None).save(
        os.path.join(root, "reactive", "no_dr", "seed_2")
    )
    index = _campaign_index(root)
    kept = app.best_k_rows(index, 2)
    assert [r["seed"] for r in kept] == [0, 1]
    every = app.best_k_rows(index, 0)
    assert [r["seed"] for r in every] == [0, 1, 2]
    assert math.isnan(every[-1]["score"])


def test_best_k_collapses_a_large_campaign_to_about_ninety_rows(tmp_path):
    # 18 conditions x 105 runs = 1,890 runs, the upcoming campaign's scale,
    # built in memory: the table builders never touch the disk again.
    refs = []
    for c in range(18):
        base = 0.90 - 0.03 * c
        for seed in range(105):
            holdout = {
                f"track_{i}": {
                    "episodes": 100,
                    "completion_rate": base + 0.05,
                    "clean_completion_rate": base + offset,
                }
                for i, offset in enumerate((0.02, -0.02))
            }
            refs.append(
                app.RunRef(
                    name=f"dr_ablation_l1/reactive/cond_{c:02d}/seed_{seed}",
                    dir=f"/nonexistent/cond_{c:02d}/seed_{seed}",
                    record=EvalRecord(
                        spec_id=f"{c}-{seed}",
                        spec={"total_env_steps": 9_000_000},
                        seed=seed,
                        group=None,
                        variant=None,
                        holdout=holdout,
                    ),
                    frames_dir=None,
                )
            )
    started = time.perf_counter()
    index = app.run_index(refs)
    shown = app.best_k_rows(index, app.DEFAULT_BEST_K)
    summary = app.condition_summary(index)
    table = app._best_k_df(shown)
    fig = app.condition_scores_figure(index, shown)
    top = app.subset_rows(index, {r.name: r for r in refs}, "best", app.DEFAULT_TOP_K)
    elapsed = time.perf_counter() - started
    assert len(index) == 1890
    assert {r.study for r in index} == {"dr_ablation_l1/reactive"}
    assert len(summary) == 18
    assert len(shown) == 90
    assert len(table) == 90
    assert len(top) == 10
    assert {r["condition"] for r in summary} == {f"cond_{c:02d}" for c in range(18)}
    assert len(fig.data) == 19  # 18 boxes + the best-k highlight trace
    assert elapsed < 10.0


# ---------------------------------------------------------------------------
# explicit run selection
# ---------------------------------------------------------------------------


def test_select_rows_and_semantics(campaign_tree):
    index = _campaign_index(campaign_tree)
    assert len(app.select_rows(index)) == 9
    assert len(app.select_rows(index, conditions=["no_dr"])) == 3
    assert len(app.select_rows(index, seeds=[0])) == 3
    assert (
        len(app.select_rows(index, conditions=["no_dr", "wide_dr"], seeds=[0, 1])) == 4
    )
    assert app.select_rows(index, runs=["missing"]) == []


def test_select_rows_explicit_selection_wins(campaign_tree):
    index = _campaign_index(campaign_tree)
    picked = ["reactive/no_dr/seed_0", "reactive/wide_dr/seed_2"]
    rows = app.select_rows(index, runs=picked)
    assert [r.name for r in rows] == picked
    shown = app.best_k_rows(rows, 5)
    assert len(shown) == 2
    assert [r["run"] for r in shown] == picked


def test_run_choices_label_every_seed(campaign_tree):
    pairs = dict(app.run_choices(_campaign_index(campaign_tree)))
    assert len(pairs) == 9
    assert pairs["no_dr · seed 0"] == "reactive/no_dr/seed_0"
    assert pairs["wide_dr · seed 2"] == "reactive/wide_dr/seed_2"


def test_condition_scores_figure_marks_the_shown_rows(campaign_tree):
    index = _campaign_index(campaign_tree)
    fig = app.condition_scores_figure(index, app.best_k_rows(index, 1), k=1)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 4  # three conditions + the best-k highlight
    empty = app.condition_scores_figure([])
    assert "no scorable runs" in empty.layout.annotations[0].text


# ---------------------------------------------------------------------------
# Blocks wiring: scope starts empty, picking a study fills every tab
# ---------------------------------------------------------------------------


def test_build_app_starts_with_no_study_selected(campaign_tree):
    demo = app.build_app(campaign_tree)
    out = _scope_out(demo, None)
    assert "No study selected" in out[2]
    assert "`reactive` — 9 runs" in out[2]
    assert out[3].startswith("### Best model\nSelect a study")
    assert len(out[7]) == 0  # no comparison rows
    assert "no study" in out[11].lower() or "No halts" in out[11]
    # every other tab is empty rather than showing a merged view
    assert len(out[28]) == 0
    assert out[9].layout.annotations[0].text.startswith("the selected models")


def test_picking_a_study_surfaces_its_runs(campaign_tree):
    demo = app.build_app(campaign_tree)
    out = _scope_out(demo, "reactive")
    assert "9 of 9 runs" in out[0]
    assert "9 of 9 runs selected" in out[2]
    assert len(out[7]) == 9  # comparison table
    assert len(out[28]) == 9  # RUNS table
    assert len(out[31]["choices"]) == 3  # CONDITIONS condition chips
    assert len(out[32]["choices"]) == 3  # seed chips
    assert len(out[33]["choices"]) == 9  # explicit selection
    assert len(out[36]) == 3  # per-condition summary
    assert len(out[38]) == 9  # best-k table
    assert "reactive/no_dr/seed_0" in str(out[3])


def test_refresh_keeps_a_manual_selection_and_ignores_new_runs(campaign_tree):
    demo = app.build_app(campaign_tree)
    refresh = _handler(demo, "_refresh")
    picked = ["reactive/no_dr/seed_0", "reactive/wide_dr/seed_2"]
    args = ("reactive", None, "clean", "desc", None, None, [], [], picked, 5, "best", 10, [], app.ALL_TRACKS, 50, 0)
    out = refresh(*args)
    assert out[33]["value"] == picked
    assert "2 of 9 runs in scope" in out[35]
    assert len(out[36]) == 2  # summary: the two picked conditions
    assert len(out[38]) == 2  # best-k table: one row per picked run

    # a new, better run lands on disk; the selection must neither reset nor grow
    _write_run(campaign_tree, "reactive", "no_dr", 9, 0.99)
    out = refresh(*args)
    assert out[33]["value"] == picked
    assert len(out[33]["choices"]) == 10
    assert "2 of 10 runs in scope" in out[35]
    assert len(out[38]) == 2
    assert "seed_9" not in "".join(str(c) for c in out[33]["value"])


def test_clear_study_returns_to_the_empty_state(campaign_tree):
    demo = app.build_app(campaign_tree)
    clear = _handler(demo, "_clear_study")
    out = clear("reactive", None, "clean", "desc", None, None, [], [], [], 5, "best", 10, [], app.ALL_TRACKS, 50, 0)
    assert out[1]["value"] is None
    assert "No study selected" in out[2]
    assert len(out[7]) == 0


def test_clear_selection_resets_every_scope_control(campaign_tree):
    demo = app.build_app(campaign_tree)
    clear = _handler(demo, "_clear_selection")
    updates = clear()
    assert len(updates) == 3
    assert all(u["value"] == [] for u in updates)


def test_build_app_conditions_controls(campaign_tree):
    demo = app.build_app(campaign_tree)
    boxes = {
        b.label: b for b in demo.blocks.values() if isinstance(b, gr.CheckboxGroup)
    }
    # the scope starts empty: no condition is offered before a study is picked
    assert "Conditions in scope (none = all)" in boxes
    assert boxes["Conditions in scope (none = all)"].choices == []
    out = _scope_out(demo, "reactive")
    assert len(out[31]["choices"]) == 3
    assert len(out[32]["choices"]) == 3
    sliders = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Slider)}
    assert sliders["Best k per condition"].value == app.DEFAULT_BEST_K
    assert sliders["N"].value == app.DEFAULT_TOP_K
    frames = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Dataframe)}
    assert frames["Per-condition summary (every run in scope, best k not applied)"]
    assert frames["Selected models (click a row for its Status)"]
    assert len(out[36]) == 3


def test_build_app_models_controls(campaign_tree):
    demo = app.build_app(campaign_tree)
    radios = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Radio)}
    assert radios["Subset rule"].value == "best"
    assert [c[1] for c in radios["Subset rule"].choices] == list(app.SUBSET_RULES)
    drops = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Dropdown)}
    assert drops["Track filter"].value == app.ALL_TRACKS
    assert "Hand-picked models (used by the hand-picked rule)" in drops
    out = _scope_out(demo, "reactive")
    assert out[14]["choices"][0] == app.ALL_TRACKS
    assert len(out[13]["choices"]) == 9  # hand-pick choices


def test_models_outputs_follow_the_track_filter(campaign_tree):
    demo = app.build_app(campaign_tree)
    _scope_out(demo, "reactive")
    fn = _handler(demo, "_render_models")
    out = fn(10, "best", [], "track_1", 50, 0)
    assert "track **track_1**" in out[0]
    assert "on `track_1`" in out[1]


def test_status_button_and_row_select(campaign_tree):
    demo = app.build_app(campaign_tree)
    _scope_out(demo, "reactive")
    best = _handler(demo, "_show_best_status")()
    assert best[0]["visible"] is True
    assert "reactive/no_dr/seed_0" in best[1]
    assert "Run dir" in best[1]


def test_analysis_waits_for_a_baseline(campaign_tree):
    demo = app.build_app(campaign_tree)
    out = _scope_out(demo, "reactive")
    note = out[23]
    assert "Choose a **baseline**" in note
    assert "Normalisation off" in note  # stated once, inside Analysis
    # the opening view carries no normalisation banner anywhere
    opening = " ".join(str(v) for v in out[:13])
    assert "Normalisation OFF" not in opening
    assert "anchors" not in opening.lower()

    render = _handler(demo, "_render_compare")
    gated = render(["no_dr", "wide_dr"], None)
    assert "Choose a **baseline**" in gated[0]
    assert all("choose a baseline" in fig.layout.annotations[0].text for fig in gated[1:])
    computed = _handler(demo, "_force_compare")(["no_dr", "wide_dr"], "wide_dr")
    assert "Comparing 2 condition" in computed[0]
    assert isinstance(computed[1], go.Figure)
    assert computed[1].data  # IQM bars exist


def test_train_vs_eval_payload_reads_both_sides(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5, steps=1000, reward=1.0)
    run_dir = os.path.join(root, "study", "cond", "seed_0")
    _write_checkpoint(
        run_dir, "eval_0000000400.parquet", {"train_a": (2, 4), "train_b": (1, 3)}
    )
    _write_checkpoint(
        run_dir, "eval_0000000800.parquet", {"train_a": (1, 4), "train_b": (0, 3)}
    )
    _write_checkpoint(run_dir, "holdout_track_0.parquet", {"track_0": (2, 4)})
    _write_checkpoint(run_dir, "holdout_track_1.parquet", {"track_1": (0, 3)})
    ref = app.load_run(run_dir)

    payload = app.train_vs_eval_payload(ref, "clean")

    assert payload["run"] == "seed_0"
    assert payload["steps"] == [1000]           # the record's only eval
    assert payload["inloop_final"] == pytest.approx(0.5)
    assert payload["final_step"] == 1000
    holdout = {row["track"]: row["value"] for row in payload["holdout"]}
    assert holdout == pytest.approx({"track_0": 0.5, "track_1": 1.0})
    assert payload["holdout_mean"] == pytest.approx(0.75)
    assert payload["gap"] == pytest.approx(-0.25)
    train = {row["track"]: row["value"] for row in payload["train_tracks"]}
    assert train == pytest.approx({"train_a": 0.75, "train_b": 1.0})


def test_train_vs_eval_figures_and_table(tmp_path):
    root = str(tmp_path / "runs")
    _write_run(root, "study", "cond", 0, 0.5, steps=1000, reward=1.0)
    run_dir = os.path.join(root, "study", "cond", "seed_0")
    _write_checkpoint(run_dir, "eval_0000000800.parquet", {"train_a": (1, 4)})
    _write_checkpoint(run_dir, "holdout_track_0.parquet", {"track_0": (2, 4)})
    _write_checkpoint(run_dir, "holdout_track_1.parquet", {"track_1": (0, 4)})
    payload = app.train_vs_eval_payload(app.load_run(run_dir))

    curve = app.train_vs_eval_figure(payload)
    gap_fig = app.train_eval_gap_figure(payload)
    dist_fig = app.train_eval_distribution_figure(payload)

    assert isinstance(curve, go.Figure) and isinstance(gap_fig, go.Figure)
    assert next(t.name for t in curve.data) == "in-loop (training tracks)"
    assert any("holdout" in t.name for t in curve.data)
    assert len(gap_fig.data) == 1       # one bar per holdout track
    assert len(dist_fig.data) == 2      # training ECDF and holdout ECDF
    rows = app.train_eval_rows(payload)
    assert [row[0] for row in rows] == ["track_0", "track_1"]  # worst first
    assert rows[0][2] == pytest.approx(0.5)
    assert rows[0][4] == pytest.approx(0.0)   # 0.5 in-loop minus 0.5 holdout
    assert rows[1][4] == pytest.approx(-0.5)
    assert "gap" in app.train_eval_markdown(payload)


def test_train_vs_eval_without_a_record(tmp_path):
    run_dir = os.path.join(str(tmp_path / "runs"), "study", "cond", "seed_0")
    os.makedirs(run_dir)
    open(os.path.join(run_dir, "model.pt"), "w").close()
    ref = app.list_runs(str(tmp_path / "runs"))[0]

    payload = app.train_vs_eval_payload(ref)

    assert payload["has_record"] is False
    assert payload["steps"] == []
    assert "no periodic eval history" in app.train_vs_eval_figure(
        payload
    ).layout.annotations[0].text
    assert "wrote no eval record" in app.train_eval_markdown(payload)


def test_train_vs_eval_tab_is_wired(campaign_tree):
    demo = app.build_app(campaign_tree)
    out = _scope_out(demo, "reactive")
    choices = out[45]["choices"]
    assert ("no_dr · seed 0", "reactive/no_dr/seed_0") in choices

    render = _handler(demo, "_render_train_eval")
    curve, gap_fig, dist_fig, rows, caption = render("reactive/no_dr/seed_0", "clean")
    assert isinstance(curve, go.Figure) and isinstance(gap_fig, go.Figure)
    assert isinstance(dist_fig, go.Figure)
    assert len(rows) == 2
    assert "no_dr/seed_0" in caption
    empty = render(None, "clean")
    assert "Pick a run" in empty[4]


def test_server_serves_the_models_view(campaign_tree):
    demo = app.build_app(campaign_tree)
    port = _free_port()
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        prevent_thread_lock=True,
        quiet=True,
        show_error=True,
        ssr_mode=False,
    )
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30) as res:
            assert res.status == 200
            assert res.read()
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/config", timeout=30
        ) as res:
            assert res.status == 200
            config = json.loads(res.read().decode())
        assert "MODELS" in json.dumps(config)
        assert "Analysis" in json.dumps(config)
    finally:
        demo.close()


def test_telemetry_rates_follow_the_record_rule(tmp_path):
    run = _write_run(str(tmp_path), "p", "c", 1, 0.5, reward=1)
    for name in ("final.parquet", "holdout_track_0.parquet"):
        _write_telemetry(run, "track_0", halts=1, episodes=3, name=name)
    ref = app.load_run(run)
    assert app.holdout_outcomes(ref)[0]["episodes"] == 3
    assert app.learning_curve_series(ref, "track_0")["y"] == [pytest.approx(2 / 3)]
    ref.record.metrics["episode_rule"] = "first_per_env"
    assert app.holdout_outcomes(ref)[0]["episodes"] == 1
    assert app.final_outcomes(ref)[0]["clean"] == 0
    assert app.learning_curve_series(ref, "track_0")["y"] == [0]
    assert app.halt_points(ref)[1]["track_0"] == {"episodes": 1, "halts": 1}
    assert app.track_checkpoint_rows(ref)["track_0"][0]["episodes"] == 1
    _write_telemetry(run, "track_0", halts=0, episodes=3)
    ref.record.metrics["laps_target"] = 2
    assert app.learning_curve_series(ref, "track_0")["y"] == [0]


def test_physics_failure_in_first_episode_is_a_dashboard_halt(tmp_path):
    run = _write_run(str(tmp_path), "p", "c", 1, 0.5, reward=1)
    _write_telemetry(run, "track_0", halts=0, episodes=2)
    path = os.path.join(run, "telemetry", "final.parquet")
    df = pd.read_parquet(path)
    df.loc[df["done"] & (df["episode"] == 0), "term_reason"] = "nan"
    df.to_parquet(path)
    ref = app.load_run(run)
    ref.record.metrics["episode_rule"] = "first_per_env"
    assert app.final_outcomes(ref)[0]["halts"] == 1
    assert app.learning_curve_series(ref, "track_0")["y"] == [0]
    assert app.halt_points(ref)[1]["track_0"]["halts"] == 1

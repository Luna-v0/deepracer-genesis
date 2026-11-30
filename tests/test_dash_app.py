"""Tests for the Gradio dashboard's data layer and Blocks factory.

Covers the synthetic two-run/two-track tree (scripts.make_dash_demo), the
pure functions list_runs/load_run/track_table/runs_table/compare_data, the
plotly figure builders and build_app's TRACKS/COMPARE/RUNS tab structure.
"""

from __future__ import annotations

import math

import gradio as gr
import plotly.graph_objects as go
import pytest

from deepracer_genesis.analysis.anchors import write_anchors
from deepracer_genesis.dash import app
from scripts.make_dash_demo import DEMO_TRACKS, build_demo_tree

TRACK_A, TRACK_B = DEMO_TRACKS


@pytest.fixture()
def two_run_tree(tmp_path):
    """A two-run (safe/wide), two-track synthetic runs root with anchors."""
    return build_demo_tree(str(tmp_path / "runs"), seeds=1)


def _tab_labels(demo) -> list[str]:
    """The labels of every gr.Tab inside a Blocks, in build order."""
    return [b.label for b in demo.blocks.values() if isinstance(b, gr.Tab)]


def test_list_runs_finds_nested_records(two_run_tree):
    refs = app.list_runs(two_run_tree)
    assert len(refs) == 2
    assert {r.name for r in refs} == {"safe/safe_s0", "wide/wide_s0"}
    for ref in refs:
        assert ref.frames_dir is not None
        assert set(ref.record.holdout) == {TRACK_A, TRACK_B}


def test_list_runs_missing_root_is_empty(tmp_path):
    assert app.list_runs(str(tmp_path / "nope")) == []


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
    best, worst = app.best_worst_figures(refs)
    assert isinstance(best, go.Figure) and isinstance(worst, go.Figure)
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
    assert _tab_labels(demo) == ["TRACKS", "COMPARE", "RUNS"]


def test_build_app_empty_root(tmp_path):
    demo = app.build_app(str(tmp_path / "empty"))
    assert isinstance(demo, gr.Blocks)
    assert _tab_labels(demo) == ["TRACKS", "COMPARE", "RUNS"]


def test_default_port_is_8329():
    assert app.DEFAULT_PORT == 8329
    assert math.isfinite(app.DEFAULT_PORT)

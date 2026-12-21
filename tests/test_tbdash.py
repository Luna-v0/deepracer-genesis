"""Tests for the per-track TensorBoard dashboard layer (GPU-free slice).

Builds synthetic EvalRecords + telemetry parquet tables for two real catalog
tracks, writes dashboards (batch + incremental per-eval), and reads the event
files back with TensorBoard's own EventAccumulator: scalar tags per track,
text leaderboards, PNG image events (plotly/kaleido), the new ``aggregate/*``
tags, the on-disk interactive HTML track pages and the ``links/plots`` card.
"""

import copy
import dataclasses
import io
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from deepracer_genesis.analysis import tbdash
from deepracer_genesis.analysis.anchors import write_anchors
from deepracer_genesis.experiment.evaluator import EvalRecord

TRACK_A = "reinvent_base"
TRACK_B = "reInvent2019_track"
TRACKS = (TRACK_A, TRACK_B)

#: per-run holdout tables; scores chosen so A beats B and R1 beats R2
HOLDOUT = {
    "R1": {
        TRACK_A: {"episodes": 540, "completion_rate": 0.95,
                  "clean_completion_rate": 0.90, "halt_rate": 0.05,
                  "halts": 27, "mean_speed_mps": 2.6, "mean_progress_m": 16.2},
        TRACK_B: {"episodes": 550, "completion_rate": 0.75,
                  "clean_completion_rate": 0.65, "halt_rate": 0.18,
                  "halts": 99, "mean_speed_mps": 2.1, "mean_progress_m": 12.0},
    },
    "R2": {
        TRACK_A: {"episodes": 540, "completion_rate": 0.60,
                  "clean_completion_rate": 0.54, "halt_rate": 0.10,
                  "halts": 54, "mean_speed_mps": 2.2, "mean_progress_m": 13.0},
        TRACK_B: {"episodes": 550, "completion_rate": 0.45,
                  "clean_completion_rate": 0.39, "halt_rate": 0.25,
                  "halts": 137, "mean_speed_mps": 1.8, "mean_progress_m": 9.5},
    },
}
RUN_SCORE = {"R1": 0.775, "R2": 0.465}
TRACK_SCORE = {TRACK_A: 0.72, TRACK_B: 0.52}

#: fixed pre-registered anchors for the aggregate figures
ANCHOR_FLOOR = {TRACK_A: 0.10, TRACK_B: 0.05}
ANCHOR_CEILING = {TRACK_A: 0.95, TRACK_B: 0.80}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _record(variant: str) -> EvalRecord:
    """A synthetic finished-run record with two evaluated tracks."""
    history = [
        {"frames": 500, "completion_rate": 0.30, "clean_completion_rate": 0.20,
         "halt_rate": 0.60, "mean_speed_mps": 1.0, "mean_progress_m": 4.0,
         "mean_return": 30.0, "mean_laps": 0.20},
        {"frames": 1000, "completion_rate": 0.80, "clean_completion_rate": 0.70,
         "halt_rate": 0.15, "mean_speed_mps": 2.2, "mean_progress_m": 12.0,
         "mean_return": 90.0, "mean_laps": 0.80},
    ]
    metrics = {"episodes": 1090, "completion_rate": 0.80,
               "clean_completion_rate": 0.70, "halt_rate": 0.15,
               "mean_speed_mps": 2.2, "mean_progress_m": 12.0,
               "mean_return": 90.0, "mean_laps": 0.80}
    return EvalRecord(spec_id="abc123def456", spec={"total_env_steps": 1000},
                      seed=0, group="dash", variant=variant,
                      metrics=metrics, eval_history=history,
                      holdout=copy.deepcopy(HOLDOUT[variant]))


def _frames(track: str, seed: int = 0, envs: int = 2,
            episodes: int = 2) -> pd.DataFrame:
    """A small telemetry table walking the track's real centerline."""
    from deepracer_genesis.analysis.trackplots import _route

    rng = np.random.default_rng(seed)
    route = _route(track)
    center = route[:, 0:2]
    n_wp = len(center)
    seg = np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1)
    total = float(seg.sum())
    rows = []
    step = 0
    for env in range(envs):
        for ep in range(episodes):
            n = max(4, int(n_wp * (0.9 - 0.3 * ep)))   # ep 1 halts early
            start = (env * n_wp) // envs
            idx = (start + np.arange(n)) % n_wp
            jitter = rng.normal(0, 0.04, size=(n, 2))
            for k in range(n):
                i = int(idx[k])
                last = k == n - 1
                rows.append({
                    "step": step, "env": env, "episode": ep, "track": track,
                    "x": float(center[i, 0] + jitter[k, 0]),
                    "y": float(center[i, 1] + jitter[k, 1]),
                    "yaw": 0.0, "steer": 0.05, "throttle": 0.6,
                    "speed": 1.6 + 0.3 * float(rng.random()),
                    "reward": 1.0,
                    "progress_delta": float(seg[i]),
                    "progress_m": float(k) * total / n_wp,
                    "off_track": bool(last and env == 1),
                    "done": bool(last),
                    "track_len": total, "dt": 0.02,
                })
                step += 1
    return pd.DataFrame(rows)


def _frames_dir(tmp_path, name: str, seed: int,
                tracks: tuple[str, ...] = TRACKS) -> str:
    """Write per-track telemetry parquets; return the directory path."""
    d = tmp_path / f"frames_{name}"
    d.mkdir()
    for track in tracks:
        _frames(track, seed=seed).to_parquet(d / f"holdout_{track}.parquet")
    return str(d)


def _runs() -> dict:
    return {name: _record(name) for name in ("R1", "R2")}


def _anchors_file(tmp_path, name="anchors.json") -> str:
    """A versioned anchors file covering both test tracks."""
    return write_anchors(str(tmp_path / name), ANCHOR_FLOOR, ANCHOR_CEILING,
                         version="v-test", source="synthetic sweep")


def _text_of(ea: EventAccumulator, tag: str) -> str:
    """Decode an add_text event's markdown payload."""
    proto = ea.Tensors(tag)[0].tensor_proto
    if proto.string_val:
        return proto.string_val[0].decode("utf-8")
    return proto.tensor_content.decode("utf-8")


def _assert_png(ea: EventAccumulator, tag: str) -> None:
    """Assert the tag's image event decodes to a non-empty PNG."""
    events = ea.Images(tag)
    assert events, f"no image events under {tag}"
    blob = events[0].encoded_image_string
    assert blob.startswith(PNG_MAGIC) and len(blob) > 1000
    img = Image.open(io.BytesIO(blob))
    img.verify()
    assert img.size[0] > 0 and img.size[1] > 0


class _TagParser(HTMLParser):
    """Collect start-tag names so tests can prove a file parses as HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        self.tags.append(tag)


def _assert_html(path) -> str:
    """Assert the file parses as HTML with a real document body."""
    text = (path if hasattr(path, "read_text") else
            __import__("pathlib").Path(path)).read_text(encoding="utf-8")
    p = _TagParser()
    p.feed(text)
    p.close()
    assert "html" in p.tags and "body" in p.tags
    assert len(text) > 200
    return text


def test_tracks_leaderboard_ranks_by_clean_lap_score():
    """Rows sort best-first with summed episodes/halts and per-run scores."""
    rows = tbdash.tracks_leaderboard(_runs())
    assert [r["track"] for r in rows] == [TRACK_A, TRACK_B]
    assert rows[0]["score"] == pytest.approx(TRACK_SCORE[TRACK_A])
    assert rows[0]["episodes"] == 1080
    assert rows[0]["halts"] == 81
    assert rows[1]["halts"] == 236
    assert rows[0]["runs"] == {"R1": pytest.approx(0.90),
                               "R2": pytest.approx(0.54)}


def test_best_worst_pure():
    """best_worst returns the top/bottom rows and refuses empty input."""
    best, worst = tbdash.best_worst(_runs())
    assert best["track"] == TRACK_A
    assert worst["track"] == TRACK_B
    empty = EvalRecord(spec_id="x", spec={}, seed=0, group=None, variant=None)
    with pytest.raises(ValueError, match="no per-track"):
        tbdash.best_worst({"R1": empty})


def test_leaderboard_accepts_dict_records_and_falls_back():
    """Dict dumps work and completion_rate backs a missing clean rate."""
    runs = {"R1": {"holdout": {"t1": {"completion_rate": 0.4, "episodes": 10,
                                      "halt_rate": 0.2}}}}
    rows = tbdash.tracks_leaderboard(runs)
    assert rows[0]["score"] == pytest.approx(0.4)
    assert rows[0]["halts"] == 2                      # derived from the rate
    dump = dataclasses.asdict(_record("R1"))
    assert tbdash.tracks_leaderboard({"R1": dump}) == \
        tbdash.tracks_leaderboard({"R1": _record("R1")})


def test_figure_functions_return_plotly_figures():
    """Every chart builder yields a plotly Figure; no matplotlib in module."""
    df = _frames(TRACK_A, seed=1)
    assert isinstance(tbdash._track_map_figure(df, TRACK_A), go.Figure)
    assert isinstance(tbdash._runs_map_figure({"R1": df, "R2": df}, TRACK_A),
                      go.Figure)
    assert isinstance(tbdash._worst_episode_figure(df, TRACK_A), go.Figure)
    assert isinstance(tbdash._track_detail_figure(df, TRACK_A), go.Figure)
    row = {"score": TRACK_SCORE[TRACK_A], "episodes": 1080}
    assert isinstance(tbdash._track_card_figure(TRACK_A, "BEST", row),
                      go.Figure)
    card = tbdash._track_card_image(TRACK_A, "BEST", row)
    assert card is not None and card.ndim == 3 and card.dtype == np.uint8
    hist = tbdash._history_figure(TRACK_A, [{"run": "R1", "step": 1,
                                             "score": 0.5}])
    assert isinstance(hist, go.Figure)
    import inspect

    src = inspect.getsource(tbdash)
    assert "matplotlib" not in src          # plotly-only rendering layer


def test_png_rasterisation_starts_with_png_magic():
    """kaleido PNG bytes for a track chart carry the PNG magic header."""
    fig = tbdash._track_map_figure(_frames(TRACK_A, seed=1), TRACK_A)
    png = tbdash._png_bytes(fig)
    assert png.startswith(PNG_MAGIC) and len(png) > 1000
    img = Image.open(io.BytesIO(png))
    img.verify()
    arr = tbdash._png_to_hwc(png)
    assert arr.ndim == 3 and arr.shape[2] == 3


def test_write_dashboard_event_file_roundtrip(tmp_path, capsys):
    """Root + per-run event files carry every whiteboard piece + aggregates."""
    frames_dirs = {"R1": _frames_dir(tmp_path, "R1", seed=1),
                   "R2": _frames_dir(tmp_path, "R2", seed=2)}
    anchors = _anchors_file(tmp_path)
    logdir = tmp_path / "tb"
    assert tbdash.write_dashboard(_runs(), str(logdir),
                                  track_frames_dirs=frames_dirs,
                                  baseline="R2", anchors=anchors,
                                  n_boot=300, seed=0) == str(logdir)
    out = capsys.readouterr().out
    assert "anchors v-test: 2 tracks, 0 masked" in out

    root = EventAccumulator(str(logdir))
    root.Reload()
    tags = root.Tags()

    # (b) text leaderboards + gallery card, ranked, whiteboard columns
    assert "leaderboard/tracks/text_summary" in tags["tensors"]
    assert "leaderboard/runs/text_summary" in tags["tensors"]
    assert "links/plots/text_summary" in tags["tensors"]
    tracks_md = _text_of(root, "leaderboard/tracks/text_summary")
    assert TRACK_A in tracks_md and TRACK_B in tracks_md
    assert "0.720" in tracks_md and "1,080" in tracks_md and "81" in tracks_md
    runs_md = _text_of(root, "leaderboard/runs/text_summary")
    assert "0.775" in runs_md and TRACK_B in runs_md          # worst track
    links_md = _text_of(root, "links/plots/text_summary")
    assert "plots/index.html" in links_md
    assert f"plots/track/{TRACK_A}.html" in links_md
    assert "plots/aggregate/iqm.html" in links_md
    assert "anchors v-test" in links_md

    # (c) best/worst mini-map cards decode to non-empty PNGs
    for tag in ("leaderboard/best_track", "leaderboard/worst_track"):
        assert tag in tags["images"]
        _assert_png(root, tag)

    # combined per-track PNGs + the new aggregate/* image tags
    expected_images = {f"track/{t}/{k}" for t in TRACKS
                       for k in ("map", "detail")}
    expected_images |= {"aggregate/iqm", "aggregate/profile",
                        "aggregate/prob_improvement",
                        "aggregate/normalized_distribution",
                        "aggregate/learning_curves"}
    assert expected_images <= set(tags["images"])
    for tag in sorted(expected_images):
        _assert_png(root, tag)

    # (a) custom-scalars layout: one chart per track in the `tracks` category
    from tensorboard.plugins.custom_scalar import layout_pb2
    proto = root.Tensors("custom_scalars__config__")[0].tensor_proto
    layout = layout_pb2.Layout()
    layout.ParseFromString(proto.string_val[0])
    by_cat = {c.title: c for c in layout.category}
    assert {c.title for c in by_cat["tracks"].chart} == set(TRACKS)

    # interactive HTML on disk: index (one link per track) + pages parse
    index = _assert_html(logdir / "plots" / "index.html")
    for track in TRACKS:
        assert index.count(f"track/{track}.html") == 1   # no dup entries
        page = _assert_html(logdir / "plots" / "track" / f"{track}.html")
        assert track in page and "plotly" in page.lower()
        _assert_html(logdir / "plots" / "aggregate" / "iqm.html")
    assert "anchors v-test" in _assert_html(
        logdir / "plots" / "aggregate" / "iqm.html")

    # per-run event file: track scalar groups + maps + run aggregates
    ea1 = EventAccumulator(str(logdir / "R1"))
    ea1.Reload()
    scalars = set(ea1.Tags()["scalars"])
    for track in TRACKS:
        for metric in ("completion", "clean_completion", "halt_share",
                       "speed_mean", "progress"):
            assert f"track/{track}/{metric}" in scalars
    point = ea1.Scalars(f"track/{TRACK_A}/clean_completion")[0]
    assert point.step == 1000                                  # eval step
    assert point.value == pytest.approx(0.90)
    assert "run/completion_rate" in scalars
    assert len(ea1.Scalars("run/completion_rate")) == 3        # history+final
    for track in TRACKS:
        assert f"track/{track}/map" in ea1.Tags()["images"]
        assert f"track/{track}/worst_episode" in ea1.Tags()["images"]
        _assert_png(ea1, f"track/{track}/map")

    # (d) hparams metrics landed in the run dir
    assert "dashboard/score" in scalars
    assert ea1.Scalars("dashboard/score")[0].value == \
        pytest.approx(RUN_SCORE["R1"])


def test_write_dashboard_skips_aggregates_without_anchors(tmp_path, capsys):
    """No anchors -> one skip line, per-track views still written."""
    logdir = tmp_path / "tb"
    tbdash.write_dashboard(_runs(), str(logdir))
    out = capsys.readouterr().out
    assert out.count("aggregates skipped") == 1

    root = EventAccumulator(str(logdir))
    root.Reload()
    tags = root.Tags()
    assert "leaderboard/tracks/text_summary" in tags["tensors"]
    assert "links/plots/text_summary" in tags["tensors"]
    assert "leaderboard/best_track" in tags["images"]
    assert not [t for t in tags["images"]
                if t.startswith(("track/", "aggregate/"))]
    # track pages (history-only) and the index still exist
    for track in TRACKS:
        _assert_html(logdir / "plots" / "track" / f"{track}.html")
    index = _assert_html(logdir / "plots" / "index.html")
    for track in TRACKS:
        assert index.count(f"track/{track}.html") == 1

    ea1 = EventAccumulator(str(logdir / "R1"))
    ea1.Reload()
    assert f"track/{TRACK_A}/completion" in ea1.Tags()["scalars"]
    assert ea1.Tags()["images"] == []


def test_degrades_without_trajectory_frames(tmp_path):
    """Holdout-only records still yield scalars, tables and cards."""
    logdir = tmp_path / "tb"
    tbdash.write_dashboard(_runs(), str(logdir))

    root = EventAccumulator(str(logdir))
    root.Reload()
    assert "leaderboard/tracks/text_summary" in root.Tags()["tensors"]
    assert "leaderboard/best_track" in root.Tags()["images"]
    assert not [t for t in root.Tags()["images"] if t.startswith("track/")]

    ea1 = EventAccumulator(str(logdir / "R1"))
    ea1.Reload()
    assert f"track/{TRACK_A}/completion" in ea1.Tags()["scalars"]
    assert ea1.Tags()["images"] == []


def test_log_run_partial_frames(tmp_path):
    """log_run logs every track's scalars but only framed tracks' maps."""
    from torch.utils.tensorboard import SummaryWriter

    frames = _frames_dir(tmp_path, "R1", seed=3, tracks=(TRACK_A,))
    logdir = tmp_path / "log"
    with SummaryWriter(str(logdir)) as w:
        tbdash.log_run(w, _record("R1"), run_name="R1",
                       track_frames_dir=frames)
    ea = EventAccumulator(str(logdir))
    ea.Reload()
    assert f"track/{TRACK_A}/completion" in ea.Tags()["scalars"]
    assert f"track/{TRACK_B}/speed_mean" in ea.Tags()["scalars"]
    assert set(ea.Tags()["images"]) == {f"track/{TRACK_A}/map",
                                        f"track/{TRACK_A}/worst_episode"}


def test_log_track_eval_incremental_updates(tmp_path):
    """Two evals of one track: two step-snapshots, one evolving HTML page."""
    from torch.utils.tensorboard import SummaryWriter

    logdir = tmp_path / "live"
    rec1 = _record("R1")
    rec2 = _record("R1")
    rec2.holdout[TRACK_A]["clean_completion_rate"] = 0.95   # improved eval
    f1 = _frames(TRACK_A, seed=1)
    f2 = _frames(TRACK_A, seed=2)
    with SummaryWriter(str(logdir)) as w:
        p1 = tbdash.log_track_eval(w, rec1, track=TRACK_A, run_name="R1",
                                   step=500, frames=f1)
        page_v1 = _assert_html(p1)
        p2 = tbdash.log_track_eval(w, rec2, track=TRACK_A, run_name="R1",
                                   step=1000, frames=f2)
        page_v2 = _assert_html(p2)

    # ONE html file per track, rewritten to the latest state
    assert p1 == p2
    assert page_v1 != page_v2
    assert "0.950" in page_v2 and page_v1.count("<tr>") < page_v2.count("<tr>")

    # index regenerated cheaply, entry not duplicated
    index = _assert_html(logdir / "plots" / "index.html")
    assert index.count(f"track/{TRACK_A}.html") == 1
    assert "2 evals" in index

    ea = EventAccumulator(str(logdir))
    ea.Reload()
    maps = ea.Images(f"track/{TRACK_A}/map")
    assert [e.step for e in maps] == [500, 1000]      # slider scrubs history
    assert all(e.encoded_image_string.startswith(PNG_MAGIC) for e in maps)
    assert f"track/{TRACK_A}/detail" in ea.Tags()["images"]
    scores = ea.Scalars(f"track/{TRACK_A}/clean_completion")
    assert [(s.step, s.value) for s in scores] == \
        [(500, pytest.approx(0.90)), (1000, pytest.approx(0.95))]


def test_log_track_eval_without_frames_still_tracks_history(tmp_path):
    """frames=None: scalars + sidecar + page (no map), no exceptions."""
    from torch.utils.tensorboard import SummaryWriter

    logdir = tmp_path / "live2"
    with SummaryWriter(str(logdir)) as w:
        page = tbdash.log_track_eval(w, _record("R2"), track=TRACK_B,
                                     run_name="R2", step=250, frames=None)
    assert page is not None
    text = _assert_html(page)
    assert TRACK_B in text
    ea = EventAccumulator(str(logdir))
    ea.Reload()
    assert ea.Tags()["images"] == []
    assert f"track/{TRACK_B}/clean_completion" in ea.Tags()["scalars"]
    with pytest.raises(ValueError, match="no metrics"), \
            SummaryWriter(str(tmp_path / "x")) as w:
        tbdash.log_track_eval(w, {"holdout": {}}, track=TRACK_B,
                              run_name="R", step=1)


def test_track_detail_marks_only_episodes_that_ended():
    """A censored tail is not a halt: the detail chart counts ended episodes only."""
    df = _frames(TRACK_A, seed=1)
    n_ep = df.groupby(["env", "episode"], observed=True).ngroups
    assert int(df["done"].sum()) == n_ep          # every episode ends in this frame
    fig = tbdash._track_detail_figure(df, TRACK_A)
    marks = [t for t in fig.data if t.mode == "markers"]
    assert sum(len(t.x) for t in marks) == n_ep
    # the off-track episodes are drawn as exits, the rest as plain ends
    names = {t.name for t in marks}
    assert "exit" in names
    # drop one episode's terminal row: censored now, so it must not be marked
    last = df[df["done"]].groupby(["env", "episode"], observed=True).tail(1).index[0]
    fig = tbdash._track_detail_figure(df.drop(index=last), TRACK_A)
    marks = [t for t in fig.data if t.mode == "markers"]
    assert sum(len(t.x) for t in marks) == n_ep - 1


def test_mixed_episode_rules_warn():
    old = {"holdout": HOLDOUT["R1"]}
    new = {"metrics": {"episodes": 64, "episode_rule": "first_per_env"}}
    assert not tbdash.episode_rule_warning([old, old])
    assert not tbdash.episode_rule_warning([new, new])
    assert "Mixed episode counting rules" in tbdash.episode_rule_warning([old, new])


def test_aggregate_figures_keep_seed_pairs_without_rasterizing(monkeypatch, tmp_path):
    """Identical arms in opposite input orders have exactly zero paired spread."""
    runs = {}
    for method, seeds in (("R1", [1, 0]), ("R2", [0, 1])):
        for seed in seeds:
            record = _record(method)
            record.seed = seed
            for metrics in record.holdout.values():
                metrics["clean_completion_rate"] = float(seed)
            runs[f"{method}/{seed}"] = record

    figures = {}

    def capture(fig, *, name, **kwargs):
        figures[name] = fig
        return name

    monkeypatch.setattr(tbdash, "_emit_aggregate", capture)
    for mode in ("seeds", "runs_within_tracks"):
        tbdash._log_aggregates(
            None,
            str(tmp_path),
            runs,
            0,
            baseline="R2",
            floor=ANCHOR_FLOOR,
            ceiling=ANCHOR_CEILING,
            anchors=None,
            delta=0.05,
            n_boot=100,
            alpha=0.05,
            seed=0,
            resampling=mode,
        )
        bars = figures["aggregate/prob_improvement"].data[0]
        assert bars.x[0] == 0.5
        if mode == "seeds":
            assert bars.error_x.array[0] == bars.error_x.arrayminus[0] == 0
        else:
            assert bars.error_x.array[0] > 0
        assert figures["aggregate/iqm"].data[0].error_y.array[0] > 0


def test_dashboard_distinguishes_zero_from_missing_or_duplicate_seeds():
    first = tbdash._as_dict(_record("R1"))
    missing = tbdash._as_dict({"holdout": HOLDOUT["R1"]})
    with pytest.raises(ValueError, match="integer training seed"):
        tbdash._method_scores([("m", missing)], "seeds")
    with pytest.raises(ValueError, match="duplicate training seed 0"):
        tbdash._method_scores([("m", first), ("m", first)], "seeds")
    second = tbdash._as_dict({"seed": 1, "holdout": {TRACK_A: HOLDOUT["R1"][TRACK_A]}})
    with pytest.raises(ValueError, match="same fixed tracks"):
        tbdash._method_scores([("m", first), ("m", second)], "seeds")

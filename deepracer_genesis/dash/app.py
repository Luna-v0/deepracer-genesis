"""Gradio dashboard over eval runs: one screen per evaluation track.

Three tabs — TRACKS (per-track map with every run's trajectory, sortable
leaderboard, best/worst track cards), COMPARE (rliable IQM / performance
profile / probability of improvement / per-track strip from
``analysis.stats``, normalized against versioned anchors when present) and
RUNS (run table with per-track thumbnails on row select). Reuses the
scoring/telemetry primitives of ``analysis.tbdash`` and the route geometry
of ``analysis.trackplots``; figures are plotly so they render in Colab.

Launch locally (default port 8329; 8320-8328 are taken by other apps):
    python -m deepracer_genesis.dash.app --root runs --port 8329
Launch in Colab with a free public link (no tunnel needed):
    python -m deepracer_genesis.dash.app --root runs --share
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..analysis import stats, tbdash, trackplots
from ..analysis.anchors import load_anchors
from ..experiment.evaluator import EvalRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

#: default serve port (8320-8328 belong to the owner's other apps)
DEFAULT_PORT = 8329

#: plotly hex equivalents of tbdash.RUN_COLORS, same order
_COLOR_HEX = {
    "tab:blue": "#1f77b4",
    "deeppink": "#ff1493",
    "tab:green": "#2ca02c",
    "tab:orange": "#ff7f0e",
    "tab:purple": "#9467bd",
    "tab:brown": "#8c564b",
}

#: columns of the per-track leaderboard, in display order
TRACK_COLUMNS = ("run", "episodes", "completion", "clean", "halts", "mean speed")

#: columns of the RUNS table, in display order
RUN_COLUMNS = ("name", "steps", "score", "worst track", "episodes")

#: threshold grid for the performance profile
_TAUS = np.linspace(0.0, 1.0, 21)


@dataclass(frozen=True)
class RunRef:
    """One discovered run: its label, directory, record and telemetry dir.

    Attributes:
        name: Unique label — the run directory relative to the scan root
            (the bare directory name when the root itself is the run).
        dir: Absolute path of the run directory.
        record: The loaded ``EvalRecord`` (eval_record.json).
        frames_dir: ``<dir>/telemetry`` when it exists, else None; the
            directory ``tbdash._load_frames`` reads holdout parquets from.
    """

    name: str
    dir: str
    record: EvalRecord
    frames_dir: str | None


def _frames_dir(run_dir: str) -> str | None:
    """The run's telemetry directory when present, else None."""
    d = os.path.join(run_dir, "telemetry")
    return d if os.path.isdir(d) else None


def list_runs(root: str) -> list[RunRef]:
    """Scan ``root`` recursively for eval_record.json files, one run each.

    Args:
        root: Runs directory to scan (any depth; missing root yields []).

    Returns:
        RunRefs in sorted file-path order; unreadable records are reported
        on stdout and skipped, never raised.
    """
    root = os.path.abspath(root)
    refs: list[RunRef] = []
    pattern = os.path.join(root, "**", "eval_record.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        run_dir = os.path.dirname(path)
        try:
            record = EvalRecord.load(path)
        except Exception as e:  # noqa: BLE001
            print(f"[dash] skipping {path} ({type(e).__name__}: {e})")
            continue
        rel = os.path.relpath(run_dir, root)
        name = os.path.basename(run_dir) if rel == "." else rel.replace(os.sep, "/")
        refs.append(
            RunRef(
                name=name, dir=run_dir, record=record, frames_dir=_frames_dir(run_dir)
            )
        )
    return refs


def load_run(run_dir: str) -> RunRef:
    """Load one run directory as a RunRef.

    Args:
        run_dir: Directory holding an ``eval_record.json``.

    Returns:
        The RunRef (name = directory basename).

    Raises:
        FileNotFoundError: If the directory has no eval_record.json.
    """
    run_dir = os.path.abspath(run_dir)
    path = os.path.join(run_dir, "eval_record.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no eval_record.json under {run_dir}")
    return RunRef(
        name=os.path.basename(run_dir),
        dir=run_dir,
        record=EvalRecord.load(path),
        frames_dir=_frames_dir(run_dir),
    )


def condition_name(ref: RunRef) -> str:
    """The comparison condition a run belongs to: group, variant or name."""
    return ref.record.group or ref.record.variant or ref.name


def _records_map(runs: Sequence[RunRef]) -> dict[str, EvalRecord | dict]:
    """Run name -> record mapping, the shape tbdash's helpers expect."""
    return {ref.name: ref.record for ref in runs}


def track_table(runs: Sequence[RunRef], track: str) -> list[dict]:
    """Per-run leaderboard rows for one track, best clean-lap score first.

    Args:
        runs: Discovered runs (any subset).
        track: Evaluation track name.

    Returns:
        One dict per run that evaluated the track, with ``run``,
        ``episodes``, ``completion``, ``clean``, ``halts`` and
        ``mean speed`` keys; rates are None when absent/non-finite.
    """
    rows = []
    for ref in runs:
        metrics = tbdash._as_dict(ref.record)["holdout"].get(track)
        if metrics is None:
            continue
        rows.append(
            {
                "run": ref.name,
                "episodes": int(metrics.get("episodes", 0) or 0),
                "completion": tbdash._finite_float(metrics.get("completion_rate")),
                "clean": tbdash._finite_float(metrics.get("clean_completion_rate")),
                "halts": tbdash._track_halts(metrics),
                "mean speed": tbdash._finite_float(metrics.get("mean_speed_mps")),
                "_score": tbdash._track_score(metrics),
            }
        )
    rows.sort(
        key=lambda r: (
            -r["_score"] if math.isfinite(r["_score"]) else math.inf,
            r["run"],
        )
    )
    for r in rows:
        r.pop("_score")
    return rows


def runs_table(runs: Sequence[RunRef]) -> list[dict]:
    """Run-level table rows: name | steps | score | worst track | episodes.

    Args:
        runs: Discovered runs.

    Returns:
        One dict per run, best mean track score first; ``steps`` is the
        final eval step (tbdash._eval_step), ``score`` the mean track score
        (tbdash._run_score), NaN when the run carries no usable rate.
    """
    rows = []
    for ref in runs:
        data = tbdash._as_dict(ref.record)
        rows.append(
            {
                "name": ref.name,
                "steps": tbdash._eval_step(data),
                "score": tbdash._run_score(data),
                "worst track": tbdash._worst_track(data) or "—",
                "episodes": tbdash._run_episodes(data),
            }
        )
    rows.sort(
        key=lambda r: (
            -r["score"] if math.isfinite(r["score"]) else math.inf,
            r["name"],
        )
    )
    return rows


def compare_data(
    runs: Sequence[RunRef],
    methods: Sequence[str],
    baseline: str | None,
    anchors_path: str | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Assemble the four rliable comparison views for the selected methods.

    Scores are per-track clean-lap rates (tbdash._track_score). With a
    readable anchors file they are normalized via stats.normalized_scores
    (degenerate-span tracks masked and counted); without one the raw rates
    are used and ``banner`` says normalisation is off and why.

    Args:
        runs: Discovered runs; each joins the method named by its
            group/variant (condition_name).
        methods: Condition names to compare (selection order kept).
        baseline: Condition the probability-of-improvement view pairs
            against; None or absent skips that view.
        anchors_path: Versioned anchors JSON; None or unreadable falls back
            to raw scores with a visible banner.
        n_boot: Bootstrap replicates for the CIs.

    Returns:
        Dict with ``methods`` (kept, with data), ``baseline``,
        ``normalized``, ``anchors_version``, ``banner``, ``by_method``
        (method -> track -> score array), ``iqm`` (stats.aggregate_table
        rows), ``taus``, ``profile`` (method -> fraction array),
        ``improvement`` (method -> stats.prob_improvement dict),
        ``excluded`` (masked track names) and ``tracks``.
    """
    wanted = list(dict.fromkeys(methods))
    raw: dict[str, dict[str, list[float]]] = {}
    for ref in runs:
        method = condition_name(ref)
        if method not in wanted:
            continue
        for track, metrics in tbdash._as_dict(ref.record)["holdout"].items():
            score = tbdash._track_score(metrics)
            if math.isfinite(score):
                raw.setdefault(method, {}).setdefault(track, []).append(score)
    kept_methods = [m for m in wanted if m in raw]
    tracks = sorted({t for by in raw.values() for t in by})

    anchors = None
    reason = "no anchors file found"
    if anchors_path:
        if os.path.isfile(anchors_path):
            try:
                anchors = load_anchors(anchors_path, tracks)
            except (ValueError, OSError) as e:
                reason = f"anchors file unreadable ({e})"
        else:
            reason = f"no anchors file at {anchors_path}"

    by_method: dict[str, dict[str, np.ndarray]] = {}
    excluded: list[str] = []
    if anchors is not None:
        for method in kept_methods:
            norm = stats.normalized_scores(raw[method], anchors.floor, anchors.ceiling)
            names = list(norm.scores)
            by_method[method] = {
                t: norm.scores[t] for i, t in enumerate(names) if norm.mask[i]
            }
            excluded.extend(norm.excluded)
        banner = (
            f"Normalized against anchors **{anchors.version}**."
            if not excluded
            else f"Normalized against anchors **{anchors.version}**; "
            f"{len(set(excluded))} degenerate track(s) masked: "
            f"{', '.join(sorted(set(excluded)))}."
        )
    else:
        by_method = {
            m: {t: np.asarray(v, dtype=float) for t, v in raw[m].items()}
            for m in kept_methods
        }
        banner = (
            f"⚠️ **Normalisation OFF** — {reason}. Showing raw "
            "clean-lap/completion rates; scores are not comparable "
            "across anchor versions. Add an anchors.json (see "
            "analysis/anchors.py) to enable normalized views."
        )

    iqm: dict[str, dict] = {}
    profile: dict[str, np.ndarray] = {}
    if by_method:
        iqm = stats.aggregate_table(by_method, n_boot=n_boot, seed=0)
        profile = stats.performance_profile(
            {m: np.concatenate(list(by.values())) for m, by in by_method.items()}, _TAUS
        )

    improvement: dict[str, dict] = {}
    if baseline and baseline in by_method:
        for method in kept_methods:
            if method == baseline:
                continue
            try:
                improvement[method] = stats.prob_improvement(
                    by_method[method], by_method[baseline], n_boot=n_boot, seed=0
                )
            except ValueError:
                continue
    if not kept_methods:
        banner = "Select at least one condition with per-track results."
    return {
        "methods": kept_methods,
        "baseline": baseline,
        "normalized": anchors is not None,
        "anchors_version": anchors.version if anchors else None,
        "banner": banner,
        "by_method": by_method,
        "iqm": iqm,
        "taus": _TAUS,
        "profile": profile,
        "improvement": improvement,
        "excluded": tuple(sorted(set(excluded))),
        "tracks": tracks,
    }


def _color(i: int) -> str:
    """Plotly hex for run index i, cycling tbdash.RUN_COLORS order."""
    c = tbdash.RUN_COLORS[i % len(tbdash.RUN_COLORS)]
    return _COLOR_HEX.get(c, c)


def _route_or_none(track: str) -> np.ndarray | None:
    """The track's route array, or None when the catalog lacks it."""
    try:
        return trackplots._route(track)
    except (KeyError, OSError):
        return None


def _outline_traces(route: np.ndarray) -> list[go.Scatter]:
    """The two border loops as gray plotly lines (trackplots geometry)."""
    traces = []
    for cols in (slice(2, 4), slice(4, 6)):
        border = np.vstack([route[:, cols], route[:1, cols]])
        traces.append(
            go.Scatter(
                x=border[:, 0],
                y=border[:, 1],
                mode="lines",
                line={"color": "#8c8c8c", "width": 1.0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    return traces


def _start_trace(route: np.ndarray) -> go.Scatter:
    """The start/finish waypoint X marker."""
    return go.Scatter(
        x=[route[0, 0]],
        y=[route[0, 1]],
        mode="markers",
        marker={"symbol": "x", "size": 12, "color": "black", "line": {"width": 2}},
        name="start/finish",
        hoverinfo="name",
    )


def _run_frames(ref: RunRef, track: str) -> pd.DataFrame | None:
    """One run's telemetry for a track, filtered to that track's rows."""
    df = tbdash._load_frames(ref.frames_dir, track)
    if df is None:
        return None
    return df[df["track"] == track] if "track" in df.columns else df


def _trajectory_trace(d: pd.DataFrame, color: str, name: str) -> go.Scatter | None:
    """One run's episode polylines as a single plotly line trace."""
    try:
        segments = [
            s for s, _ in trackplots._episode_segments(d, "speed", tbdash._MAX_EPISODES)
        ]
    except (KeyError, ValueError):
        return None
    if not segments:
        return None
    xs: list[float | None] = []
    ys: list[float | None] = []
    for seg in segments:
        pts = seg.reshape(-1, 2)
        xs.extend(pts[:, 0].tolist() + [None])
        ys.extend(pts[:, 1].tolist() + [None])
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line={"color": color, "width": 1.3},
        name=name,
        legendgroup=name,
        hoverinfo="name",
    )


def _halt_trace(d: pd.DataFrame, color: str, name: str) -> go.Scatter | None:
    """Off-track exit points (trackplots._crash_positions) as X markers."""
    try:
        pts = trackplots._crash_positions(d)
    except KeyError:
        return None
    if not len(pts):
        return None
    return go.Scatter(
        x=pts[:, 0],
        y=pts[:, 1],
        mode="markers",
        marker={"symbol": "x", "size": 7, "color": color, "line": {"width": 1.5}},
        name=f"{name} halts",
        showlegend=False,
        hoverinfo="name",
    )


def _empty_fig(message: str) -> go.Figure:
    """A blank figure carrying one centered annotation."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        font={"size": 14},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=320, margin={"l": 20, "r": 20, "t": 30, "b": 20})
    return fig


def _map_layout(fig: go.Figure, title: str, height: int = 560) -> go.Figure:
    """Equal-aspect map layout shared by the track maps and thumbnails."""
    fig.update_layout(
        title=title,
        height=height,
        showlegend=True,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"font": {"size": 10}},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1)
    return fig


def track_map_figure(runs: Sequence[RunRef], track: str) -> go.Figure:
    """Combined per-track map: outline, one colored path per run, halt Xs.

    Args:
        runs: Runs to overlay (sorted by name for stable colors).
        track: Evaluation track name.

    Returns:
        The plotly figure; annotations explain a missing route or missing
        telemetry instead of raising.
    """
    fig = go.Figure()
    route = _route_or_none(track)
    if route is None:
        return _empty_fig(f"no route in the catalog for {track!r}")
    for trace in _outline_traces(route):
        fig.add_trace(trace)
    fig.add_trace(_start_trace(route))
    drawn = 0
    for i, ref in enumerate(sorted(runs, key=lambda r: r.name)):
        d = _run_frames(ref, track)
        if d is None:
            continue
        color = _color(i)
        line = _trajectory_trace(d, color, ref.name)
        if line is not None:
            fig.add_trace(line)
            drawn += 1
        halts = _halt_trace(d, color, ref.name)
        if halts is not None:
            fig.add_trace(halts)
    if not drawn:
        fig.add_annotation(
            text="no telemetry for this track",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.05,
            font={"size": 12, "color": "gray"},
        )
    return _map_layout(
        fig, f"{track} — all runs (X = start/finish, × = off-track exit)"
    )


def _card_figure(row: dict, label: str) -> go.Figure:
    """Best/worst track mini-card: outline, direction arrows, score title."""
    track = row["track"]
    route = _route_or_none(track)
    if route is None:
        return _empty_fig(f"{label} — {track} (no route)")
    fig = go.Figure()
    for trace in _outline_traces(route):
        fig.add_trace(trace)
    center = route[:, 0:2]
    direction = np.roll(center, -1, axis=0) - center
    length = 0.05 * float(np.ptp(center, axis=0).max())
    norms = np.linalg.norm(direction, axis=1, keepdims=True)
    unit = np.divide(direction, norms, out=np.zeros_like(direction), where=norms > 0)
    stride = max(1, len(center) // 14)
    xs: list[float | None] = []
    ys: list[float | None] = []
    for p, u in zip(center[::stride], unit[::stride]):
        xs.extend([p[0], p[0] + u[0] * length, None])
        ys.extend([p[1], p[1] + u[1] * length, None])
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line={"color": "#1f77b4", "width": 1.5},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    score = row.get("score", float("nan"))
    score_txt = "n/a" if not math.isfinite(score) else f"{score:.2f}"
    fig = _map_layout(
        fig,
        f"{label} — {track}<br>{score_txt} clean-lap · "
        f"{int(row.get('episodes', 0)):,} episodes",
        height=340,
    )
    fig.update_layout(showlegend=False)
    return fig


def best_worst_figures(runs: Sequence[RunRef]) -> tuple[go.Figure, go.Figure]:
    """The best/worst track mini-cards side by side (tbdash.best_worst).

    Args:
        runs: All discovered runs.

    Returns:
        ``(best_fig, worst_fig)``; two placeholder figures when no run
        carries per-track results.
    """
    try:
        best, worst = tbdash.best_worst(_records_map(runs))
    except ValueError:
        empty = _empty_fig("no per-track results to rank")
        return empty, _empty_fig("no per-track results to rank")
    return _card_figure(best, "BEST"), _card_figure(worst, "WORST")


def run_thumbnails_figure(ref: RunRef) -> go.Figure:
    """One mini-map per holdout track of a single run, as a subplot grid.

    Args:
        ref: The selected run.

    Returns:
        The plotly figure (3 columns); a placeholder when the run has no
        per-track holdout.
    """
    tracks = sorted(tbdash._as_dict(ref.record)["holdout"])
    if not tracks:
        return _empty_fig(f"{ref.name} has no per-track holdout")
    cols = min(3, len(tracks))
    rows = math.ceil(len(tracks) / cols)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=tracks,
        horizontal_spacing=0.06,
        vertical_spacing=0.12,
    )
    for i, track in enumerate(tracks):
        r, c = divmod(i, cols)
        route = _route_or_none(track)
        if route is not None:
            for trace in _outline_traces(route):
                fig.add_trace(trace, row=r + 1, col=c + 1)
            fig.add_trace(_start_trace(route), row=r + 1, col=c + 1)
        d = _run_frames(ref, track)
        if d is not None:
            line = _trajectory_trace(d, _color(i), ref.name)
            if line is not None:
                line.update(showlegend=False)
                fig.add_trace(line, row=r + 1, col=c + 1)
            halts = _halt_trace(d, _color(i), ref.name)
            if halts is not None:
                fig.add_trace(halts, row=r + 1, col=c + 1)
        axis = i + 1
        anchor = "x" if axis == 1 else f"x{axis}"
        fig.update_yaxes(scaleanchor=anchor, scaleratio=1, row=r + 1, col=c + 1)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    fig.update_layout(
        height=300 * rows,
        showlegend=False,
        title=f"{ref.name} — per-track maps",
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def iqm_figure(cmp: dict[str, Any]) -> go.Figure:
    """IQM bars with the stratified-bootstrap 95% CI per method."""
    methods = cmp["methods"]
    if not methods or not cmp["iqm"]:
        return _empty_fig("no scorable data for the selection")
    points, err_hi, err_lo, texts = [], [], [], []
    for m in methods:
        row = cmp["iqm"].get(m, {})
        point = row.get("iqm", float("nan"))
        lo, hi = row.get("ci", (float("nan"), float("nan")))
        points.append(point)
        err_hi.append(max(hi - point, 0.0) if math.isfinite(hi) else 0.0)
        err_lo.append(max(point - lo, 0.0) if math.isfinite(lo) else 0.0)
        texts.append(
            f"mean {row.get('mean', float('nan')):.3f} · "
            f"median {row.get('median', float('nan')):.3f} · "
            f"{row.get('n_tasks', 0)} tracks"
        )
    scale = "normalized" if cmp["normalized"] else "raw"
    fig = go.Figure(
        go.Bar(
            x=methods,
            y=points,
            text=texts,
            textposition="outside",
            marker_color=[_color(i) for i in range(len(methods))],
            error_y={
                "type": "data",
                "symmetric": False,
                "array": err_hi,
                "arrayminus": err_lo,
                "thickness": 1.5,
                "width": 6,
            },
        )
    )
    fig.update_layout(
        title=f"IQM ({scale} scores) with 95% stratified bootstrap CI",
        yaxis_title=f"{scale} score",
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def profile_figure(cmp: dict[str, Any]) -> go.Figure:
    """Performance profiles: fraction of runs at or above each threshold."""
    if not cmp["profile"]:
        return _empty_fig("no scorable data for the selection")
    fig = go.Figure()
    for i, (method, fractions) in enumerate(cmp["profile"].items()):
        fig.add_trace(
            go.Scatter(
                x=cmp["taus"],
                y=fractions,
                mode="lines",
                line={"color": _color(i), "width": 2},
                name=method,
            )
        )
    scale = "normalized" if cmp["normalized"] else "raw"
    fig.update_layout(
        title=f"Performance profile ({scale} scores)",
        xaxis_title=f"threshold τ ({scale} score)",
        yaxis_title="fraction of runs ≥ τ",
        yaxis_range=[-0.02, 1.02],
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def improvement_figure(cmp: dict[str, Any]) -> go.Figure:
    """P(method beats baseline) bars with CI, paired task by task."""
    baseline = cmp["baseline"]
    if not cmp["improvement"]:
        return _empty_fig("pick a baseline with shared tracks to pair against")
    methods = list(cmp["improvement"])
    probs = [cmp["improvement"][m]["prob"] for m in methods]
    err_hi = [
        max(cmp["improvement"][m]["ci"][1] - p, 0.0) for m, p in zip(methods, probs)
    ]
    err_lo = [
        max(p - cmp["improvement"][m]["ci"][0], 0.0) for m, p in zip(methods, probs)
    ]
    fig = go.Figure(
        go.Bar(
            x=methods,
            y=probs,
            marker_color=[_color(i + 1) for i in range(len(methods))],
            error_y={
                "type": "data",
                "symmetric": False,
                "array": err_hi,
                "arrayminus": err_lo,
                "thickness": 1.5,
                "width": 6,
            },
        )
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="parity")
    fig.update_layout(
        title=f"Probability of improvement over {baseline} (95% CI, paired per track)",
        yaxis_title="P(method > baseline)",
        yaxis_range=[0, 1.05],
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def strip_figure(cmp: dict[str, Any]) -> go.Figure:
    """Per-track score strip: every run score as a point, colored by method."""
    if not cmp["by_method"]:
        return _empty_fig("no scorable data for the selection")
    tracks = cmp["tracks"]
    fig = go.Figure()
    methods = cmp["methods"]
    for i, method in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2.0) * 0.18
        xs, ys = [], []
        for j, track in enumerate(tracks):
            values = cmp["by_method"][method].get(track)
            if values is None:
                continue
            for v in np.asarray(values, dtype=float):
                if math.isfinite(float(v)):
                    xs.append(j + offset)
                    ys.append(float(v))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=method,
                marker={
                    "color": _color(i),
                    "size": 8,
                    "line": {"width": 0.5, "color": "white"},
                },
            )
        )
    scale = "normalized" if cmp["normalized"] else "raw"
    fig.update_layout(
        title=f"Per-track {scale} scores (one point per run)",
        xaxis={
            "tickvals": list(range(len(tracks))),
            "ticktext": tracks,
            "tickangle": -30,
        },
        yaxis_title=f"{scale} score",
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 80},
    )
    return fig


def _fmt_cell(value: float | None, nd: int = 3) -> str:
    """Fixed-decimal table cell, em dash when the value is unusable."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{nd}f}"


def _track_df(rows: list[dict]) -> pd.DataFrame:
    """Leaderboard rows as a display DataFrame (rates formatted)."""
    return pd.DataFrame(
        [
            [
                r["run"],
                r["episodes"],
                _fmt_cell(r["completion"]),
                _fmt_cell(r["clean"]),
                r["halts"],
                _fmt_cell(r["mean speed"], 2),
            ]
            for r in rows
        ],
        columns=list(TRACK_COLUMNS),
    )


def _runs_df(rows: list[dict]) -> pd.DataFrame:
    """Run-table rows as a display DataFrame (score formatted)."""
    return pd.DataFrame(
        [
            [
                r["name"],
                r["steps"],
                _fmt_cell(r["score"]),
                r["worst track"],
                r["episodes"],
            ]
            for r in rows
        ],
        columns=list(RUN_COLUMNS),
    )


def _discover_anchors(root: str, anchors_path: str | None) -> str | None:
    """Explicit anchors path, else <root>/anchors.json when it exists."""
    if anchors_path:
        return os.path.abspath(anchors_path)
    default = os.path.join(root, "anchors.json")
    return default if os.path.isfile(default) else None


def build_app(root: str, anchors_path: str | None = None) -> gr.Blocks:
    """Build the three-tab Gradio Blocks dashboard over a runs root.

    Args:
        root: Runs directory scanned recursively for eval_record.json.
        anchors_path: Optional anchors JSON override; defaults to
            ``<root>/anchors.json`` when present.

    Returns:
        A ``gradio.Blocks`` with tabs TRACKS / COMPARE / RUNS, a header
        (runs found, anchors version, root) and a disk-rescan refresh
        button. Launch it with ``.launch(server_port=8329)`` locally or
        ``.launch(share=True)`` in Colab.
    """
    root = os.path.abspath(root)
    state: dict[str, Any] = {
        "runs": list_runs(root),
        "anchors_path": _discover_anchors(root, anchors_path),
        "run_rows": [],
    }

    def _anchors_version() -> str:
        """The loaded anchors version string, or 'none'."""
        path = state["anchors_path"]
        if path and os.path.isfile(path):
            try:
                return load_anchors(path).version
            except (ValueError, OSError):
                return "none (unreadable)"
        return "none"

    def _header() -> str:
        """Header line: runs found, anchors version, root path."""
        return (
            f"**{len(state['runs'])} runs** · anchors: "
            f"{_anchors_version()} · root: `{root}`"
        )

    def _tracks() -> list[str]:
        """Sorted union of holdout track names across runs."""
        return sorted(
            {t for ref in state["runs"] for t in tbdash._as_dict(ref.record)["holdout"]}
        )

    def _conditions() -> list[str]:
        """Sorted condition names present in the scan."""
        return sorted({condition_name(ref) for ref in state["runs"]})

    def _render_track(track: str | None, sort_by: str, sort_dir: str):
        """Map + leaderboard for the selected track and sort order."""
        tracks = _tracks()
        track = track if track in tracks else (tracks[0] if tracks else None)
        if track is None:
            return _empty_fig("no tracks found"), _track_df([])
        rows = track_table(state["runs"], track)
        if sort_by in TRACK_COLUMNS:
            reverse = sort_dir == "desc"

            def key(r: dict) -> Any:
                v = r[sort_by]
                if isinstance(v, str):
                    return v
                return v if v is not None and math.isfinite(float(v)) else -math.inf

            rows = sorted(rows, key=key, reverse=reverse)
        return track_map_figure(state["runs"], track), _track_df(rows)

    def _render_compare(methods: list[str] | None, baseline: str | None):
        """Banner + the four rliable figures for the current selection."""
        cmp = compare_data(
            state["runs"], methods or [], baseline, anchors_path=state["anchors_path"]
        )
        return (
            cmp["banner"],
            iqm_figure(cmp),
            profile_figure(cmp),
            improvement_figure(cmp),
            strip_figure(cmp),
        )

    def _render_runs():
        """Run table; remembers row order for the select handler."""
        rows = runs_table(state["runs"])
        state["run_rows"] = rows
        return _runs_df(rows)

    def _run_summary(ref: RunRef) -> str:
        """One-run summary line shown above its thumbnails."""
        data = tbdash._as_dict(ref.record)
        score = tbdash._run_score(data)
        return (
            f"**{ref.name}** · steps {tbdash._eval_step(data):,} · "
            f"score {_fmt_cell(score)} · worst track "
            f"{tbdash._worst_track(data) or '—'} · "
            f"{tbdash._run_episodes(data):,} episodes · seed "
            f"{ref.record.seed}"
        )

    def _on_run_select(evt: gr.SelectData):
        """Thumbnails + summary for the clicked RUNS row."""
        rows = state["run_rows"]
        idx = evt.index[0] if evt.index else 0
        if not rows or not (0 <= idx < len(rows)):
            return _empty_fig("select a run row"), "Select a run row."
        ref = next((r for r in state["runs"] if r.name == rows[idx]["name"]), None)
        if ref is None:
            return _empty_fig("run no longer on disk — refresh"), ""
        return run_thumbnails_figure(ref), _run_summary(ref)

    def _refresh(track, sort_by, sort_dir, methods, baseline):
        """Re-scan the disk and re-render every component."""
        state["runs"] = list_runs(root)
        state["anchors_path"] = _discover_anchors(root, anchors_path)
        tracks, conds = _tracks(), _conditions()
        track = track if track in tracks else (tracks[0] if tracks else None)
        methods = [m for m in (methods or []) if m in conds] or conds
        baseline = baseline if baseline in conds else (conds[0] if conds else None)
        best_fig, worst_fig = best_worst_figures(state["runs"])
        map_fig, table = _render_track(track, sort_by, sort_dir)
        banner, iqm, profile, improve, strip = _render_compare(methods, baseline)
        runs_df = _render_runs()
        return (
            _header(),
            gr.update(choices=tracks, value=track),
            map_fig,
            table,
            best_fig,
            worst_fig,
            gr.update(choices=conds, value=methods),
            gr.update(choices=conds, value=baseline),
            banner,
            iqm,
            profile,
            improve,
            strip,
            runs_df,
            "Select a run row to see its per-track maps.",
            _empty_fig("select a run row"),
        )

    tracks, conds = _tracks(), _conditions()
    first_track = tracks[0] if tracks else None
    best_fig, worst_fig = best_worst_figures(state["runs"])
    map_fig, track_df = _render_track(first_track, "clean", "desc")
    banner, iqm_fig, prof_fig, imp_fig, str_fig = _render_compare(
        conds, conds[0] if conds else None
    )
    runs_df = _render_runs()

    with gr.Blocks(title="DeepRacer eval dashboard") as demo:
        with gr.Row():
            header = gr.Markdown(_header())
            refresh_btn = gr.Button("↻ Refresh", scale=0)
        with gr.Tabs():
            with gr.Tab("TRACKS"):
                track_dd = gr.Dropdown(choices=tracks, value=first_track, label="Track")
                track_map = gr.Plot(value=map_fig)
                with gr.Row():
                    sort_by = gr.Dropdown(
                        choices=list(TRACK_COLUMNS),
                        value="clean",
                        label="Sort by",
                        scale=2,
                    )
                    sort_dir = gr.Radio(
                        ["desc", "asc"], value="desc", label="Order", scale=1
                    )
                track_df_ui = gr.Dataframe(
                    value=track_df,
                    headers=list(TRACK_COLUMNS),
                    interactive=False,
                    label="Per-track leaderboard",
                )
                with gr.Row():
                    best_plot = gr.Plot(value=best_fig)
                    worst_plot = gr.Plot(value=worst_fig)
            with gr.Tab("COMPARE"):
                banner_md = gr.Markdown(banner)
                with gr.Row():
                    cond_cb = gr.CheckboxGroup(
                        choices=conds, value=conds, label="Conditions"
                    )
                    base_dd = gr.Dropdown(
                        choices=conds,
                        value=conds[0] if conds else None,
                        label="Baseline",
                    )
                compare_btn = gr.Button("Update comparison")
                with gr.Row():
                    iqm_plot = gr.Plot(value=iqm_fig)
                    profile_plot = gr.Plot(value=prof_fig)
                with gr.Row():
                    improve_plot = gr.Plot(value=imp_fig)
                    strip_plot = gr.Plot(value=str_fig)
            with gr.Tab("RUNS"):
                runs_df_ui = gr.Dataframe(
                    value=runs_df,
                    headers=list(RUN_COLUMNS),
                    interactive=False,
                    label="All runs (click a row)",
                )
                run_summary = gr.Markdown("Select a run row to see its per-track maps.")
                thumbs = gr.Plot(value=_empty_fig("select a run row"))

        track_outputs = [track_map, track_df_ui]
        track_inputs = [track_dd, sort_by, sort_dir]
        track_dd.change(_render_track, track_inputs, track_outputs)
        sort_by.change(_render_track, track_inputs, track_outputs)
        sort_dir.change(_render_track, track_inputs, track_outputs)
        cmp_inputs = [cond_cb, base_dd]
        cmp_outputs = [banner_md, iqm_plot, profile_plot, improve_plot, strip_plot]
        compare_btn.click(_render_compare, cmp_inputs, cmp_outputs)
        cond_cb.change(_render_compare, cmp_inputs, cmp_outputs)
        base_dd.change(_render_compare, cmp_inputs, cmp_outputs)
        runs_df_ui.select(_on_run_select, None, [thumbs, run_summary])
        refresh_btn.click(
            _refresh,
            [track_dd, sort_by, sort_dir, cond_cb, base_dd],
            [
                header,
                track_dd,
                track_map,
                track_df_ui,
                best_plot,
                worst_plot,
                cond_cb,
                base_dd,
                banner_md,
                iqm_plot,
                profile_plot,
                improve_plot,
                strip_plot,
                runs_df_ui,
                run_summary,
                thumbs,
            ],
        )
    return demo


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry: serve the dashboard (see module docstring for Colab use).

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(
        description="Gradio dashboard over DeepRacer eval runs."
    )
    parser.add_argument(
        "--root", default="runs", help="runs directory scanned for eval_record.json"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"serve port (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--anchors",
        default=None,
        help="anchors JSON override (default <root>/anchors.json when present)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="create a public link (Colab: launch(share=True), no tunnel needed)",
    )
    args = parser.parse_args(argv)
    demo = build_app(args.root, anchors_path=args.anchors)
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()

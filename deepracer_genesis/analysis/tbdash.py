"""TensorBoard dashboard over EvalRecords: track charts, leaderboards, aggregates.

Renders the whiteboard views into stock TensorBoard: a per-track view
(``track/<track>/map`` + ``track/<track>/detail`` PNG snapshots, a per-track
scalar group, ``run/<metric>`` line charts), a tracks-leaderboard view
(ranked markdown tables plus best/worst mini-map cards) and — with fixed,
versioned anchors (:mod:`.anchors`) — rliable-style aggregate figures
(``aggregate/iqm``, ``aggregate/profile``, ``aggregate/prob_improvement``,
``aggregate/normalized_distribution``, ``aggregate/learning_curves``) built
on :mod:`.stats`.

Plotly is used ONLY for the track charts and the aggregate figures; scalars,
the custom-scalars layout, text leaderboards and hparams stay plain
TensorBoard. Stock TensorBoard cannot render arbitrary HTML inside a tab —
the Images tab is PNG-only and text cards are markdown (links and remote
images work, interactive JS does not) — so the interactive per-track plotly
pages are written to disk under ``<logdir>/plots/track/`` (entry page
``plots/index.html``, one link per track) and pointed at from the
``links/plots`` text card; a true in-TB interactive tab would require a
custom TensorBoard plugin (Python backend + JS frontend pinned to the TB
version), which is out of scope here. :func:`log_track_eval` is the
incremental entry point: call it after each completed eval of one track and
the PNG snapshots accumulate per step (TensorBoard's slider scrubs them)
while that track's single HTML page is rewritten to the latest state.
"""

from __future__ import annotations

import glob
import io
import json
import math
import os
import re
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from . import stats

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import pandas as pd
    import plotly.graph_objects as go
    from torch.utils.tensorboard import SummaryWriter

    from ..experiment.evaluator import EvalRecord
    from .anchors import Anchors

#: per-track scalar tags: ``track/<track>/<tag>`` -> holdout metric key
TRACK_SCALARS: dict[str, str] = {
    "completion": "completion_rate",
    "clean_completion": "clean_completion_rate",
    "halt_share": "halt_rate",
    "speed_mean": "mean_speed_mps",
    "progress": "mean_progress_m",
}

#: run-level aggregate tags (``run/<metric>``) charted as the per-step lines
RUN_METRICS: tuple[str, ...] = (
    "completion_rate", "clean_completion_rate", "halt_rate",
    "mean_speed_mps", "mean_progress_m", "mean_return", "mean_laps",
)

#: per-run trajectory colors for the combined map (blue first, then pink/red)
RUN_COLORS: tuple[str, ...] = (
    "#1f77b4", "deeppink", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
)

#: qualitative palette for aggregate conditions (methods)
METHOD_COLORS: tuple[str, ...] = (
    "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2",
)

#: episodes drawn per trajectory panel (keeps big telemetry renderable)
_MAX_EPISODES = 100

#: metric keys a leaderboard row scores by, in preference order
_SCORE_KEYS = ("clean_completion_rate", "completion_rate")

#: raster scale for ``fig.to_image`` PNGs logged via ``add_image``
_PNG_SCALE = 2

_PAGE_CSS = ("body{font-family:system-ui,sans-serif;margin:24px;background:"
             "#fafafa;color:#222}h1{margin-bottom:4px}.meta{color:#555;"
             "margin:2px 0}table{border-collapse:collapse;margin:10px 0}"
             "th,td{border:1px solid #ddd;padding:3px 10px;font-size:13px;"
             "text-align:left}th{background:#f0f0f0}li{margin:4px 0}"
             "a{color:#1f77b4}")


def _require_plotly() -> ModuleType:
    """Import plotly.graph_objects lazily, or explain how to install it.

    Returns:
        The ``plotly.graph_objects`` module.

    Raises:
        ImportError: With install guidance when plotly is missing.
    """
    try:
        import plotly.graph_objects as go
        return go
    except ImportError as e:                      # pragma: no cover
        raise ImportError(
            "dashboard figures need plotly + kaleido (pip install "
            "'deepracer-genesis[analysis]')") from e


def _safe_name(track: str) -> str:
    """Filesystem-safe file stem for a track name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(track))


def _as_dict(record: EvalRecord | dict) -> dict:
    """View an EvalRecord or its dict dump through one shape.

    Args:
        record: The run record, as the dataclass or its ``asdict``/JSON dump.

    Returns:
        A dict with ``spec_id``, ``spec``, ``seed``, ``group``, ``variant``,
        ``metrics``, ``eval_history`` and ``holdout`` keys (defaults filled).
    """
    keys = ("spec_id", "spec", "seed", "group", "variant", "metrics",
            "eval_history", "holdout")
    if hasattr(record, "eval_history"):
        raw = {k: getattr(record, k, None) for k in keys}
    else:
        raw = {k: record.get(k) for k in keys}
    raw["spec_id"] = raw["spec_id"] or ""
    raw["spec"] = raw["spec"] or {}
    raw["metrics"] = raw["metrics"] or {}
    raw["eval_history"] = raw["eval_history"] or []
    raw["holdout"] = raw["holdout"] or {}
    return raw


def _finite_float(v: Any) -> float | None:
    """Coerce a metric value to a finite float, or None when unusable."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _track_score(metrics: dict) -> float:
    """The headline score of one track's metrics: its clean-lap rate.

    Args:
        metrics: One track's holdout metrics (or the run-level metrics).

    Returns:
        ``clean_completion_rate`` when present and finite, else
        ``completion_rate``, else NaN.
    """
    for key in _SCORE_KEYS:
        f = _finite_float(metrics.get(key))
        if f is not None:
            return f
    return float("nan")


def _run_score(data: dict) -> float:
    """A run's headline score: the mean track score over its holdout.

    Args:
        data: The record view from :func:`_as_dict`.

    Returns:
        The mean finite track score, falling back to the run-level metrics
        score when the record has no per-track holdout; NaN when neither
        carries a usable rate.
    """
    scores = [s for s in (_track_score(m) for m in data["holdout"].values())
              if math.isfinite(s)]
    if scores:
        return float(np.mean(scores))
    return _track_score(data["metrics"])


def _worst_track(data: dict) -> str | None:
    """The lowest-scoring track of one record's holdout.

    Args:
        data: The record view from :func:`_as_dict`.

    Returns:
        The worst track's name, or None when the record has no holdout.
    """
    scored = [(s, t) for t, m in data["holdout"].items()
              if math.isfinite(s := _track_score(m))]
    if scored:
        return min(scored)[1]
    return next(iter(data["holdout"]), None)


def _run_episodes(data: dict) -> int:
    """Total episodes across a record's holdout tracks."""
    return sum(int(m.get("episodes", 0) or 0) for m in data["holdout"].values())


def _track_halts(metrics: dict) -> int:
    """Halt count of one track's metrics, derived from the rate if absent."""
    halts = metrics.get("halts")
    if halts is not None:
        return int(halts)
    episodes = int(metrics.get("episodes", 0) or 0)
    return round(float(metrics.get("halt_rate", 0.0) or 0.0) * episodes)


def _eval_step(data: dict) -> int:
    """The env-step a record's final eval belongs to.

    Args:
        data: The record view from :func:`_as_dict`.

    Returns:
        The last periodic-eval ``frames`` entry, else the spec's
        ``total_env_steps``, else 0.
    """
    for entry in reversed(data["eval_history"]):
        frames = entry.get("frames")
        if frames is not None:
            return int(frames)
    total = (data["spec"] or {}).get("total_env_steps")
    return int(total) if total is not None else 0


def episode_rule_warning(records: Iterable[EvalRecord | dict]) -> str:
    """Flag comparisons between legacy and first-attempt scores."""
    rules = set()
    for record in records:
        data = _as_dict(record)
        for metrics in data["holdout"].values() or [data["metrics"]]:
            if "episodes" in metrics or "episode_rule" in metrics:
                rules.add(metrics.get("episode_rule", "all_finished"))
    if len(rules) > 1:
        return "**Warning** Mixed episode counting rules can bias comparisons."
    return ""


def tracks_leaderboard(runs: dict[str, EvalRecord | dict]) -> list[dict]:
    """Rank the evaluation tracks across runs by mean clean-lap score.

    Args:
        runs: Run name -> ``EvalRecord`` (or its dict dump) mapping.

    Returns:
        One row per track, best first: ``track``, ``score`` (mean over the
        runs that evaluated it, NaN when none scored), ``episodes`` and
        ``halts`` (summed over runs), and ``runs`` (per-run score by name).
    """
    acc: dict[str, dict] = {}
    for name, record in runs.items():
        data = _as_dict(record)
        for track, metrics in data["holdout"].items():
            row = acc.setdefault(track, {"track": track, "scores": [],
                                         "episodes": 0, "halts": 0, "runs": {}})
            score = _track_score(metrics)
            if math.isfinite(score):
                row["scores"].append(score)
            row["runs"][name] = score
            row["episodes"] += int(metrics.get("episodes", 0) or 0)
            row["halts"] += _track_halts(metrics)
    rows = [{"track": r["track"],
             "score": float(np.mean(r["scores"])) if r["scores"] else float("nan"),
             "episodes": r["episodes"], "halts": r["halts"], "runs": r["runs"]}
            for r in acc.values()]
    rows.sort(key=lambda r: (-r["score"] if math.isfinite(r["score"])
                             else math.inf, r["track"]))
    return rows


def best_worst(runs: dict[str, EvalRecord | dict]) -> tuple[dict, dict]:
    """The best and worst evaluation track across all runs.

    Args:
        runs: Run name -> ``EvalRecord`` (or its dict dump) mapping.

    Returns:
        ``(best_row, worst_row)`` — :func:`tracks_leaderboard` rows for the
        top- and bottom-ranked tracks (the same row when only one exists).

    Raises:
        ValueError: If no run carries per-track evaluation results.
    """
    rows = tracks_leaderboard(runs)
    if not rows:
        raise ValueError("no per-track evaluation results to rank")
    return rows[0], rows[-1]


def _load_frames(track_frames_dir: str | None,
                 track: str) -> pd.DataFrame | None:
    """Load one track's per-step telemetry table when it exists.

    Args:
        track_frames_dir: Directory with the eval's ``holdout_<track>.parquet``
            files (plain ``<track>.parquet`` also matches); None disables.
        track: Track name to load.

    Returns:
        The telemetry DataFrame, or None when absent, empty or unreadable —
        callers then skip the trajectory images (graceful degradation).
    """
    if not track_frames_dir:
        return None
    for name in (f"holdout_{track}.parquet", f"{track}.parquet"):
        path = os.path.join(track_frames_dir, name)
        if os.path.exists(path):
            try:
                from .telemetry import load_telemetry
                df = load_telemetry(path)
                return df if len(df) else None
            except Exception as e:                      # noqa: BLE001
                print(f"[tbdash] telemetry for {track!r} unreadable "
                      f"({type(e).__name__}: {e}); skipping its images")
                return None
    return None


def _coerce_frames(frames: Any, track: str) -> pd.DataFrame | None:
    """Normalise a ``frames=`` argument to one track's telemetry table.

    Args:
        frames: DataFrame, path to a telemetry parquet, or None.
        track: Track name to filter multi-track tables to.

    Returns:
        The single-track DataFrame, or None when there is nothing to draw.
    """
    if frames is None:
        return None
    if isinstance(frames, str):
        from .telemetry import load_telemetry
        df = load_telemetry(frames)
    else:
        df = frames
    if df is None or len(df) == 0:
        return None
    return df[df["track"] == track] if "track" in df.columns else df


# --------------------------------------------------------------------------
# plotly rendering primitives (track charts + aggregates only)
# --------------------------------------------------------------------------

def _png_bytes(fig: go.Figure) -> bytes:
    """Rasterise a figure to PNG bytes at the dashboard's fixed scale."""
    return fig.to_image(format="png", scale=_PNG_SCALE)


def _png_to_hwc(png: bytes) -> np.ndarray:
    """Decode PNG bytes to an ``(H, W, 3)`` uint8 array for ``add_image``."""
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def _add_image_png(writer: SummaryWriter, tag: str, png: bytes,
                   step: int) -> None:
    """Log kaleido PNG bytes through ``add_image`` (torch wants an array)."""
    writer.add_image(tag, _png_to_hwc(png), step, dataformats="HWC")


def _map_layout(fig: go.Figure, title: str, *, width: int = 760,
                height: int = 640, legend: bool = True) -> go.Figure:
    """Apply the shared map layout: equal aspect, hidden axes, top legend.

    Args:
        fig: Figure to style in place.
        title: Figure title (may contain ``<br><sup>…`` subtitle markup).
        width: Layout width in px (fixes the PNG size at ``scale``).
        height: Layout height in px.
        legend: Whether to show the legend.

    Returns:
        The same figure, styled.
    """
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        width=width, height=height,
        margin={"l": 8, "r": 8, "t": 64, "b": 8},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                    "xanchor": "right", "x": 1, "bgcolor": "rgba(255,255,255,0.7)"},
        xaxis={"visible": False, "scaleanchor": "y", "scaleratio": 1,
                   "constraintoward": "center"},
        yaxis={"visible": False},
    )
    return fig


def _plain_layout(fig: go.Figure, title: str, *, width: int = 900,
                  height: int = 460) -> go.Figure:
    """Apply the shared non-map layout (titled, light template)."""
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        width=width, height=height,
        margin={"l": 60, "r": 24, "t": 80, "b": 52},
    )
    return fig


def _agg_layout(fig: go.Figure, title: str, *, width: int = 900,
                height: int = 540) -> go.Figure:
    """Apply the shared aggregate-figure layout (titled, horizontal legend)."""
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        width=width, height=height,
        margin={"l": 60, "r": 24, "t": 96, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                    "xanchor": "left", "x": 0},
    )
    return fig


def _subtitle(title: str, note: str) -> str:
    """Combine a figure title with the anchors-version subtitle line."""
    return f"{title}<br><sup>{note}</sup>" if note else title


def _add_outline(fig: go.Figure, route: np.ndarray) -> None:
    """Draw the track borders + first waypoint under a plotly map.

    Args:
        fig: Target figure.
        route: ``(W, 6)`` route array from ``trackplots._route``.
    """
    go = _require_plotly()
    for cols in (slice(2, 4), slice(4, 6)):
        border = np.vstack([route[:, cols], route[:1, cols]])
        fig.add_trace(go.Scatter(
            x=border[:, 0], y=border[:, 1], mode="lines",
            line={"color": "#8c8c8c", "width": 1.2},
            showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[float(route[0, 0])], y=[float(route[0, 1])], mode="markers",
        marker={"color": "#4d4d4d", "size": 5},
        showlegend=False, hoverinfo="skip"))


def _start_finish_x(fig: go.Figure, route: np.ndarray) -> None:
    """Mark the start/finish waypoint with the whiteboard's X."""
    go = _require_plotly()
    fig.add_trace(go.Scatter(
        x=[float(route[0, 0])], y=[float(route[0, 1])], mode="markers",
        marker={"symbol": "x", "size": 12, "color": "black",
                    "line": {"width": 2.4, "color": "black"}},
        showlegend=False, hoverinfo="skip", name="start/finish"))


def _episode_polylines(d: pd.DataFrame, color_by: str,
                       max_episodes: int | None,
                       ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per-episode ``(points, values)`` polylines from trackplots segments.

    Args:
        d: Telemetry DataFrame filtered to one track.
        color_by: Column supplying the per-step color values.
        max_episodes: Cap on episodes returned.

    Returns:
        One ``(points, values)`` pair per drawable episode: ``(N, 2)`` poses
        and ``(N-1,)`` color values.
    """
    from . import trackplots

    out = []
    for segments, values in trackplots._episode_segments(d, color_by,
                                                         max_episodes):
        pts = np.concatenate([segments[:, 0, :], segments[-1:, 1, :]], axis=0)
        out.append((pts, np.asarray(values, dtype=float)))
    return out


def _stitch(polys: Sequence[Any]) -> np.ndarray:
    """Concatenate 1-D arrays with NaN gaps so one trace draws them all."""
    parts: list[np.ndarray] = []
    for arr in polys:
        parts.append(np.asarray(arr, dtype=float))
        parts.append(np.array([np.nan]))
    return np.concatenate(parts) if parts else np.zeros(0)


def _track_map_figure(df: pd.DataFrame, track: str, *,
                      title: str | None = None) -> go.Figure:
    """One run's trajectory map: speed-colored poses over the outline.

    Args:
        df: The track's per-step telemetry table.
        track: Registered track name (its route draws the outline).
        title: Optional figure title override.

    Returns:
        The plotly figure.
    """
    go = _require_plotly()
    from . import trackplots

    d = df[df["track"] == track] if "track" in df.columns else df
    route = trackplots._route(track)
    fig = go.Figure()
    _add_outline(fig, route)
    polys = _episode_polylines(d, "speed", _MAX_EPISODES)
    if polys:
        fig.add_trace(go.Scatter(
            x=_stitch([p[:, 0] for p, _ in polys]),
            y=_stitch([p[:, 1] for p, _ in polys]),
            mode="lines", line={"color": "rgba(110,110,110,0.7)", "width": 1.0},
            showlegend=False, hoverinfo="skip"))
        mx, my, mc = [], [], []
        for pts, vals in polys:
            mx.append(pts[:, 0])
            my.append(pts[:, 1])
            c = np.full(len(pts), np.nan)
            c[:-1] = vals
            mc.append(c)
        fig.add_trace(go.Scatter(
            x=_stitch(mx), y=_stitch(my), mode="markers",
            marker={"size": 2.8, "color": _stitch(mc), "colorscale": "Viridis",
                        "showscale": True,
                        "colorbar": {"title": "speed<br>(m/s)", "thickness": 10,
                                      "len": 0.75}},
            customdata=_stitch(mc), name="speed",
            hovertemplate="speed %{customdata:.2f} m/s<extra></extra>"))
    _start_finish_x(fig, route)
    return _map_layout(
        fig, title or f"{track} — trajectories by speed (X = start/finish)")


def _runs_map_figure(frames: dict[str, pd.DataFrame], track: str,
                     ) -> go.Figure | None:
    """Combined per-track map: one colored trajectory path per run.

    Args:
        frames: Run name -> that run's telemetry table for ``track``.
        track: Registered track name.

    Returns:
        The plotly figure, or None when no run has drawable rows.
    """
    go = _require_plotly()
    from . import trackplots

    route = trackplots._route(track)
    fig = go.Figure()
    _add_outline(fig, route)
    drawn = False
    for i, (run_name, df) in enumerate(sorted(frames.items())):
        d = df[df["track"] == track] if "track" in df.columns else df
        color = RUN_COLORS[i % len(RUN_COLORS)]
        try:
            polys = _episode_polylines(d, "speed", _MAX_EPISODES)
        except (KeyError, ValueError) as e:
            print(f"[tbdash] run {run_name!r} undrawable on {track!r} "
                  f"({type(e).__name__}: {e})")
            polys = []
        if polys:
            fig.add_trace(go.Scatter(
                x=_stitch([p[:, 0] for p, _ in polys]),
                y=_stitch([p[:, 1] for p, _ in polys]),
                mode="lines", line={"color": color, "width": 1.5},
                name=run_name))
            drawn = True
        else:
            fig.add_trace(go.Scatter(x=[], y=[], mode="lines", name=run_name,
                                     line={"color": color, "width": 1.6}))
    if not drawn:
        return None
    _start_finish_x(fig, route)
    return _map_layout(fig, f"{track} — runs map (X = start/finish)")


#: marker style per termination category: (label, symbol, size). The colour
#: stays the run's own, so a marker still reads as belonging to its path.
_END_MARK_STYLE = {
    "exit": ("exit", "x", 7),
    "timeout": ("timeout", "circle-open", 6),
    "unknown": ("end (reason unrecorded)", "circle-open", 6),
}


def _end_markers(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One run's episode-end rows, grouped by how each episode ended.

    Only episodes that actually terminated inside the window contribute: a
    tail the recording window censored is not a halt, and drawing it invented
    one marker per env per track. Markers sit on the last row BEFORE the
    terminal one, because the terminal row of a reset episode carries the
    respawn pose.

    Args:
        d: One run's telemetry rows for a track (any schema version).

    Returns:
        ``{category: rows}`` over the categories in :data:`_END_MARK_STYLE`,
        each frame carrying ``term_reason``; empty frames where a category has
        no rows.
    """
    import pandas as pd

    from .telemetry import episode_ends

    out: dict[str, list[pd.DataFrame]] = {k: [] for k in _END_MARK_STYLE}
    ends = episode_ends(d)
    if len(ends):
        for cat, rows in ends.groupby("term_category", observed=True):
            if cat in out:
                out[cat].append(rows)
    if "off_track" in d.columns:
        # a cost-mode run does not terminate on a corridor departure: mark
        # those steps too, under the exit style, or the chart drops them
        stray = d[d["off_track"].astype(bool)]
        if "done" in stray.columns:
            stray = stray[~stray["done"].astype(bool)]
        if len(stray):
            out["exit"].append(stray.assign(term_reason="off_track"))
    return {k: (pd.concat(v) if v else ends.iloc[0:0]) for k, v in out.items()}


def _lap_x(d: pd.DataFrame) -> np.ndarray:
    """Lap-progress x-axis for one sorted telemetry slice.

    Args:
        d: Telemetry rows sorted by ``(env, episode, step)``.

    Returns:
        ``(N,)`` progress along the lap in metres — ``progress_m`` when the
        column exists, else the per-episode cumulative ``progress_delta``,
        else the row index.
    """
    if "progress_m" in d.columns:
        return d["progress_m"].to_numpy(dtype=float)
    if "progress_delta" in d.columns:
        return (d.groupby(["env", "episode"], observed=True)["progress_delta"]
                 .cumsum().to_numpy(dtype=float))
    return np.arange(len(d), dtype=float)


def _track_detail_figure(frames: pd.DataFrame | dict[str, pd.DataFrame],
                         track: str, *, title: str | None = None,
                         ) -> go.Figure | None:
    """Per-track detail chart: speed along the lap with halt marks.

    Args:
        frames: One run's telemetry table, or run name -> table mapping
            (drawn as one colored line per run).
        track: Registered track name.
        title: Optional figure title override.

    Returns:
        The plotly figure, or None when nothing is drawable.
    """
    go = _require_plotly()
    items = (sorted(frames.items()) if isinstance(frames, dict)
             else [(track, frames)])
    fig = go.Figure()
    drew = False
    for i, (name, df) in enumerate(items):
        d = df[df["track"] == track] if "track" in df.columns else df
        if d.empty or "speed" not in d.columns:
            continue
        d = d.sort_values(["env", "episode", "step"])
        color = RUN_COLORS[i % len(RUN_COLORS)]
        nd = d[~d["done"]] if "done" in d.columns else d
        if len(nd) >= 2:
            x, y = _lap_x(nd), nd["speed"].to_numpy(dtype=float)
            if {"env", "episode"} <= set(nd.columns):
                env = nd["env"].to_numpy()
                ep = nd["episode"].to_numpy()
                new = np.empty(len(nd), dtype=bool)
                new[0] = True
                new[1:] = (env[1:] != env[:-1]) | (ep[1:] != ep[:-1])
                at = np.nonzero(new[1:])[0] + 1
                x = np.insert(x, at, np.nan)
                y = np.insert(y, at, np.nan)
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name,
                                     line={"color": color, "width": 1.3}))
            drew = True
        marks = _end_markers(d)
        for cat, mk in marks.items():
            if not len(mk):
                continue
            label, symbol, size = _END_MARK_STYLE[cat]
            fig.add_trace(go.Scatter(
                x=_lap_x(mk), y=mk["speed"].to_numpy(dtype=float),
                mode="markers", name=label, showlegend=(i == 0),
                marker={"symbol": symbol, "size": size, "color": color,
                        "line": {"width": 1.6, "color": "black"}},
                customdata=mk["term_reason"].astype(str).to_numpy(),
                hovertemplate=("%{x:.1f} m — %{customdata}"
                               f"<extra>{name}</extra>")))
            drew = True
    if not drew:
        return None
    fig.update_layout(xaxis_title="lap progress (m)", yaxis_title="speed (m/s)")
    return _plain_layout(
        fig, title or f"{track} — speed along the lap "
                      "(x = exit, o = timeout, o grey = end, reason unrecorded)")


def _worst_episode_figure(df: pd.DataFrame, track: str) -> go.Figure | None:
    """The run's lowest-completion episode on the track, halt point marked.

    Args:
        df: The track's per-step telemetry table.
        track: Registered track name.

    Returns:
        The plotly figure, or None when no episode is drawable.
    """
    go = _require_plotly()
    from . import trackplots
    from .telemetry import episode_agg

    d = df[df["track"] == track] if "track" in df.columns else df
    agg = episode_agg(d)
    if agg.empty:
        return None
    worst = agg.loc[agg["completion"].idxmin()]
    env, ep = int(worst["env"]), int(worst["episode"])
    g = d[(d["env"] == env) & (d["episode"] == ep) & ~d["done"]]
    g = g.sort_values("step")
    if len(g) < 2:
        return None
    route = trackplots._route(track)
    fig = go.Figure()
    _add_outline(fig, route)
    fig.add_trace(go.Scatter(
        x=g["x"].to_numpy(), y=g["y"].to_numpy(), mode="lines",
        line={"color": "crimson", "width": 2.0}, name="worst episode"))
    # the halt (or truncation) point: the episode's last recorded pose
    fig.add_trace(go.Scatter(
        x=[float(g["x"].iloc[-1])], y=[float(g["y"].iloc[-1])],
        mode="markers",
        marker={"symbol": "x", "size": 12, "color": "black",
                    "line": {"width": 2.4, "color": "black"}},
        showlegend=False, hoverinfo="skip"))
    return _map_layout(
        fig, f"{track} — worst episode (env {env}, ep {ep}): "
             f"{float(worst['completion']):.0%} of lap, X = halt")


def _track_card_figure(track: str, label: str, row: dict) -> go.Figure | None:
    """Mini-map leaderboard card: outline, driving direction, score caption.

    Args:
        track: Registered track name whose route draws the outline.
        label: Card heading (``"BEST"`` / ``"WORST"``).
        row: The track's leaderboard row (``score``, ``episodes`` caption).

    Returns:
        The plotly figure, or None when the track has no route in the
        catalog.
    """
    go = _require_plotly()
    from . import trackplots

    try:
        route = trackplots._route(track)
    except (KeyError, OSError) as e:
        print(f"[tbdash] no route for {label.lower()} card {track!r} "
              f"({type(e).__name__}: {e}); skipping it")
        return None
    fig = go.Figure()
    _add_outline(fig, route)
    center = route[:, 0:2]
    direction = np.roll(center, -1, axis=0) - center
    angle = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))
    stride = max(1, len(center) // 14)
    fig.add_trace(go.Scatter(
        x=center[::stride, 0], y=center[::stride, 1], mode="markers",
        marker={"symbol": "arrow-bar-right", "size": 11, "color": "#1f77b4",
                    "angle": angle[::stride]},
        showlegend=False, hoverinfo="skip"))
    score = row.get("score", float("nan"))
    score_txt = "n/a" if not math.isfinite(score) else f"{score:.2f}"
    return _map_layout(
        fig, f"{label} — {track}<br><sup>{score_txt} clean-lap · "
             f"{int(row.get('episodes', 0)):,} episodes</sup>",
        width=560, height=460, legend=False)


def _track_card_image(track: str, label: str, row: dict) -> np.ndarray | None:
    """Mini-map leaderboard card as an image array.

    Args:
        track: Registered track name whose route draws the outline.
        label: Card heading (``"BEST"`` / ``"WORST"``).
        row: The track's leaderboard row (``score``, ``episodes`` caption).

    Returns:
        ``(H, W, 3)`` uint8 RGB array for ``add_image(..., dataformats="HWC")``,
        or None when the track has no route in the catalog.
    """
    fig = _track_card_figure(track, label, row)
    if fig is None:
        return None
    return _png_to_hwc(_png_bytes(fig))


def _history_figure(track: str, entries: Sequence[dict]) -> go.Figure | None:
    """Eval-history chart of one track: clean-lap score per step per run.

    Args:
        track: Track name (figure title).
        entries: Sidecar entries (``run``, ``step``, ``score`` keys).

    Returns:
        The plotly figure, or None when no entry carries a finite score.
    """
    go = _require_plotly()
    by_run: dict[str, tuple[list[int], list[float]]] = {}
    for e in entries:
        s = e.get("score")
        if s is None or not math.isfinite(float(s)):
            continue
        xs, ys = by_run.setdefault(str(e.get("run", "?")), ([], []))
        xs.append(int(e.get("step", 0)))
        ys.append(float(s))
    if not by_run:
        return None
    fig = go.Figure()
    for i, (run, (xs, ys)) in enumerate(sorted(by_run.items())):
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", name=run,
            line={"color": RUN_COLORS[i % len(RUN_COLORS)], "width": 2}))
    fig.update_layout(xaxis_title="step", yaxis_title="clean-lap score")
    return _plain_layout(fig, f"{track} — eval history", height=380)


# --------------------------------------------------------------------------
# per-track HTML pages + entry index (the interactive side, off-TB)
# --------------------------------------------------------------------------

def _track_dir(logdir: str) -> str:
    """The ``<logdir>/plots/track`` directory (created)."""
    d = os.path.join(logdir, "plots", "track")
    os.makedirs(d, exist_ok=True)
    return d


def _sidecar_path(logdir: str, track: str) -> str:
    """The accumulated-evals sidecar JSON path of one track."""
    return os.path.join(_track_dir(logdir), _safe_name(track) + ".json")


def _read_sidecar(logdir: str, track: str) -> list[dict]:
    """Read a track's accumulated eval entries (empty when absent/corrupt)."""
    path = _sidecar_path(logdir, track)
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return list(data.get("entries", []))
    except (OSError, ValueError) as e:
        print(f"[tbdash] sidecar for {track!r} unreadable "
              f"({type(e).__name__}: {e}); starting fresh")
        return []


def _write_sidecar(logdir: str, track: str, entries: Sequence[dict]) -> None:
    """Persist a track's accumulated eval entries."""
    with open(_sidecar_path(logdir, track), "w", encoding="utf-8") as f:
        json.dump({"track": track, "entries": list(entries)}, f, indent=1)


def _append_track_entry(logdir: str, track: str, entry: dict) -> list[dict]:
    """Append one eval entry to a track's sidecar, replacing equal (run, step).

    Args:
        logdir: Dashboard/run logdir hosting ``plots/track/``.
        track: Track name.
        entry: Dict with ``run``, ``step``, ``score``, ``episodes``,
            ``halts`` keys.

    Returns:
        The full entry list after the append.
    """
    entries = _read_sidecar(logdir, track)
    key = (str(entry.get("run")), int(entry.get("step", 0)))
    entries = [e for e in entries
               if (str(e.get("run")), int(e.get("step", 0))) != key]
    entries.append(entry)
    _write_sidecar(logdir, track, entries)
    return entries


def _write_track_page(logdir: str, track: str,
                      figs: Sequence[go.Figure | None],
                      entries: Sequence[dict], *, meta: str = "") -> str:
    """Rewrite one track's interactive HTML page from figures + history.

    Args:
        logdir: Dashboard/run logdir hosting ``plots/track/``.
        track: Track name (page title).
        figs: Plotly figures to embed, in order (None entries skipped).
        entries: Accumulated eval entries for the history table.
        meta: Extra header text (e.g. anchors version).

    Returns:
        The page's absolute path ``<logdir>/plots/track/<track>.html``.
    """
    import plotly.io as pio

    frags = []
    first = True
    for f in figs:
        if f is None:
            continue
        frags.append(pio.to_html(
            f, include_plotlyjs=("cdn" if first else False), full_html=False,
            default_width="100%", default_height="600px"))
        first = False
    rows = []
    for e in reversed(list(entries)):
        s = e.get("score")
        s_txt = "—" if s is None or not math.isfinite(float(s)) \
            else f"{float(s):.3f}"
        rows.append(f"<tr><td>{e.get('run', '?')}</td>"
                    f"<td>{e.get('step', 0)}</td><td>{s_txt}</td>"
                    f"<td>{e.get('episodes', 0)}</td>"
                    f"<td>{e.get('halts', 0)}</td></tr>")
    runs = sorted({str(e.get("run", "?")) for e in entries})
    html = f"""<!DOCTYPE html>
<html lang='en'><head><meta charset='utf-8'>
<title>{track} — track evals</title><style>{_PAGE_CSS}</style></head>
<body>
<h1>{track}</h1>
<p class='meta'>{len(entries)} logged evals · runs: {', '.join(runs) or '—'}{meta}</p>
<table><thead><tr><th>run</th><th>step</th><th>score</th><th>episodes</th>
<th>halts</th></tr></thead><tbody>
{''.join(rows)}
</tbody></table>
{''.join(frags)}
<p class='meta'>Rewritten on every logged eval of this track by
<code>deepracer_genesis.analysis.tbdash.log_track_eval</code>.</p>
</body></html>
"""
    path = os.path.join(_track_dir(logdir), _safe_name(track) + ".html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def _write_index_meta(logdir: str, header_lines: Sequence[str]) -> None:
    """Persist the entry-page header lines for later cheap regenerations."""
    plots = os.path.join(logdir, "plots")
    os.makedirs(plots, exist_ok=True)
    with open(os.path.join(plots, "_index_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump({"header": list(header_lines)}, f)


def _write_track_index(logdir: str) -> str:
    """Regenerate ``plots/index.html``: one link per track page.

    Scans the per-track sidecars, so repeated calls (or calls after
    :func:`log_track_eval`) never duplicate entries.

    Args:
        logdir: Dashboard/run logdir hosting ``plots/``.

    Returns:
        The index page's absolute path.
    """
    track_dir = _track_dir(logdir)
    header: list[str] = []
    meta_path = os.path.join(logdir, "plots", "_index_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                header = list(json.load(f).get("header", []))
        except (OSError, ValueError):
            header = []
    cards = []
    all_runs: set[str] = set()
    for path in sorted(glob.glob(os.path.join(track_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        track = data.get("track") or os.path.splitext(
            os.path.basename(path))[0]
        entries = data.get("entries", [])
        runs = sorted({str(e.get("run", "?")) for e in entries})
        all_runs.update(runs)
        href = f"track/{_safe_name(track)}.html"
        runs_txt = f" · runs: {', '.join(runs)}" if runs else ""
        cards.append(f"<li><a href='{href}'>{track}</a> — "
                     f"{len(entries)} evals{runs_txt}</li>")
    if not header and all_runs:
        header = [f"runs: {', '.join(sorted(all_runs))}"]
    esc_meta = "".join(f"<p class='meta'>{h}</p>" for h in header)
    html = f"""<!DOCTYPE html>
<html lang='en'><head><meta charset='utf-8'>
<title>DeepRacer Genesis — track evals</title><style>{_PAGE_CSS}</style></head>
<body>
<h1>DeepRacer Genesis — track evals</h1>
{esc_meta}
<p class='meta'>Interactive plotly pages, one per track — open this file
directly (double-click, no server). TensorBoard shows PNG snapshots under
IMAGES; its <code>links/plots</code> text card points here.</p>
<ul>
{''.join(cards)}
</ul>
</body></html>
"""
    out = os.path.join(logdir, "plots", "index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return out


# --------------------------------------------------------------------------
# markdown leaderboards + TB plumbing
# --------------------------------------------------------------------------

def _fmt(value: float | None, nd: int = 3) -> str:
    """Format a score cell: fixed decimals, or an em dash when unusable."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{nd}f}"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a GitHub-style markdown table for the TensorBoard text plugin."""
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _tracks_leaderboard_md(runs: dict[str, EvalRecord | dict]) -> str:
    """The ranked tracks table: track | score | episodes | halts | per-run."""
    rows = tracks_leaderboard(runs)
    run_names = list(runs)
    headers = ["#", "track", "score", "episodes", "halts", *run_names]
    body = []
    for i, r in enumerate(rows, 1):
        label = r["track"]
        if i == 1:
            label = f"**{label}** (best)"
        elif i == len(rows):
            label = f"{label} (worst)"
        body.append([str(i), label, _fmt(r["score"]), f"{r['episodes']:,}",
                     f"{r['halts']:,}",
                     *[_fmt(r["runs"].get(n)) for n in run_names]])
    return ("### TRACKS LEADERBOARD — ranked by clean-lap score\n\n"
            + _md_table(headers, body))


def _runs_leaderboard_md(runs: dict[str, EvalRecord | dict]) -> str:
    """The per-run table: run | score | episodes | worst track."""
    entries = []
    for name, record in runs.items():
        data = _as_dict(record)
        entries.append({"run": name, "score": _run_score(data),
                        "episodes": _run_episodes(data),
                        "worst": _worst_track(data) or "—"})
    entries.sort(key=lambda e: (-e["score"] if math.isfinite(e["score"])
                                else math.inf, e["run"]))
    body = [[str(i), e["run"], _fmt(e["score"]), f"{e['episodes']:,}",
             e["worst"]] for i, e in enumerate(entries, 1)]
    return ("### RUNS LEADERBOARD — mean clean-lap score across tracks\n\n"
            + _md_table(["#", "run", "score", "episodes", "worst track"], body))


def _custom_scalars_layout(tracks: Sequence[str]) -> dict:
    """The custom-scalars layout: one multiline chart per track + run lines."""
    return {
        "tracks": {t: ["Multiline", [f"track/{t}/{tag}" for tag in TRACK_SCALARS]]
                   for t in tracks},
        "runs": {"run": ["Multiline", [f"run/{m}" for m in RUN_METRICS]]},
    }


def _log_hparams(writer: SummaryWriter,
                 runs: dict[str, EvalRecord | dict]) -> None:
    """Record run name -> score/worst-track hparams when the writer can.

    Args:
        writer: The root dashboard writer (hparams land in each run's dir).
        runs: Run name -> record mapping.
    """
    for name, record in runs.items():
        data = _as_dict(record)
        score = _run_score(data)
        hparams: dict[str, Any] = {
            "run": name,
            "worst_track": _worst_track(data) or "-",
            "seed": data["seed"] if data["seed"] is not None else "unknown",
            "spec_id": str(data["spec_id"]),
        }
        metrics = {"dashboard/score": float(score) if math.isfinite(score) else 0.0,
                   "dashboard/episodes": float(_run_episodes(data))}
        try:
            writer.add_hparams(hparams, metrics, run_name=name)
        except TypeError:                     # older writers name it `name=`
            try:
                writer.add_hparams(hparams, metrics, name=name)
            except Exception as e:            # noqa: BLE001
                print(f"[tbdash] hparams for {name!r} skipped "
                      f"({type(e).__name__}: {e})")
        except Exception as e:                # noqa: BLE001 — no session, etc.
            print(f"[tbdash] hparams for {name!r} skipped "
                  f"({type(e).__name__}: {e})")


# --------------------------------------------------------------------------
# rliable-style aggregate figures (need fixed, versioned anchors)
# --------------------------------------------------------------------------

def _method_of(run_name: str, data: dict) -> str:
    """A run's condition/method label: variant, else group, else run name."""
    return str(data["variant"] or data["group"] or run_name)


def _method_scores(
    records: Iterable[tuple[str, dict]], resampling: str
) -> dict[str, dict[str, Any]]:
    """Collect (method, record) pairs for one round without inventing seed IDs."""
    stats._validate_resampling(resampling)
    out: dict[str, dict[str, Any]] = {}
    seen: dict[str, set[int]] = {}
    for method, data in records:
        holdout = data["holdout"]
        per = out.setdefault(method, {})
        if resampling == "seeds":
            seed = data["seed"]
            if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
                raise ValueError(f"{method!r} needs an integer training seed per run")
            seeds = seen.setdefault(method, set())
            if seed in seeds:
                raise ValueError(
                    f"{method!r} has duplicate training seed {seed}. "
                    "Supply one record per seed in a single round."
                )
            if not holdout or (seeds and per.keys() != holdout.keys()):
                raise ValueError(
                    f"{method!r} seed {seed} needs scores on the same fixed tracks "
                    "as every other seed in this round"
                )
            seeds.add(seed)
        for track, metrics in holdout.items():
            score = _track_score(metrics)
            if resampling == "seeds":
                if not math.isfinite(score):
                    raise ValueError(
                        f"{method!r} track {track!r} lacks a score for seed {seed}"
                    )
                per.setdefault(track, {})[seed] = score
            elif math.isfinite(score):
                per.setdefault(track, []).append(score)
    return {m: per for m, per in out.items() if per}


def _resolve_anchors(tasks: Sequence[str], anchors: str | None, floor: Any,
                     ceiling: Any) -> tuple[Anchors | None, dict[str, float],
                                            dict[str, float], str] | None:
    """Build per-task floor/ceiling dicts from the anchors file or kwargs.

    Args:
        tasks: Aggregate task order (track names).
        anchors: Path to an :mod:`.anchors` JSON file (preferred), or None.
        floor: Ad-hoc lower anchor: mapping task -> value, array aligned to
            ``tasks``, or callable task -> value; ignored when ``anchors`` is
            given.
        ceiling: Ad-hoc upper anchor, same shapes as ``floor``.

    Returns:
        ``(loaded_anchors_or_None, floor_dict, ceiling_dict, version_label)``
        or None when no anchors were supplied at all. Tracks missing from
        the source get NaN anchors and are masked downstream — never filled
        from the cohort being plotted.

    Raises:
        ValueError: If the anchors file is invalid, only one of
            ``floor``/``ceiling`` is given, or ad-hoc anchors mismatch the
            task count.
    """
    if anchors is not None:
        from .anchors import load_anchors

        a = load_anchors(anchors, tracks=tasks)
        lo, hi = a.arrays(tasks)
        return (a, dict(zip(tasks, lo)), dict(zip(tasks, hi)),
                f"anchors {a.version}")
    if (floor is None) != (ceiling is None):
        raise ValueError("floor and ceiling must be given together")
    if floor is None:
        return None
    lo = stats._resolve_anchor(floor, list(tasks), True, "floor")
    hi = stats._resolve_anchor(ceiling, list(tasks), True, "ceiling")
    return (None, dict(zip(tasks, lo)), dict(zip(tasks, hi)),
            "ad-hoc anchors (unversioned)")


def _iqm_figure(table: dict[str, dict], baseline: str | None,
                note: str) -> go.Figure:
    """IQM bars + stratified-bootstrap CIs, mean/median markers, baseline line.

    Args:
        table: :func:`.stats.aggregate_table` output (method -> stats).
        baseline: Method whose IQM draws the dashed reference line, or None.
        note: Anchors subtitle text.

    Returns:
        The plotly figure.
    """
    go = _require_plotly()
    methods = sorted(table)

    def _num(v: float) -> float | None:
        return None if v is None or not math.isfinite(v) else float(v)

    iqms = [_num(table[m]["iqm"]) for m in methods]
    err_up = [_num(max(table[m]["ci"][1] - table[m]["iqm"], 0.0))
              if math.isfinite(table[m]["iqm"]) else None for m in methods]
    err_dn = [_num(max(table[m]["iqm"] - table[m]["ci"][0], 0.0))
              if math.isfinite(table[m]["iqm"]) else None for m in methods]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=methods, y=iqms, name="IQM",
        marker_color=[METHOD_COLORS[i % len(METHOD_COLORS)]
                      for i in range(len(methods))],
        error_y={"type": "data", "symmetric": False, "array": err_up,
                     "arrayminus": err_dn, "color": "#222", "thickness": 2, "width": 6},
        text=[f"{table[m]['n_runs']} scores" for m in methods],
        textposition="outside"))
    fig.add_trace(go.Scatter(
        x=methods, y=[_num(table[m]["mean"]) for m in methods],
        mode="markers", name="mean",
        marker={"symbol": "diamond", "size": 10, "color": "#F58518",
                    "line": {"width": 1, "color": "#333"}}))
    fig.add_trace(go.Scatter(
        x=methods, y=[_num(table[m]["median"]) for m in methods],
        mode="markers", name="median",
        marker={"symbol": "line-ns-open", "size": 12, "color": "#54A24B",
                    "line": {"width": 2, "color": "#333"}}))
    fig.update_layout(yaxis_title="IQM (normalized score)")
    if baseline and baseline in table and math.isfinite(table[baseline]["iqm"]):
        fig.add_hline(y=table[baseline]["iqm"], line_dash="dash",
                      line_color="#888",
                      annotation_text=f"baseline {baseline} IQM",
                      annotation_position="bottom right")
    return _agg_layout(fig, _subtitle(
        "Normalized IQM with 95% stratified bootstrap CI", note))


def _profile_figure(norm_by_method: dict[str, dict[str, Any]],
                    note: str) -> go.Figure:
    """Performance profile: fraction of runs at or above tau, per condition.

    Args:
        norm_by_method: Method -> task -> normalized scores (kept tasks).
        note: Anchors subtitle text.

    Returns:
        The plotly figure.
    """
    go = _require_plotly()
    flat = np.concatenate([
        stats._score_array(v) for per in norm_by_method.values() for v in per.values()
    ])
    lo_t = min(0.0, float(np.nanmin(flat))) if flat.size else 0.0
    hi_t = max(1.0, float(np.nanmax(flat))) if flat.size else 1.0
    taus = np.linspace(lo_t, hi_t, 25)
    prof = stats.performance_profile(
        {m: v for m, v in norm_by_method.items() if v}, taus
    )
    fig = go.Figure()
    for i, (method, fracs) in enumerate(sorted(prof.items())):
        fig.add_trace(go.Scatter(
            x=taus, y=fracs, mode="lines", name=method,
            line={"color": METHOD_COLORS[i % len(METHOD_COLORS)], "width": 2.2}))
    fig.update_layout(xaxis_title="τ (normalized score)",
                      yaxis_title="fraction of runs ≥ τ",
                      yaxis_range=[-0.02, 1.02])
    return _agg_layout(fig, _subtitle("Performance profile", note))


def _prob_improvement_figure(norm_by_method: dict[str, dict[str, Any]],
                             baseline: str, note: str, n_boot: int,
                             seed: int, resampling: str) -> go.Figure | None:
    """P(improvement over the baseline) per condition, with bootstrap CIs.

    Args:
        norm_by_method: Method -> task -> normalized scores (kept tasks).
        baseline: Method every other condition is paired against.
        note: Anchors subtitle text.
        n_boot: Bootstrap replicates per pair.
        seed: RNG seed.
        resampling: Bootstrap protocol for both arms.

    Returns:
        The figure if at least one comparison is possible.
    """
    go = _require_plotly()
    b = norm_by_method[baseline]
    methods, probs, ups, dns = [], [], [], []
    for m in sorted(norm_by_method):
        if m == baseline:
            continue
        try:
            r = stats.prob_improvement(
                norm_by_method[m], b, n_boot=n_boot, seed=seed, resampling=resampling
            )
        except ValueError as error:
            print(f"[tbdash] comparison {m} vs {baseline} skipped — {error}")
            continue
        methods.append(m)
        probs.append(r["prob"])
        ups.append(max(r["ci"][1] - r["prob"], 0.0))
        dns.append(max(r["prob"] - r["ci"][0], 0.0))
    if not methods:
        return None
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=methods, x=probs, orientation="h", name="P(improvement)",
        marker_color=[METHOD_COLORS[i % len(METHOD_COLORS)]
                      for i in range(len(methods))],
        error_x={"type": "data", "symmetric": False, "array": ups, "arrayminus": dns,
                     "color": "#222", "thickness": 2, "width": 6},
        text=[f"{p:.2f}" for p in probs], textposition="outside"))
    fig.add_vline(x=0.5, line_dash="dash", line_color="#888",
                  annotation_text="no difference",
                  annotation_position="top")
    fig.update_layout(xaxis_title=f"P(improvement over {baseline})",
                      xaxis_range=[-0.03, 1.05])
    return _agg_layout(fig, _subtitle(
        "Probability of improvement vs the baseline", note), height=480)


def _normalized_distribution_figure(
        score_by: dict[str, dict[str, Any]],
        norm_by_method: dict[str, dict[str, Any]],
        note: str) -> go.Figure:
    """Per-track violins of every run's score, raw vs normalized side by side.

    Args:
        score_by: Method -> task -> raw clean-lap scores.
        norm_by_method: Method -> task -> normalized scores.
        note: Anchors subtitle text.

    Returns:
        The plotly figure.
    """
    go = _require_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("raw clean-lap score",
                                        "normalized score (two anchors)"))
    methods = sorted(score_by)
    for i, m in enumerate(methods):
        color = METHOD_COLORS[i % len(METHOD_COLORS)]
        for panel, source in ((1, score_by[m]), (2, norm_by_method.get(m, {}))):
            for track, vals in sorted(source.items()):
                arr = stats._score_array(vals)
                arr = arr[np.isfinite(arr)]
                if arr.size == 0:
                    continue
                fig.add_trace(go.Violin(
                    x=[track] * arr.size, y=arr, name=m, legendgroup=m,
                    showlegend=(panel == 1), points="all", jitter=0.35,
                    line_color=color, fillcolor=color, opacity=0.55,
                    spanmode="soft", width=0.8,
                    marker={"size": 4, "opacity": 0.6}), row=1, col=panel)
    fig.update_layout(violinmode="group",
                      xaxis_title="track", yaxis_title="score",
                      xaxis2_title="track", yaxis2_title="normalized score")
    return _agg_layout(fig, _subtitle("Score distribution per track", note),
                       width=1100, height=560)


def _learning_curves_figure(runs: dict[str, EvalRecord | dict],
                            ) -> go.Figure | None:
    """Per-run periodic-eval learning curves when records carry a history.

    Args:
        runs: Run name -> record mapping.

    Returns:
        The plotly figure, or None when no record has per-eval entries.
    """
    go = _require_plotly()
    fig = go.Figure()
    drew = False
    for i, (name, record) in enumerate(sorted(runs.items())):
        data = _as_dict(record)
        xs, ys = [], []
        for entry in data["eval_history"]:
            frames = entry.get("frames")
            if frames is None:
                continue
            y = _finite_float(entry.get("clean_completion_rate"))
            if y is None:
                y = _finite_float(entry.get("completion_rate"))
            if y is None:
                continue
            xs.append(int(frames))
            ys.append(y)
        if xs:
            drew = True
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines+markers", name=name,
                line={"color": RUN_COLORS[i % len(RUN_COLORS)], "width": 2}))
    if not drew:
        return None
    fig.update_layout(xaxis_title="env steps",
                      yaxis_title="clean-lap rate (periodic eval)")
    return _agg_layout(fig, "Learning curves — periodic eval", height=480)


def _emit_aggregate(fig: go.Figure, *, logdir: str, name: str,
                    writer: SummaryWriter | None, step: int) -> str:
    """Publish one aggregate figure: PNG image event + free HTML copy.

    Args:
        fig: The plotly figure.
        logdir: Dashboard root (HTML lands at ``<logdir>/plots/<name>.html``).
        name: Image tag (``aggregate/iqm``, ...).
        writer: Root TensorBoard writer (None skips the image event).
        step: Global step for the image event.

    Returns:
        The interactive HTML copy's path (not part of any gallery).
    """
    html_path = os.path.join(logdir, "plots", name + ".html")
    os.makedirs(os.path.dirname(html_path), exist_ok=True)
    fig.write_html(html_path, include_plotlyjs="cdn", full_html=True)
    if writer is not None and hasattr(writer, "add_image"):
        _add_image_png(writer, name, _png_bytes(fig), step)
    return html_path


def _log_aggregates(writer: SummaryWriter, logdir: str,
                    runs: dict[str, EvalRecord | dict], step: int, *,
                    baseline: str | None, floor: Any, ceiling: Any,
                    anchors: str | None, delta: float, n_boot: int,
                    alpha: float, seed: int,
                    resampling: str) -> tuple[list[str], str]:
    """Compute and emit every ``aggregate/*`` figure, or print one skip line.

    Args:
        writer: Root dashboard writer receiving the PNG image events.
        logdir: Dashboard root (HTML copies land under it).
        runs: Run name -> record mapping.
        step: Global step for the image events.
        baseline: Reference condition for the IQM line + prob-improvement.
        floor: Ad-hoc lower anchors (ignored when ``anchors`` is given).
        ceiling: Ad-hoc upper anchors (ignored when ``anchors`` is given).
        anchors: Path to a versioned anchors JSON file.
        delta: Degenerate-span cutoff for :func:`.stats.normalized_scores`.
        n_boot: Bootstrap replicates.
        alpha: CI significance level.
        seed: RNG seed.
        resampling: Bootstrap protocol forwarded to
            :func:`.stats.aggregate_table`.

    Returns:
        ``(html_paths, anchors_line)`` — the aggregate HTML copies written
        and the one-line anchors summary (empty when aggregates skipped).

    Raises:
        ValueError: If the anchors file is invalid or ad-hoc anchors are
            mismatched (from :func:`_resolve_anchors`).
    """
    records = {name: _as_dict(record) for name, record in runs.items()}
    tasks = sorted({t for data in records.values() for t in data["holdout"]})
    resolved = _resolve_anchors(tasks, anchors, floor, ceiling) \
        if tasks else None
    if resolved is None:
        print("[tbdash] aggregates skipped — pass anchors=<file.json> (or "
              "baseline= + floor= + ceiling=); anchors are fixed and "
              "pre-registered, never the plotted cohort's min/max")
        return [], ""
    score_by = _method_scores(
        ((_method_of(name, data), data) for name, data in records.items()),
        resampling,
    )
    loaded, floor_d, ceiling_d, version_label = resolved
    lo = np.asarray([floor_d[t] for t in tasks], dtype=float)
    hi = np.asarray([ceiling_d[t] for t in tasks], dtype=float)
    span = hi - lo
    keep = np.isfinite(span) & np.isfinite(lo) & (span >= delta)
    n_masked = int((~keep).sum())
    masked_names = [t for t, k in zip(tasks, keep) if not k]
    line = f"[tbdash] {version_label}: {len(tasks)} tracks, {n_masked} masked"
    if masked_names:
        line += f" ({', '.join(masked_names)})"
    if loaded is not None and loaded.missing:
        line += f"; missing anchors: {', '.join(loaded.missing)}"
    if loaded is not None and loaded.extra:
        line += f"; unused anchor tracks: {', '.join(loaded.extra)}"
    print(line)
    note = f"{version_label} · {len(tasks)} tracks · {n_masked} masked · {resampling}"

    table = stats.aggregate_table(score_by, floor=floor_d, ceiling=ceiling_d,
                                  delta=delta, n_boot=n_boot, alpha=alpha,
                                  seed=seed, resampling=resampling)
    norm_by_method: dict[str, dict[str, Any]] = {}
    for m, per in score_by.items():
        res = stats.normalized_scores(per, floor_d, ceiling_d, delta=delta)
        assert isinstance(res.scores, dict)
        norm_by_method[m] = {
            t: v for t, v in res.scores.items() if t not in res.excluded
        }
    if not any(norm_by_method.values()):
        print("[tbdash] aggregates skipped — all tracks masked")
        return [], version_label
    htmls: list[str] = []

    def _emit(fig: go.Figure | None, name: str) -> None:
        if fig is None:
            return
        try:
            htmls.append(_emit_aggregate(fig, logdir=logdir, name=name,
                                         writer=writer, step=step))
        except Exception as e:                # noqa: BLE001
            print(f"[tbdash] aggregate {name!r} skipped "
                  f"({type(e).__name__}: {e})")

    _emit(_iqm_figure(table, baseline, note), "aggregate/iqm")
    _emit(_profile_figure(norm_by_method, note), "aggregate/profile")
    if baseline and baseline in norm_by_method:
        _emit(_prob_improvement_figure(norm_by_method, baseline, note,
                                       n_boot, seed, resampling),
              "aggregate/prob_improvement")
    elif baseline:
        print(f"[tbdash] baseline {baseline!r} matches no method — "
              f"prob_improvement skipped (methods: {sorted(norm_by_method)})")
    _emit(_normalized_distribution_figure(score_by, norm_by_method, note),
          "aggregate/normalized_distribution")
    _emit(_learning_curves_figure(runs), "aggregate/learning_curves")
    anchors_line = (f"anchors {loaded.version} ({loaded.source}), "
                    f"{len(loaded.tracks)} tracks registered"
                    if loaded is not None else version_label)
    return htmls, anchors_line


def _links_md(root_logdir: str, track_pages: Sequence[str],
              agg_htmls: Sequence[str], anchors_line: str) -> str:
    """The ``links/plots`` text card: gallery pointer + figure file list."""
    lines = ["### PLOTS — interactive track pages", "",
             ("Stock TensorBoard cannot render interactive HTML in a tab "
             "(Images = PNG only, text cards = markdown), so the plotly "
             "pages live on disk: open **`plots/index.html`** in a browser "
             "(double-click, no server)."), ""]
    if anchors_line:
        lines += [(f"*{anchors_line}* — runs normalized under different "
                  "anchor versions are NOT comparable."), ""]
    lines += ["| page | file |", "| --- | --- |",
              "| *entry (one link per track)* | `plots/index.html` |"]
    for p in track_pages:
        rel = os.path.relpath(p, root_logdir).replace(os.sep, "/")
        name = os.path.splitext(os.path.basename(p))[0]
        lines.append(f"| track `{name}` | `{rel}` |")
    if agg_htmls:
        lines += ["", ("Aggregate figures (PNGs in IMAGES, interactive "
                  "copies on disk):"), ""]
        for p in agg_htmls:
            rel = os.path.relpath(p, root_logdir).replace(os.sep, "/")
            lines.append(f"- `{rel}`")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# public entry points
# --------------------------------------------------------------------------

def log_track_eval(writer: SummaryWriter, record: EvalRecord | dict, *,
                   track: str, run_name: str, step: int,
                   frames: pd.DataFrame | str | None = None) -> str | None:
    """Log one completed eval of one track: PNG snapshots + live HTML page.

    Designed to be called during/after each per-track eval of a run: the
    ``track/<track>/map`` and ``track/<track>/detail`` PNGs land at ``step``
    (TensorBoard's slider scrubs the eval history for free), and
    ``<logdir>/plots/track/<track>.html`` is rewritten from the accumulated
    sidecar so the interactive page always shows that track's latest state.
    Only that one small file is rewritten — never a whole gallery.

    Args:
        writer: Open ``SummaryWriter`` whose ``log_dir`` hosts the plots.
        record: This eval's ``EvalRecord`` (or dict dump); the track's
            metrics come from ``holdout[track]`` when present, else from
            ``metrics``.
        track: Evaluated track name.
        run_name: Label used in figures, the history table and colors.
        step: Global step this eval belongs to.
        frames: This eval's telemetry: DataFrame or path to its parquet;
            None still logs scalars + history, without map figures.

    Returns:
        The rewritten page's path, or None when the writer exposes no
        ``log_dir``.

    Raises:
        ValueError: If the record carries no metrics for ``track``.
    """
    data = _as_dict(record)
    metrics = data["holdout"].get(track) or (data["metrics"] or None)
    if metrics is None:
        raise ValueError(f"record carries no metrics for track {track!r}")
    step = int(step)
    for tag, key in TRACK_SCALARS.items():
        f = _finite_float(metrics.get(key))
        if f is not None:
            writer.add_scalar(f"track/{track}/{tag}", f, step)

    df = None
    figs: list[go.Figure | None] = []
    try:
        df = _coerce_frames(frames, track)
        if df is not None:
            map_fig = _track_map_figure(
                df, track,
                title=f"{track} — {run_name} @ step {step} (X = start/finish)")
            detail_fig = _track_detail_figure({run_name: df}, track)
            if hasattr(writer, "add_image"):
                _add_image_png(writer, f"track/{track}/map",
                               _png_bytes(map_fig), step)
                if detail_fig is not None:
                    _add_image_png(writer, f"track/{track}/detail",
                                   _png_bytes(detail_fig), step)
            figs = [map_fig, detail_fig]
    except Exception as e:                    # noqa: BLE001
        print(f"[tbdash] figures for {track!r} @ {step} skipped "
              f"({type(e).__name__}: {e})")
        figs = []

    logdir = getattr(writer, "log_dir", None)
    if not logdir:
        return None
    entry = {"run": run_name, "step": step, "score": _track_score(metrics),
             "episodes": int(metrics.get("episodes", 0) or 0),
             "halts": _track_halts(metrics)}
    entries = _append_track_entry(logdir, track, entry)
    figs.append(_history_figure(track, entries))
    page = _write_track_page(logdir, track, figs, entries)
    _write_track_index(logdir)
    return page


def log_run(writer: SummaryWriter, record: EvalRecord | dict, *,
            run_name: str, track_frames_dir: str | None = None,
            step: int | None = None) -> None:
    """Log one run grouped by evaluation track into a TensorBoard writer.

    Writes ``track/<track>/map`` and (when an episode is drawable)
    ``track/<track>/worst_episode`` PNG images plus the ``track/<track>/``
    scalar group at the eval step, and ``run/<metric>`` aggregates from the
    periodic history; without ``track_frames_dir`` the images are skipped.

    Args:
        writer: Open TensorBoard ``SummaryWriter`` for this run's directory.
        record: The run's ``EvalRecord`` or its dict dump.
        run_name: Label used in figure titles (TensorBoard's own run name is
            the writer's directory).
        track_frames_dir: Directory holding the eval's
            ``holdout_<track>.parquet`` telemetry files; None (or a missing
            file) skips that track's trajectory images.
        step: Global step to log at (default: the record's final eval step).
    """
    data = _as_dict(record)
    step = _eval_step(data) if step is None else int(step)
    wants_figures = hasattr(writer, "add_image")
    for track, metrics in data["holdout"].items():
        for tag, key in TRACK_SCALARS.items():
            f = _finite_float(metrics.get(key))
            if f is not None:
                writer.add_scalar(f"track/{track}/{tag}", f, step)
        if not wants_figures:
            continue
        df = _load_frames(track_frames_dir, track)
        if df is None:
            continue                          # graceful degradation
        try:
            fig = _track_map_figure(
                df, track, title=f"{track} — {run_name} (X = start/finish)")
            _add_image_png(writer, f"track/{track}/map", _png_bytes(fig), step)
            worst = _worst_episode_figure(df, track)
            if worst is not None:
                _add_image_png(writer, f"track/{track}/worst_episode",
                               _png_bytes(worst), step)
        except Exception as e:                # noqa: BLE001
            print(f"[tbdash] images for {track!r} skipped "
                  f"({type(e).__name__}: {e})")
    _log_run_aggregates(writer, data, step)


def _log_run_aggregates(writer: SummaryWriter, data: dict, step: int) -> None:
    """Write the ``run/<metric>`` line-chart points: history + final eval."""
    for entry in data["eval_history"]:
        frames = entry.get("frames")
        if frames is None:
            continue
        for key in RUN_METRICS:
            f = _finite_float(entry.get(key))
            if f is not None:
                writer.add_scalar(f"run/{key}", f, int(frames))
    for key in RUN_METRICS:
        f = _finite_float(data["metrics"].get(key))
        if f is not None:
            writer.add_scalar(f"run/{key}", f, step)


def write_dashboard(runs: dict[str, EvalRecord | dict], logdir: str, *,
                    track_frames_dirs: dict[str, str] | None = None,
                    step: int | None = None, baseline: str | None = None,
                    floor: Any = None, ceiling: Any = None,
                    anchors: str | None = None, delta: float = 0.05,
                    n_boot: int = 2000, alpha: float = 0.05,
                    seed: int = 0,
                    resampling: str = "seeds") -> str:
    """Render the whiteboard views + rliable aggregates into one logdir.

    Args:
        runs: Run name -> ``EvalRecord`` (or its dict dump) mapping.
        logdir: TensorBoard logdir to write (created if missing).
        track_frames_dirs: Per-run telemetry directories keyed like ``runs``,
            enabling the trajectory maps; runs without one degrade to
            scalars.
        step: Global step override forwarded to :func:`log_run`.
        baseline: Reference condition (no-DR arm) for the IQM reference line
            and ``aggregate/prob_improvement``.
        floor: Ad-hoc lower anchors: task -> value mapping, array aligned to
            the sorted task names, or callable task -> value.
        ceiling: Ad-hoc upper anchors, same shapes as ``floor``.
        anchors: Path to a versioned anchors JSON (:mod:`.anchors`); wins
            over ``floor``/``ceiling``.
        delta: Degenerate-span cutoff for normalized scores.
        n_boot: Bootstrap replicates for the aggregate CIs.
        alpha: CI significance level.
        seed: RNG seed for the bootstraps.
        resampling: Protocol for both CIs. Default requires one round with
            a complete record per training seed in each method.

    Returns:
        The ``logdir`` written.

    Raises:
        ValueError: If runs are empty, anchors are invalid or training
            seeds cannot be aligned.
    """
    stats._validate_resampling(resampling)
    if not runs:
        raise ValueError("write_dashboard needs at least one run")
    from torch.utils.tensorboard import SummaryWriter

    frames_dirs = track_frames_dirs or {}
    os.makedirs(logdir, exist_ok=True)
    for run_name, record in runs.items():
        with SummaryWriter(os.path.join(logdir, run_name)) as w:
            log_run(w, record, run_name=run_name,
                    track_frames_dir=frames_dirs.get(run_name), step=step)
    warning = episode_rule_warning(runs.values())
    if warning:
        print(f"[tbdash] {warning}")
    rows = tracks_leaderboard(runs)
    track_names = [r["track"] for r in rows]
    dash_step = (step if step is not None else
                 max((_eval_step(_as_dict(r)) for r in runs.values()),
                     default=0))
    track_pages: list[str] = []
    agg_htmls: list[str] = []
    anchors_line = ""
    with SummaryWriter(logdir) as w:
        layout = _custom_scalars_layout(track_names)
        if layout["tracks"]:
            w.add_custom_scalars(layout)
        if warning:
            w.add_text("leaderboard/warning", warning, 0)
        w.add_text("leaderboard/tracks", _tracks_leaderboard_md(runs), 0)
        w.add_text("leaderboard/runs", _runs_leaderboard_md(runs), 0)
        for track in track_names:
            frames = {}
            for run_name in runs:
                df = _load_frames(frames_dirs.get(run_name), track)
                if df is not None:
                    frames[run_name] = df
            map_fig = detail_fig = None
            if frames:
                try:
                    map_fig = _runs_map_figure(frames, track)
                    if map_fig is not None:
                        _add_image_png(w, f"track/{track}/map",
                                       _png_bytes(map_fig), dash_step)
                    detail_fig = _track_detail_figure(frames, track)
                    if detail_fig is not None:
                        _add_image_png(w, f"track/{track}/detail",
                                       _png_bytes(detail_fig), dash_step)
                except Exception as e:        # noqa: BLE001
                    print(f"[tbdash] combined figures for {track!r} skipped "
                          f"({type(e).__name__}: {e})")
            entries = []
            for run_name, record in runs.items():
                m = _as_dict(record)["holdout"].get(track)
                if m is None:
                    continue
                entries.append({"run": run_name, "step": dash_step,
                                "score": _track_score(m),
                                "episodes": int(m.get("episodes", 0) or 0),
                                "halts": _track_halts(m)})
            try:
                _write_sidecar(logdir, track, entries)
                track_pages.append(_write_track_page(
                    logdir, track,
                    [map_fig, detail_fig, _history_figure(track, entries)],
                    entries))
            except Exception as e:            # noqa: BLE001
                print(f"[tbdash] track page for {track!r} skipped "
                      f"({type(e).__name__}: {e})")
        if rows:
            for tag, label, row in (("leaderboard/best_track", "BEST", rows[0]),
                                    ("leaderboard/worst_track", "WORST",
                                     rows[-1])):
                try:
                    img = _track_card_image(row["track"], label, row)
                except Exception as e:        # noqa: BLE001
                    print(f"[tbdash] {label.lower()} card skipped "
                          f"({type(e).__name__}: {e})")
                    img = None
                if img is not None:
                    w.add_image(tag, img, 0, dataformats="HWC")
        agg_htmls, anchors_line = _log_aggregates(
            w, logdir, runs, dash_step, baseline=baseline, floor=floor,
            ceiling=ceiling, anchors=anchors, delta=delta, n_boot=n_boot,
            alpha=alpha, seed=seed, resampling=resampling)
        _write_index_meta(logdir, [
            anchors_line or "aggregates skipped (no versioned anchors)",
            f"runs: {', '.join(runs)}"])
        _write_track_index(logdir)
        w.add_text("links/plots",
                   _links_md(logdir, track_pages, agg_htmls, anchors_line), 0)
        _log_hparams(w, runs)
    return logdir

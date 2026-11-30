"""Trajectories on tracks: the ``PlottingUtils`` port for this simulator.

The classic deepracer-analysis views, drawn over this repo's own track
geometry (routes from the track catalog): lap trajectories colored by a
telemetry column, per-waypoint aggregates painted on the centerline, and
off-track hotspot maps. Positions in telemetry are track-local (tile
offsets already subtracted), so plots and routes line up by construction.

Matplotlib is optional and loaded lazily (the ``charts.py`` convention);
every function returns the figure for the caller to save or log to
TensorBoard via ``SummaryWriter.add_figure``.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _require_mpl() -> ModuleType:
    """Import matplotlib with the headless Agg backend, or explain.

    Returns:
        The ``matplotlib.pyplot`` module.

    Raises:
        ImportError: With install guidance when matplotlib is missing.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as e:                      # pragma: no cover
        raise ImportError(
            "trajectory plots need matplotlib (dev group / pip install "
            "matplotlib)") from e


def _route(track: str) -> np.ndarray:
    """Load a track's (W, 6) route by registry name.

    Args:
        track: Registered track name.

    Returns:
        The route array.
    """
    from .. import tracks

    return np.load(tracks.info(track).route_path)


def _resolve_track(df: pd.DataFrame, track: str | None) -> str:
    """Pick the single track a plot should draw.

    Args:
        df: Telemetry DataFrame.
        track: Explicit track name, or None to infer from the data.

    Returns:
        The track name.

    Raises:
        ValueError: If the DataFrame spans several tracks and none is named.
    """
    if track is not None:
        return track
    present = df["track"].unique()
    if len(present) != 1:
        raise ValueError(f"df spans {len(present)} tracks — pass "
                         f"track=... (one of {sorted(present)})")
    return present[0]


def _fig_ax(ax: Axes | None, figsize: tuple[float, float] = (7, 6)
            ) -> tuple[Figure, Axes]:
    """Reuse the caller's axes or open a fresh single-axes figure.

    Args:
        ax: Existing axes (e.g. one panel of a grid), or None.
        figsize: Figure size used when a new figure is created.

    Returns:
        The ``(figure, axes)`` pair.
    """
    plt = _require_mpl()
    if ax is not None:
        return ax.figure, ax
    return plt.subplots(figsize=figsize)


def _episode_segments(d: pd.DataFrame, color_by: str, max_episodes: int | None
                      ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Split single-track telemetry into drawable line segments per episode.

    A done row's pose is already the RESPAWN pose (the env auto-resets
    inside ``step()``), so drawing it would put a teleport line across the
    track — such rows are dropped here (aggregates still count them).

    Args:
        d: Telemetry DataFrame filtered to one track.
        color_by: Column supplying one color value per segment.
        max_episodes: Cap on episodes yielded (all when None).

    Yields:
        Per episode: ``(segments, values)`` — the ``(S, 2, 2)`` polyline
        segments and their ``(S,)`` color values.
    """
    episodes = d.groupby(["env", "episode"], observed=True)
    for i, (_, g) in enumerate(episodes):
        if max_episodes is not None and i >= max_episodes:
            return
        g = g[~g["done"]]
        if len(g) < 2:
            continue
        pts = g[["x", "y"]].to_numpy().reshape(-1, 1, 2)
        segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
        yield segments, g[color_by].to_numpy()[:-1]


def _nearest_waypoints(xy: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Index of the closest centerline waypoint for every telemetry row.

    Chunked so the (rows × waypoints) distance matrix stays small.

    Args:
        xy: ``(R, 2)`` row positions.
        center: ``(W, 2)`` centerline waypoints.

    Returns:
        ``(R,)`` waypoint indices.
    """
    out = np.empty(len(xy), dtype=np.int64)
    for lo in range(0, len(xy), 65536):
        chunk = xy[lo:lo + 65536]
        d2 = ((chunk[:, None, :] - center[None]) ** 2).sum(-1)
        out[lo:lo + 65536] = d2.argmin(1)
    return out


def _outline(ax: Axes, route: np.ndarray) -> None:
    """Draw the track borders + start marker under a trajectory plot.

    Args:
        ax: Target axes.
        route: ``(W, 6)`` route array.
    """
    for cols in (slice(2, 4), slice(4, 6)):
        border = np.vstack([route[:, cols], route[:1, cols]])
        ax.plot(border[:, 0], border[:, 1], color="0.55", lw=1.0, zorder=1)
    ax.plot(*route[0, 0:2], marker="o", color="0.3", ms=4, zorder=2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_trajectories(df: pd.DataFrame, track: str | None = None, *,
                      color_by: str = "speed", ax: Axes | None = None,
                      max_episodes: int | None = None,
                      cmap: str = "viridis") -> Figure:
    """Lap trajectories over the track, colored by a telemetry column.

    The headline deepracer-analysis view: every recorded episode drawn as a
    colored line over the borders.

    Args:
        df: Telemetry DataFrame (single track, or pass ``track`` to filter).
        track: Track name to plot (required when ``df`` spans several).
        color_by: Telemetry column coloring the line (``"speed"``,
            ``"reward"``, ``"steer"``, ...).
        ax: Existing axes (a new figure is created when None).
        max_episodes: Cap on episodes drawn (all when None).
        cmap: Matplotlib colormap name.

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If the DataFrame spans several tracks and none is named.
    """
    track = _resolve_track(df, track)
    d = df[df["track"] == track]
    fig, axes = _fig_ax(ax)
    _outline(axes, _route(track))

    from matplotlib.collections import LineCollection

    vmin, vmax = float(d[color_by].min()), float(d[color_by].max())
    lc = None
    for segments, values in _episode_segments(d, color_by, max_episodes):
        lc = LineCollection(segments, cmap=cmap, zorder=3, linewidths=1.4)
        lc.set_array(values)
        lc.set_clim(vmin, vmax)
        axes.add_collection(lc)
    axes.autoscale()
    if lc is not None:
        fig.colorbar(lc, ax=axes, label=color_by, shrink=0.8)
    axes.set_title(f"{track} — trajectories by {color_by}")
    fig.tight_layout()
    return fig


def plot_variant_grid(df: pd.DataFrame, *, color_by: str = "speed",
                      cols: int = 3,
                      max_episodes: int | None = None) -> Figure:
    """One trajectory panel per zoo variant present in the telemetry.

    Args:
        df: Telemetry DataFrame spanning any number of tracks.
        color_by: Telemetry column coloring the lines.
        cols: Panels per row.
        max_episodes: Per-panel episode cap.

    Returns:
        The matplotlib figure.
    """
    plt = _require_mpl()
    names = sorted(df["track"].unique())
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows),
                             squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for name, ax in zip(names, axes.flat):
        plot_trajectories(df, name, color_by=color_by, ax=ax,
                          max_episodes=max_episodes)
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    return fig


def plot_waypoint_heat(df: pd.DataFrame, track: str | None = None, *,
                       value: str = "speed", agg: str = "mean",
                       cmap: str = "plasma") -> Figure:
    """A per-waypoint aggregate painted on the centerline.

    The deepracer-analysis "speed per waypoint" view: every telemetry row is
    assigned to its nearest centerline waypoint, aggregated, and drawn as a
    colored centerline.

    Args:
        df: Telemetry DataFrame (single track, or pass ``track``).
        track: Track name to plot.
        value: Column to aggregate (``"speed"``, ``"reward"``, ...).
        agg: Pandas aggregation name (``"mean"``, ``"max"``, ...).
        cmap: Matplotlib colormap name.

    Returns:
        The matplotlib figure.
    """
    track = _resolve_track(df, track)
    # terminal rows are left out of the per-waypoint average: a v1/v2 frame
    # carries the post-respawn pose on them (see _crash_positions), and mixing
    # the two schemas' meanings in one heatmap is worse than dropping one row.
    d = df[(df["track"] == track) & ~df["done"]]
    route = _route(track)
    center = route[:, 0:2]
    wp = _nearest_waypoints(d[["x", "y"]].to_numpy(), center)
    series = d.assign(_wp=wp).groupby("_wp")[value].agg(agg)
    values = np.full(len(center), np.nan)
    values[series.index.to_numpy()] = series.to_numpy()

    fig, ax = _fig_ax(None)
    _outline(ax, route)
    sc = ax.scatter(center[:, 0], center[:, 1], c=values, cmap=cmap, s=14,
                    zorder=3)
    fig.colorbar(sc, ax=ax, label=f"{agg} {value}", shrink=0.8)
    ax.set_title(f"{track} — {agg} {value} per waypoint")
    fig.tight_layout()
    return fig


def _crash_positions(d: pd.DataFrame) -> np.ndarray:
    """Off-track exit poses: the row itself on a v3 frame, the one before it before.

    A pre-v3 frame records the POST-RESPAWN pose on the row that carries
    ``off_track`` (the env auto-resets inside ``step()``), which is why naive
    plotting put every "crash" back inside the corridor; the closest recorded
    pose to the real exit point there is the same car's previous step, so those
    rows are shifted one back (a crash on an episode's first recorded step has
    no prior pose and is dropped). Schema 3 fixed the recorder, so on a frame
    carrying ``term_reason`` the off-track row IS the exit pose and nothing is
    shifted. The shift is a pre-v3 workaround, kept only for the files that
    need it.

    Args:
        d: Telemetry DataFrame filtered to one track.

    Returns:
        ``(K, 2)`` array of crash positions.
    """
    d = d.sort_values(["env", "episode", "step"])
    crash = d["off_track"].to_numpy().astype(bool)
    if "term_reason" in d.columns:            # schema 3: the row is the truth
        return d.loc[crash, ["x", "y"]].dropna().to_numpy()
    prev = d.groupby(["env", "episode"], observed=True)[["x", "y"]].shift(1)
    return prev[crash].dropna().to_numpy()


def plot_offtrack_hotspots(df: pd.DataFrame, track: str | None = None) -> Figure:
    """Where cars leave the track — the actionable sim2real view.

    Args:
        df: Telemetry DataFrame (single track, or pass ``track``).
        track: Track name to plot.

    Returns:
        The matplotlib figure (off-track exit points as red crosses, count
        in the title).
    """
    track = _resolve_track(df, track)
    pts = _crash_positions(df[df["track"] == track])
    fig, ax = _fig_ax(None)
    _outline(ax, _route(track))
    if len(pts):
        ax.plot(pts[:, 0], pts[:, 1], "x", color="crimson", ms=5, mew=1.4,
                zorder=3)
    ax.set_title(f"{track} — {len(pts)} off-track exits")
    fig.tight_layout()
    return fig

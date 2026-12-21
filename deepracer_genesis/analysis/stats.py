"""Fixed-anchor summaries and percentile intervals over training seeds.
Scores from one policy stay together across the fixed tracks of its round.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_Task = str | tuple[int, str]
_Row = np.ndarray | dict[int, float]


@dataclass(frozen=True)
class NormalizedScores:
    """Result of :func:`normalized_scores`.

    Attributes:
        scores: Same container shape as ``raw`` — task mapping (seed IDs preserved) or
            an ``(T, R)`` array — with NaN in every excluded (masked) task's
            row, so downstream pooling can drop them with ``isfinite``.
        mask: ``(T,)`` bool array, True for tasks kept in the aggregate.
        n_excluded: Number of tasks masked out.
        excluded: Names (dict input) or stringified indices (array input) of
            the masked tasks, in input order.
    """

    scores: dict[_Task, _Row] | np.ndarray
    mask: np.ndarray
    n_excluded: int
    excluded: tuple[_Task, ...]


def _score_array(scores: Any) -> np.ndarray:
    """Take values in insertion order, retaining one scalar per labelled seed."""
    if isinstance(scores, Mapping):
        values = np.asarray(list(scores.values()), dtype=float)
        if values.ndim != 1:
            raise ValueError("expected one scalar score per seed")
        return values
    return np.asarray(scores, dtype=float).ravel()


def _as_task_dict(raw: Any) -> tuple[dict[_Task, np.ndarray], list[_Task], bool]:
    """View either layout as one array per task for anchor arithmetic."""
    if isinstance(raw, Mapping):
        return {t: _score_array(v) for t, v in raw.items()}, list(raw), True
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"array raw scores must be 2-D (T, R), got {arr.ndim}-D")
    tasks: list[_Task] = [str(i) for i in range(arr.shape[0])]
    return {t: arr[i] for i, t in enumerate(tasks)}, tasks, False


def _resolve_anchor(
    anchor: Any, tasks: Sequence[_Task], was_mapping: bool, what: str
) -> np.ndarray:
    """Materialise one anchor spec into a ``(T,)`` float array.

    Args:
        anchor: Mapping task -> value, array-like of shape ``(T,)``, or a
            callable. Callables receive the task name for mapping input and
            the task index for array input.
        tasks: Task order produced by :func:`_as_task_dict`.
        was_mapping: Whether ``raw`` was a mapping (names vs indices).
        what: ``"floor"``/``"ceiling"`` for error messages.

    Returns:
        ``(T,)`` float array aligned with ``tasks``.

    Raises:
        TypeError: If ``anchor`` is not a mapping, sequence or callable.
        ValueError: If an array anchor's length mismatches the task count.
    """
    if callable(anchor):
        keys: list[Any] = list(tasks) if was_mapping else list(range(len(tasks)))
        return np.asarray([float(anchor(k)) for k in keys], dtype=float)
    if isinstance(anchor, Mapping):
        return np.asarray([float(anchor.get(t, np.nan)) for t in tasks], dtype=float)
    arr = np.asarray(anchor, dtype=float).ravel()
    if arr.size != len(tasks):
        raise ValueError(f"{what} has {arr.size} entries for {len(tasks)} tasks")
    return arr


def normalized_scores(
    raw: Any, floor: Any, ceiling: Any, delta: float = 0.05
) -> NormalizedScores:
    """Normalize by pre-registered anchors, masking missing or degenerate spans.
    Seed-labelled rows keep their original keys, including on masked tracks.

    Args:
        raw: Task -> run scores mapping, or a ``(T, R)`` array (task order =
            row order).
        floor: Per-task lower anchor: mapping task -> value, array-like of
            shape ``(T,)``, or callable (task name for mapping input, task
            index for array input). Missing tasks become NaN -> masked.
        ceiling: Per-task upper anchor, same accepted shapes as ``floor``.
        delta: Minimum ``ceiling - floor`` span for a task to stay in the
            aggregate; below it the task is degenerate and gets masked.

    Returns:
        A :class:`NormalizedScores` with the per-task normalized values
        (NaN under masked tasks), the task mask, the number excluded and the
        excluded task names. Scores may fall outside [0, 1] when a run beats
        the ceiling or trails the floor; they are not clipped.

    Raises:
        TypeError: If ``raw`` or an anchor has an unsupported type.
        ValueError: If ``raw`` is not 2-D, or an array anchor's length
            mismatches the number of tasks.
    """
    by_task, tasks, was_mapping = _as_task_dict(raw)
    lo = _resolve_anchor(floor, tasks, was_mapping, "floor")
    hi = _resolve_anchor(ceiling, tasks, was_mapping, "ceiling")
    span = hi - lo
    keep = np.isfinite(span) & np.isfinite(lo) & (span >= delta)

    scores: dict[_Task, _Row] = {}
    excluded: list[_Task] = []
    for i, t in enumerate(tasks):
        if keep[i]:
            values = (by_task[t] - lo[i]) / span[i]
        else:
            values = np.full(by_task[t].shape, np.nan)
            excluded.append(t)
        if was_mapping and isinstance(raw[t], Mapping):
            scores[t] = dict(zip(raw[t], values, strict=True))
        else:
            scores[t] = values
    if was_mapping:
        out: dict[_Task, _Row] | np.ndarray = scores
    else:
        out = np.vstack([scores[t] for t in tasks]) if tasks else np.zeros((0, 0))
    return NormalizedScores(
        scores=out, mask=keep, n_excluded=len(excluded), excluded=tuple(excluded)
    )


def iqm(values: Any) -> float:
    """Interquartile mean: the mean of the middle 50% of the values.

    Args:
        values: Any flat array-like of scores.

    Returns:
        The mean of the values between the 25th and 75th percentiles
        (inclusive, linear interpolation); NaN when no finite value remains.
    """
    a = np.asarray(values, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    q1, q3 = np.percentile(a, [25.0, 75.0])
    band = a[(a >= q1) & (a <= q3)]
    return float(band.mean()) if band.size else float(a.mean())


def mean_median_iqm(values: Any) -> dict[str, float]:
    """The three point summaries used side by side in the dashboard.

    Args:
        values: Any flat array-like of scores.

    Returns:
        Dict with ``"mean"``, ``"median"`` and ``"iqm"`` (NaN when empty).
    """
    a = np.asarray(values, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "iqm": float("nan")}
    return {"mean": float(a.mean()), "median": float(np.median(a)), "iqm": iqm(a)}


def _validate_resampling(resampling: str) -> None:
    if resampling not in {"seeds", "runs_within_tracks", "tracks_and_runs"}:
        raise ValueError(
            "resampling must be 'seeds', 'runs_within_tracks' or 'tracks_and_runs'"
        )


def _seed_rows(
    arms: Sequence[Mapping], tasks: Sequence[_Task]
) -> list[tuple[np.ndarray, ...]]:
    """Align every track and paired arm to the same seed order within its round."""
    if any(arm.keys() != arms[0].keys() for arm in arms):
        raise ValueError("paired seed resampling requires identical tracks and rounds")
    nested = isinstance(tasks[0], tuple)
    expected: dict[int, list[int]] = {}
    rows = []
    for task in tasks:
        if isinstance(task, tuple) != nested or (
            isinstance(task, tuple) and (len(task) != 2 or not isinstance(task[0], int))
        ):
            raise ValueError("use all track names or all (round number, track) keys")
        group = task[0] if isinstance(task, tuple) else 0
        row = []
        for arm in arms:
            scores = arm[task]
            if not isinstance(scores, Mapping) or not scores:
                raise ValueError(
                    f"track {task!r} requires a non-empty {{seed: score}} mapping "
                    "for resampling='seeds'. Anonymous arrays cannot be aligned."
                )
            if any(
                isinstance(k, bool) or not isinstance(k, (int, np.integer))
                for k in scores
            ):
                raise ValueError(f"track {task!r} requires integer training seed IDs")
            seeds = sorted(scores)
            required = expected.setdefault(group, seeds)
            if seeds != required:
                raise ValueError(
                    f"track {task!r} has mismatched training seeds, expected "
                    f"{required}, got {seeds}"
                )
            values = np.asarray([scores[k] for k in seeds], dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"track {task!r} requires one finite score per seed")
            row.append(values)
        rows.append(tuple(row))
    return rows


def _bootstrap(
    arms: Sequence[Mapping],
    statistic: Callable[[list[tuple[np.ndarray, ...]]], float],
    n_boot: int,
    alpha: float,
    seed: int,
    resampling: str,
) -> tuple[float, float, float, int]:
    """Draw once per round for all tracks and arms, or replay the legacy protocols."""
    _validate_resampling(resampling)
    if any(not isinstance(arm, Mapping) or not arm for arm in arms):
        raise ValueError("expected a non-empty task -> scores mapping per method")
    tasks = list(arms[0])
    if resampling == "seeds":
        rows = _seed_rows(arms, tasks)
        rounds = [t[0] if isinstance(t, tuple) else 0 for t in tasks]
        sizes = {r: row[0].size for r, row in zip(rounds, rows)}
    else:
        # Historical comparisons pair only shared tasks, with independent runs.
        tasks = [t for t in tasks if all(t in arm for arm in arms)]
        if not tasks:
            raise ValueError("methods share no task with data")
        rows = []
        for task in tasks:
            arrays = [_score_array(arm[task]) for arm in arms]
            row = tuple(a[np.isfinite(a)] for a in arrays)
            if any(not a.size for a in row):
                raise ValueError(f"task {task!r} has no finite run scores")
            rows.append(row)

    point = statistic(rows)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        if resampling == "seeds":
            draw = {r: rng.integers(n, size=n) for r, n in sizes.items()}
            sample = [tuple(a[draw[r]] for a in row) for r, row in zip(rounds, rows)]
        else:
            picks = (
                rng.integers(len(rows), size=len(rows))
                if resampling == "tracks_and_runs"
                else range(len(rows))
            )
            sample = [
                tuple(a[rng.integers(a.size, size=a.size)] for a in rows[i])
                for i in picks
            ]
        reps[b] = statistic(sample)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), point, len(rows)


def stratified_bootstrap_ci(
    runs_by_task: Mapping,
    stat: Callable[[Any], float] = iqm,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    resampling: str = "seeds",
) -> tuple[float, float, float]:
    """Percentile interval for a statistic pooled over fixed tracks.
    Each sampled training seed contributes its entire vector of track scores.

    Args:
        runs_by_task: Track -> {training seed: score}. Use (round, track)
            keys for independent seed draws within each fixed test fold.
        stat: Statistic recomputed after pooling all rounds and tracks.
        n_boot: Number of bootstrap replicates.
        alpha: Tail probability split equally between the two ends.
        seed: RNG seed for reproducibility.
        resampling: "seeds" by default. "runs_within_tracks" draws independent
            runs per track. "tracks_and_runs" also samples tracks. Both
            explicit modes accept anonymous arrays and ignore seed labels.

    Returns:
        Lower bound, upper bound and the statistic on the original scores.

    Raises:
        ValueError: If scores are missing or seed sets differ within a round.
    """
    lo, hi, point, _ = _bootstrap(
        [runs_by_task],
        lambda rows: float(stat(np.concatenate([a for (a,) in rows]))),
        n_boot,
        alpha,
        seed,
        resampling,
    )
    return lo, hi, point


def performance_profile(
    values_by_method: Any,
    thresholds: Any,
) -> dict[str, np.ndarray]:
    """Per-method fraction of runs scoring at least tau, for every tau.

    Args:
        values_by_method: Method -> flat array-like of (normalized) scores,
            or method -> task -> scores mapping (pooled across tasks).
        thresholds: Increasing tau values for the x-axis.

    Returns:
        Dict method -> ``(len(thresholds),)`` array with the fraction of that
        method's runs at or above each threshold.

    Raises:
        ValueError: If a method carries no finite score.
    """
    taus = np.asarray(thresholds, dtype=float).ravel()
    out: dict[str, np.ndarray] = {}
    for method, values in values_by_method.items():
        if isinstance(values, Mapping):
            flat = (
                np.concatenate([_score_array(v) for v in values.values()])
                if values
                else np.zeros(0)
            )
        else:
            flat = np.asarray(values, dtype=float).ravel()
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            raise ValueError(f"method {method!r} has no finite scores")
        out[method] = np.array([float(np.mean(flat >= tau)) for tau in taus])
    return out


def _pairwise_prob(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) over all run pairs, ties counted as half a win.

    Args:
        a: Method A's run scores on one task.
        b: Method B's run scores on the same task.

    Returns:
        The Mann-Whitney style probability in [0, 1].
    """
    d = a[:, None] - b[None, :]
    return float(np.mean((d > 0).astype(float) + 0.5 * (d == 0).astype(float)))


def prob_improvement(
    a_by_task: Mapping,
    b_by_task: Mapping,
    n_boot: int = 2000,
    seed: int = 0,
    resampling: str = "seeds",
) -> dict[str, Any]:
    """Average all-pairs win probability per track, with half credit for ties.
    Matched training seeds travel together across both arms in the default CI.

    Args:
        a_by_task: Scores as for stratified_bootstrap_ci.
        b_by_task: Second arm with matching tracks, rounds and seed IDs.
        n_boot: Number of bootstrap replicates.
        seed: RNG seed for reproducibility.
        resampling: As for stratified_bootstrap_ci. The two explicit run
            modes use shared tracks and sample each arm independently.

    Returns:
        Win probability, 95% percentile interval and number of shared tasks.

    Raises:
        ValueError: If the arms cannot be paired for the requested protocol.
    """
    lo, hi, point, n_tasks = _bootstrap(
        [a_by_task, b_by_task],
        lambda rows: float(np.mean([_pairwise_prob(a, b) for a, b in rows])),
        n_boot,
        0.05,
        seed,
        resampling,
    )
    return {"prob": point, "ci": (lo, hi), "n_tasks": n_tasks}


def aggregate_table(
    runs_by_method_and_task: Mapping,
    floor: Any = None,
    ceiling: Any = None,
    delta: float = 0.05,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    resampling: str = "seeds",
) -> dict[str, dict[str, Any]]:
    """IQM / mean / median / IQM-CI per method in one convenience table.

    Args:
        runs_by_method_and_task: Method -> stratified_bootstrap_ci input.
        floor: Lower anchor per task for :func:`normalized_scores`; with
            ``ceiling`` given, every method's scores are normalized first
            and masked tasks drop out of its aggregate.
        ceiling: Upper anchor per task (same shapes as ``floor``).
        delta: Degenerate-span cutoff forwarded to :func:`normalized_scores`.
        n_boot: Bootstrap replicates for the per-method IQM CI.
        alpha: CI significance level.
        seed: RNG seed.
        resampling: Bootstrap protocol forwarded to
            :func:`stratified_bootstrap_ci`.

    Returns:
        Dict method -> ``{"iqm", "mean", "median", "ci": (lo, hi),
        "n_tasks", "n_runs", "n_excluded_tasks"}``; ``ci`` is NaN-bounded
        when a method has no scorable task.

    Raises:
        ValueError: If only one of ``floor``/``ceiling`` is given, or the
            input is empty or seed IDs cannot be aligned.
    """
    if (floor is None) != (ceiling is None):
        raise ValueError("floor and ceiling must be given together")
    if not runs_by_method_and_task:
        raise ValueError("aggregate_table needs at least one method")
    _validate_resampling(resampling)
    out: dict[str, dict[str, Any]] = {}
    for method, by_task in runs_by_method_and_task.items():
        if not isinstance(by_task, Mapping) or not by_task:
            raise ValueError(f"method {method!r} needs a non-empty task mapping")
        kept = by_task
        if floor is not None:
            norm = normalized_scores(by_task, floor, ceiling, delta=delta)
            assert isinstance(norm.scores, dict)
            kept = {t: v for t, v in norm.scores.items() if t not in norm.excluded}
        arrays = [_score_array(v) for v in kept.values()]
        pooled = np.concatenate(arrays) if arrays else np.zeros(0)
        pooled = pooled[np.isfinite(pooled)]
        lo = hi = float("nan")
        if kept and (resampling == "seeds" or pooled.size):
            lo, hi, _ = stratified_bootstrap_ci(
                kept, n_boot=n_boot, alpha=alpha, seed=seed, resampling=resampling
            )
        out[method] = {
            **mean_median_iqm(pooled),
            "ci": (lo, hi),
            "n_tasks": len(kept),
            "n_runs": int(pooled.size),
            "n_excluded_tasks": len(by_task) - len(kept),
        }
    return out

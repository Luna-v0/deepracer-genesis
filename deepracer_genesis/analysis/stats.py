"""rliable-style aggregate statistics: normalized scores, IQM, bootstraps.

A local, pure-numpy implementation of the methodology in Agarwal et al.
(2021), "Deep Reinforcement Learning at the Edge of the Statistical
Precipice" — no ``rliable`` dependency. Per-task scores are normalized
against TWO pre-registered anchor points (see :func:`normalized_scores`),
then summarized with interval estimates (IQM + a two-level stratified
bootstrap), performance profiles and pairwise probability of improvement,
instead of bare point means that hide between-track and between-seed spread.

Everything here is deterministic given the same ``seed``; the module never
derives anchors from the data being evaluated.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class NormalizedScores:
    """Result of :func:`normalized_scores`.

    Attributes:
        scores: Same container shape as ``raw`` — dict of task -> array, or
            an ``(T, R)`` array — with NaN in every excluded (masked) task's
            row, so downstream pooling can drop them with ``isfinite``.
        mask: ``(T,)`` bool array, True for tasks kept in the aggregate.
        n_excluded: Number of tasks masked out.
        excluded: Names (dict input) or stringified indices (array input) of
            the masked tasks, in input order.
    """

    scores: dict[str, np.ndarray] | np.ndarray
    mask: np.ndarray
    n_excluded: int
    excluded: tuple[str, ...]


def _as_task_dict(raw: Any) -> tuple[dict[str, np.ndarray], list[str], bool]:
    """View ``raw`` as (task -> 1-D float array, task order, was_mapping).

    Args:
        raw: Mapping of task -> array-like, or a 2-D ``(T, R)`` array.

    Returns:
        ``(by_task, tasks, was_mapping)`` with values coerced to float arrays.

    Raises:
        TypeError: If ``raw`` is neither a mapping nor a 2-D array.
        ValueError: If an array ``raw`` is not 2-D.
    """
    if isinstance(raw, dict):
        tasks = list(raw)
        return ({t: np.asarray(raw[t], dtype=float).ravel() for t in tasks},
                tasks, True)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"array raw scores must be 2-D (T, R), got {arr.ndim}-D")
    tasks = [str(i) for i in range(arr.shape[0])]
    return ({t: arr[i] for i, t in enumerate(tasks)}, tasks, False)


def _resolve_anchor(anchor: Any, tasks: Sequence[str], was_mapping: bool,
                    what: str) -> np.ndarray:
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
        keys: list[Any] = list(tasks) if was_mapping \
            else [int(t) for t in tasks]
        return np.asarray([float(anchor(k)) for k in keys], dtype=float)
    if isinstance(anchor, dict):
        return np.asarray([float(anchor.get(t, np.nan)) for t in tasks],
                          dtype=float)
    arr = np.asarray(anchor, dtype=float).ravel()
    if arr.size != len(tasks):
        raise ValueError(f"{what} has {arr.size} entries for {len(tasks)} tasks")
    return arr


def normalized_scores(raw: Any, floor: Any, ceiling: Any,
                      delta: float = 0.05) -> NormalizedScores:
    """Two-anchor per-task normalization: ``(raw - floor) / (ceiling - floor)``.

    The anchors are PRE-REGISTERED by the caller before the ablation runs:
    ``floor`` is the random-legal policy's score on that track and
    ``ceiling`` a frozen reference policy's score on it — never a cohort
    min/max, which would make every score a function of which arms happen
    to be plotted. A near-degenerate task (``ceiling - floor`` tiny) makes
    the ratio explode, so tasks whose span is below ``delta`` — or whose
    anchors are missing/non-finite — are masked out and counted instead of
    normalized.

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

    scores: dict[str, np.ndarray] = {}
    excluded: list[str] = []
    for i, t in enumerate(tasks):
        if keep[i]:
            scores[t] = (by_task[t] - lo[i]) / span[i]
        else:
            scores[t] = np.full(by_task[t].shape, np.nan)
            excluded.append(t)
    if was_mapping:
        out: dict[str, np.ndarray] | np.ndarray = scores
    else:
        out = np.vstack([scores[t] for t in tasks]) if tasks else np.zeros((0, 0))
    return NormalizedScores(scores=out, mask=keep, n_excluded=len(excluded),
                            excluded=tuple(excluded))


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
        return {"mean": float("nan"), "median": float("nan"),
                "iqm": float("nan")}
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "iqm": iqm(a)}


def _finite_by_task(runs_by_task: Any) -> tuple[list[str], list[np.ndarray]]:
    """Coerce a task -> runs mapping into finite float arrays.

    Args:
        runs_by_task: Task name -> array-like of per-run scores.

    Returns:
        ``(tasks, arrays)`` in mapping order, arrays flattened and filtered
        to finite values.

    Raises:
        ValueError: If the mapping is empty or any task has no finite value.
    """
    if not isinstance(runs_by_task, dict) or not runs_by_task:
        raise ValueError("runs_by_task must be a non-empty task -> values dict")
    tasks = list(runs_by_task)
    arrays = []
    for t in tasks:
        a = np.asarray(runs_by_task[t], dtype=float).ravel()
        a = a[np.isfinite(a)]
        if a.size == 0:
            raise ValueError(f"task {t!r} has no finite run scores")
        arrays.append(a)
    return tasks, arrays


def stratified_bootstrap_ci(runs_by_task: Any, stat: Callable[[Any], float] = iqm,
                            n_boot: int = 2000, alpha: float = 0.05,
                            seed: int = 0) -> tuple[float, float, float]:
    """Two-level stratified bootstrap CI for a pooled aggregate statistic.

    Each replicate resamples TASKS with replacement (level 1), then the runs
    WITHIN every sampled task with replacement (level 2), pools the result
    and recomputes ``stat``. Two levels because the two sources of noise are
    distinct: tasks are the tracks the ablation generalises over (the unit
    of generalisation — dropping one changes what the number means), while
    runs are training seeds of the same algorithm (the unit of reproducibility).
    A single-level bootstrap over pooled runs would silently treat every run
    as exchangeable across tracks and understate the between-track variance.

    Args:
        runs_by_task: Task name -> array-like of per-run scores (at least one
            finite value per task).
        stat: Aggregate computed on the pooled values (default :func:`iqm`).
        n_boot: Number of bootstrap replicates.
        alpha: Significance level; the CI is the ``alpha/2`` to
            ``1 - alpha/2`` percentile band of the replicates.
        seed: RNG seed for reproducibility.

    Returns:
        ``(lo, hi, point)`` — the CI bounds and the statistic on the
        original pooled data.

    Raises:
        ValueError: If the mapping is empty or a task has no finite score.
    """
    tasks, arrays = _finite_by_task(runs_by_task)
    point = float(stat(np.concatenate(arrays)))
    n_tasks = len(tasks)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picks = rng.integers(0, n_tasks, n_tasks)          # level 1: tasks
        parts = []
        for i in picks:
            a = arrays[i]
            parts.append(a[rng.integers(0, a.size, a.size)])  # level 2: runs
        reps[b] = stat(np.concatenate(parts))
    lo, hi = np.percentile(reps, [100.0 * alpha / 2.0,
                                  100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi), point


def performance_profile(values_by_method: Any, thresholds: Any,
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
        if isinstance(values, dict):
            flat = np.concatenate([np.asarray(v, dtype=float).ravel()
                                   for v in values.values()]) \
                if values else np.zeros(0)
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


def prob_improvement(a_by_task: Any, b_by_task: Any, n_boot: int = 2000,
                     seed: int = 0) -> dict[str, Any]:
    """P(A beats B), paired task by task, with a stratified bootstrap CI.

    Per shared task the statistic is the fraction of run pairs
    ``(a_i, b_j)`` with ``a_i > b_j`` (ties score 0.5); the point estimate is
    the mean over tasks, and the CI resamples tasks and within-task runs
    exactly like :func:`stratified_bootstrap_ci`. Identical arms therefore
    score 0.5 and an arm that dominates on every task scores 1.0.

    Args:
        a_by_task: Task -> A's run scores.
        b_by_task: Task -> B's run scores; tasks missing on either side are
            dropped (pairing is per task).
        n_boot: Bootstrap replicates for the CI.
        seed: RNG seed.

    Returns:
        Dict with ``"prob"`` (point estimate), ``"ci"`` ``(lo, hi)`` and
        ``"n_tasks"`` (number of paired tasks).

    Raises:
        ValueError: If no task is shared with at least one finite score on
            both sides.
    """
    tasks_a, arrays_a = _finite_by_task(a_by_task)
    tasks_b, arrays_b = _finite_by_task(b_by_task)
    b_map = dict(zip(tasks_b, arrays_b))
    shared = [(t, arrays_a[i], b_map[t]) for i, t in enumerate(tasks_a)
              if t in b_map]
    if not shared:
        raise ValueError("a_by_task and b_by_task share no task with data")
    point = float(np.mean([_pairwise_prob(a, b) for _, a, b in shared]))
    n_tasks = len(shared)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        picks = rng.integers(0, n_tasks, n_tasks)          # level 1: tasks
        probs = []
        for i in picks:
            _, a, b = shared[i]
            a_s = a[rng.integers(0, a.size, a.size)]       # level 2: runs
            b_s = b[rng.integers(0, b.size, b.size)]
            probs.append(_pairwise_prob(a_s, b_s))
        reps[k] = float(np.mean(probs))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"prob": point, "ci": (float(lo), float(hi)), "n_tasks": n_tasks}


def aggregate_table(runs_by_method_and_task: Any, floor: Any = None,
                    ceiling: Any = None, delta: float = 0.05,
                    n_boot: int = 2000, alpha: float = 0.05,
                    seed: int = 0) -> dict[str, dict[str, Any]]:
    """IQM / mean / median / IQM-CI per method in one convenience table.

    Args:
        runs_by_method_and_task: Method -> task -> run scores mapping.
        floor: Lower anchor per task for :func:`normalized_scores`; with
            ``ceiling`` given, every method's scores are normalized first
            and masked tasks drop out of its aggregate.
        ceiling: Upper anchor per task (same shapes as ``floor``).
        delta: Degenerate-span cutoff forwarded to :func:`normalized_scores`.
        n_boot: Bootstrap replicates for the per-method IQM CI.
        alpha: CI significance level.
        seed: RNG seed.

    Returns:
        Dict method -> ``{"iqm", "mean", "median", "ci": (lo, hi),
        "n_tasks", "n_runs", "n_excluded_tasks"}``; ``ci`` is NaN-bounded
        when a method has no scorable task.

    Raises:
        ValueError: If only one of ``floor``/``ceiling`` is given, or the
            method mapping is empty.
    """
    if (floor is None) != (ceiling is None):
        raise ValueError("floor and ceiling must be given together")
    if not runs_by_method_and_task:
        raise ValueError("aggregate_table needs at least one method")
    out: dict[str, dict[str, Any]] = {}
    for method, by_task in runs_by_method_and_task.items():
        if floor is not None:
            norm = normalized_scores(by_task, floor, ceiling, delta=delta)
            kept = {t: v for t, v in norm.scores.items() if norm.mask[
                list(norm.scores).index(t)]}
            n_excluded = norm.n_excluded
        else:
            kept = {t: np.asarray(v, dtype=float) for t, v in by_task.items()}
            n_excluded = 0
        pooled = np.concatenate([v[np.isfinite(v)] for v in kept.values()]) \
            if kept else np.zeros(0)
        pooled = pooled[np.isfinite(pooled)]
        row: dict[str, Any] = {"n_tasks": len(kept),
                               "n_runs": int(pooled.size),
                               "n_excluded_tasks": int(n_excluded)}
        if pooled.size == 0:
            row.update({"iqm": float("nan"), "mean": float("nan"),
                        "median": float("nan"),
                        "ci": (float("nan"), float("nan"))})
        else:
            row.update(mean_median_iqm(pooled))
            lo, hi, _ = stratified_bootstrap_ci(kept, n_boot=n_boot,
                                                alpha=alpha, seed=seed)
            row["ci"] = (lo, hi)
        out[method] = row
    return out

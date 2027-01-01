"""Score a policy by its speed, with a penalty for cars that do not finish their lap."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from deepracer_genesis.experiment.records import EvalRecord

UNFINISHED_PENALTY = 10.0
FIRST_EPISODE_RULE = "first_per_env"


def drive_score(record: EvalRecord) -> float:
    """Average the scores of the test tracks; higher is better.

    Args:
        record: Result of one training, with the metrics of each test track.

    Returns:
        Mean over the tracks of speed / (1 + 10 x share of cars that did not finish).

    Raises:
        ValueError: If there is no track, or a track has no usable metrics.
    """
    if not record.holdout:
        raise ValueError("the record has no test tracks")
    scores = [track_score(metrics) for metrics in record.holdout.values()]
    return sum(scores) / len(scores)


def track_score(metrics: Mapping[str, Any]) -> float:
    """Divide a track's speed by one plus ten times the share of unfinished laps.

    Args:
        metrics: One track's metrics: `mean_speed_mps`, and `clean_completion_rate`,
            the share of cars that drove their lap without leaving the track and in
            the time allowed.

    Returns:
        The track's score in m/s.

    Raises:
        ValueError: If a metric is missing or invalid, or counts episode restarts.
    """
    if (rule := metrics.get("episode_rule", "all_finished")) != FIRST_EPISODE_RULE:
        raise ValueError(
            f"episode_rule is {rule!r}; the score needs {FIRST_EPISODE_RULE!r}"
        )
    speed = _number(metrics, "mean_speed_mps")
    unfinished = 1.0 - _number(metrics, "clean_completion_rate")
    return speed / (1.0 + UNFINISHED_PENALTY * unfinished)


def _number(metrics: Mapping[str, Any], name: str) -> float:
    """Read one metric.

    Args:
        metrics: One track's metrics.
        name: The metric to read, for example "mean_speed_mps".

    Returns:
        Its value.

    Raises:
        ValueError: If it is missing, NaN or infinite.
    """
    value = metrics.get(name)
    if value is None or not isfinite(value):
        raise ValueError(f"{name} is {value}, the score needs a number")
    return float(value)

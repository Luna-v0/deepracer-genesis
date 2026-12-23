"""Score a policy by averaging its halt-penalized speed over tracks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

HALT_PENALTY = 10.0
FIRST_EPISODE_RULE = "first_per_env"


def track_score(
    metrics: Mapping[str, Any], halt_penalty: float = HALT_PENALTY
) -> float:
    """Calculate a track's speed divided by one plus its weighted halt rate.

    Args:
        metrics: One track's metrics, including mean_speed_mps and halt_rate.
        halt_penalty: Multiplier on the halt rate, 10.0 in the campaign protocol.

    Returns:
        The track's halt-penalized speed.

    Raises:
        ValueError: If a metric is missing or invalid, or counts episode restarts.
    """
    if (rule := metrics.get("episode_rule", "all_finished")) != FIRST_EPISODE_RULE:
        raise ValueError(
            f"episode_rule is {rule!r}; the score needs {FIRST_EPISODE_RULE!r}"
        )
    return _penalized_speed(metrics, halt_penalty)


def _penalized_speed(metrics: Mapping[str, Any], halt_penalty: float) -> float:
    speed, halt_rate = metrics.get("mean_speed_mps"), metrics.get("halt_rate")
    if speed is None or halt_rate is None:
        raise ValueError("metrics need mean_speed_mps and halt_rate")
    speed, halt_rate = float(speed), float(halt_rate)
    if not (isfinite(speed) and isfinite(halt_rate)):
        raise ValueError(f"non-finite metrics: speed {speed}, halt rate {halt_rate}")
    return speed / (1.0 + halt_penalty * halt_rate)


def hpo_score(
    holdout: Mapping[str, Mapping[str, Any]],
    tracks: Sequence[str],
    halt_penalty: float = HALT_PENALTY,
) -> float:
    """Average scores over the tracks assigned to a cell.

    Args:
        holdout: Evaluation record's mapping of track name to metrics.
        tracks: Scoring tracks, for example ("Albert", "Aragon").
        halt_penalty: Multiplier on the halt rate, 10.0 in the campaign protocol.

    Returns:
        Mean halt-penalized speed over the scoring tracks.

    Raises:
        ValueError: If no tracks are given or a track has no usable metrics.
    """
    if not tracks:
        raise ValueError("no tracks to score")
    scores = []
    for track in tracks:
        if track not in holdout:
            raise ValueError(f"the record has no metrics for {track!r}")
        scores.append(track_score(holdout[track], halt_penalty))
    return sum(scores) / len(scores)
